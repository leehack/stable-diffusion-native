"""Check that guarded creation validates and prepares the generation components."""

import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

from tests import test_fp8_runtime as fixtures

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build  # noqa: E402

PLAN_ROW = re.compile(r"^create:\s+(\S+): (\d+\.\d+) MiB params, compute \S+, params (\S+)", re.MULTILINE)
DISK_PLACEMENT = "weights stay on disk"
READ_AHEAD = "model prefetch: queued"


class ContextCreateRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target_name = os.environ.get("SD_RUNTIME_API_TARGET")
        if target_name is None and sys.platform == "darwin":
            target_name = "macos-arm64" if platform.machine() == "arm64" else "macos-x64"
        if target_name is None or sys.platform == "win32":
            raise unittest.SkipTest("set SD_RUNTIME_API_TARGET to a built macOS or Linux target")
        target = build.TARGETS[target_name]
        library = build.BIN_ROOT / target.name / "lib" / target.library
        if not library.is_file():
            message = f"no built runtime for {target.name}"
            if os.environ.get("SD_REQUIRE_RUNTIME"):
                raise RuntimeError(message)
            raise unittest.SkipTest(message)
        cls.directory = tempfile.TemporaryDirectory(prefix="sd-create-")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.work = Path(cls.directory.name)
        cls.library = library
        binaries = {}
        for name in ("context_create_runtime_test", "exit_teardown_runtime_test"):
            binaries[name] = cls.work / name
            subprocess.run([
                os.environ.get("CXX") or shutil.which("c++"), "-std=c++17", "-O1",
                f"-I{ROOT / 'src'}", f"-I{build.HEADER.parent}",
                str(ROOT / f"tests/native/{name}.cpp"), f"-L{library.parent}",
                "-lstable-diffusion", f"-Wl,-rpath,{library.parent}", "-o", str(binaries[name]),
            ], check=True, timeout=120)
        cls.probe = binaries["context_create_runtime_test"]
        source_model = cls.work / "source.safetensors"
        subprocess.run([str(binaries["exit_teardown_runtime_test"]), "make-model", str(source_model)],
                       check=True, capture_output=True, timeout=300)
        cls.model = cls.work / "fixture.safetensors"
        fixtures.write_weight_copies(source_model, {"F32": cls.model})

    def test_malformed_gguf_counts_do_not_allocate(self):
        # Runs the built library: a source-level test cannot show that the
        # carried header is the one the library compiled.
        probe = textwrap.dedent("""
            import ctypes, resource, sys
            library = ctypes.CDLL(sys.argv[1])
            unit = 1 if sys.platform == "darwin" else 1024
            peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
            before = peak()
            scale = library.sd_upscaler_probe_scale(sys.argv[2].encode())
            print(scale, peak() - before)
        """)
        header = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
        for name, tensor in (
            ("name", struct.pack("<Q", 1 << 30)),
            ("dims", struct.pack("<QcI", 1, b"w", 1 << 27)),
        ):
            with self.subTest(count=name):
                model = self.work / f"oversized-{name}.gguf"
                model.write_bytes(header + tensor)
                result = subprocess.run(
                    [sys.executable, "-c", probe, str(self.library), str(model)],
                    capture_output=True, text=True, timeout=60)
                self.assertEqual(0, result.returncode, result.stderr)
                scale, grown = map(int, result.stdout.split()[-2:])
                self.assertEqual(0, scale)
                self.assertLess(grown, 256 << 20)

    def command(self, model=None, *, backend="CPU", eager=True, vae="", tae=None, control="",
                action="check", output=None, max_vram="", max_ram="", params_backend=""):
        model = self.model if model is None else model
        return [str(self.probe), str(model), backend, str(int(eager)), str(vae),
                str(model if tae is None else tae), str(control), action, str(output or "-"),
                str(max_vram), str(max_ram), params_backend]

    def run_probe(self, *args, **kwargs):
        result = subprocess.run(self.command(*args, **kwargs), capture_output=True, text=True, timeout=120)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        return result.stdout

    def metal_device(self):
        cls = type(self)
        if not hasattr(cls, "metal_backend"):
            result = subprocess.run([str(self.probe), "devices"], capture_output=True, text=True,
                                    check=True, timeout=120)
            backend = next((line.split()[0] for line in result.stdout.splitlines() if line.startswith("MTL")), "")
            reason = "no Metal device available"
            if backend:
                output = self.work / "metal-smoke.rgb"
                smoke = subprocess.run(
                    self.command(backend=backend, action="generate", output=output),
                    capture_output=True, text=True, timeout=120,
                )
                if smoke.returncode or not output.is_file():
                    reason = f"{backend} cannot generate:\n{smoke.stdout[-2000:]}{smoke.stderr[-2000:]}"
                    backend = ""
            cls.metal_backend, cls.metal_skip_reason = backend, reason
        if not cls.metal_backend:
            if os.environ.get("SD_REQUIRE_METAL_GENERATION"):
                self.fail(cls.metal_skip_reason)
            self.skipTest(cls.metal_skip_reason)
        return cls.metal_backend

    def placement(self, *, output=None, **options):
        log = self.run_probe(action="plan" if output is None else "plan-generate", output=output, **options)
        self.assertIn("create 0 context 1 tracked 1 control 0", log)
        rows = {name: (float(mib), params) for name, mib, params in PLAN_ROW.findall(log)}
        self.assertEqual(3, len(rows), log)
        return rows, log

    def explicit_disk_generation(self, backend, output):
        rows, log = self.placement(backend=backend, params_backend="disk", output=output)
        self.assertEqual({"disk"}, {params for _, params in rows.values()}, log)

    def test_unfit_metal_plan_uses_disk_and_reuses_components(self):
        backend = self.metal_device()
        automatic = self.work / "auto-disk.rgb"
        explicit = self.work / "explicit-disk.rgb"
        rows, log = self.placement(backend=backend, max_vram=1, max_ram=0.5, output=automatic)
        self.assertEqual({"disk"}, {params for _, params in rows.values()}, log)
        self.assertEqual(3, log.count(DISK_PLACEMENT), log)
        self.assertNotRegex(log, r"(?m)^generate:.* weights:")
        self.explicit_disk_generation(backend, explicit)
        self.assertEqual(explicit.read_bytes(), automatic.read_bytes())

    def test_metal_plan_stops_after_moving_the_decoder(self):
        backend = self.metal_device()
        before, _ = self.placement(backend=backend)
        decoder, = before.keys() - {"load_dit", "load_text_encoder"}
        higher_priority = sum(before[name][0] for name in ("load_dit", "load_text_encoder"))
        max_ram = (higher_priority + before[decoder][0] / 2) / 1024
        rows, log = self.placement(backend=backend, max_vram=2, max_ram=max_ram)
        self.assertEqual({decoder}, {name for name, (_, params) in rows.items() if params == "disk"}, log)
        self.assertEqual(1, log.count(DISK_PLACEMENT), log)

    def test_metal_plan_keeps_weights_resident_when_gpu_or_ram_fits(self):
        backend = self.metal_device()
        for max_vram in ("", 1):
            with self.subTest(max_vram=max_vram):
                rows, log = self.placement(backend=backend, max_vram=max_vram)
                self.assertNotIn("disk", {params for _, params in rows.values()}, log)
                self.assertNotIn(DISK_PLACEMENT, log)

    def test_disk_fallback_reads_no_model_ahead(self):
        backend = self.metal_device()
        automatic = self.work / "disk-no-read-ahead.rgb"
        explicit = self.work / "disk-explicit-reference.rgb"
        _, log = self.placement(backend=backend, max_vram=1, max_ram=0.5, output=automatic)
        self.assertIn(DISK_PLACEMENT, log)
        self.assertNotIn(READ_AHEAD, log)
        self.explicit_disk_generation(backend, explicit)
        self.assertEqual(explicit.read_bytes(), automatic.read_bytes())

    def test_fitting_metal_plan_still_reads_ahead(self):
        _, log = self.placement(backend=self.metal_device(), eager=False,
                                output=self.work / "fitting-read-ahead.rgb")
        self.assertNotIn(DISK_PLACEMENT, log)
        self.assertIn(READ_AHEAD, log)

    def test_cpu_plan_does_not_select_disk(self):
        before, _ = self.placement(eager=False)
        max_ram = sum(mib for mib, _ in before.values()) / 2048
        rows, log = self.placement(eager=False, max_ram=max_ram)
        self.assertNotIn("disk", {params for _, params in rows.values()}, log)
        self.assertNotIn(DISK_PLACEMENT, log)

    def test_create_builds_each_component_and_first_generation_reuses_them(self):
        output = self.work / "reused.rgb"
        log = self.run_probe(action="generate", output=output)
        create = [line for line in log.splitlines() if line.startswith("create:") and " weights:" in line]
        generate = [line for line in log.splitlines() if line.startswith("generate:") and " weights:" in line]
        self.assertEqual(3, len(create), log)
        self.assertEqual([], generate, log)
        self.assertIn("sampling reports 3", log)
        self.assertEqual(64 * 64 * 3, output.stat().st_size)

    def test_missing_primary_and_external_vae_fail_before_tracking(self):
        missing = self.work / "missing.safetensors"
        for options in ({"model": missing}, {"vae": missing}):
            with self.subTest(options=options):
                log = self.run_probe(tae="", **options)
                self.assertRegex(log, r"create [1-9]\d* context 0 tracked 0 control 0")
                self.assertIn(missing.name, log)

    def test_controlnet_is_absent_unless_configured_and_missing_file_fails(self):
        self.assertIn("create 0 context 1 tracked 1 control 0", self.run_probe())
        missing = self.work / "missing-controlnet.safetensors"
        log = self.run_probe(control=missing)
        self.assertRegex(log, r"create [1-9]\d* context 0 tracked 0 control 0")
        self.assertIn(missing.name, log)

    def test_capability_accessors_use_cached_metadata(self):
        disposable = self.work / "deleted.safetensors"
        shutil.copyfile(self.model, disposable)
        self.run_probe(disposable, action="delete")
        self.assertFalse(disposable.exists())

    def test_eager_weights_survive_same_stamp_overwrite(self):
        control = self.work / "control.rgb"
        self.run_probe(action="generate", output=control)
        for eager in (True, False):
            with self.subTest(eager=eager):
                editable = self.work / f"overwrite-{eager}.safetensors"
                output = self.work / f"overwrite-{eager}.rgb"
                transcript = self.work / f"overwrite-{eager}.txt"
                shutil.copyfile(self.model, editable)
                with transcript.open("w") as log:
                    process = subprocess.Popen(
                        self.command(editable, eager=eager, action="wait", output=output),
                        stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, text=True,
                    )
                    try:
                        deadline = time.monotonic() + 60
                        while "\nready\n" not in transcript.read_text():
                            if process.poll() is not None or time.monotonic() > deadline:
                                self.fail(transcript.read_text())
                            time.sleep(0.01)
                        stamp = editable.stat()
                        with editable.open("r+b") as model:
                            header_size = int.from_bytes(model.read(8), "little")
                            model.seek(header_size + 8)
                            model.write(bytes(stamp.st_size - model.tell()))
                        os.utime(editable, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                        process.communicate("\n", timeout=120)
                    finally:
                        if process.poll() is None:
                            process.kill()
                            process.communicate()
                    self.assertEqual(0, process.returncode, transcript.read_text())
                if eager:
                    self.assertEqual(control.read_bytes(), output.read_bytes(), transcript.read_text())
                else:
                    self.assertNotEqual(control.read_bytes(), output.read_bytes(), transcript.read_text())


if __name__ == "__main__":
    unittest.main()
