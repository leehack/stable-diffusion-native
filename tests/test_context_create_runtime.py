"""Check that guarded creation validates and prepares the generation components."""

import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from tests import test_fp8_runtime as fixtures

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build  # noqa: E402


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

    def command(self, model=None, *, eager=True, vae="", tae=None, control="", action="check", output=None):
        model = self.model if model is None else model
        return [str(self.probe), str(model), "CPU", str(int(eager)), str(vae),
                str(model if tae is None else tae), str(control), action, str(output or "-")]

    def run_probe(self, *args, **kwargs):
        result = subprocess.run(self.command(*args, **kwargs), capture_output=True, text=True, timeout=120)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        return result.stdout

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
