"""Exercises the opaque required-LoRA contract against both apply modes.

The model is the 12 MB PixArt model `exit_teardown_runtime_test make-model`
writes, with the fixed weights `test_fp8_runtime.py` gives it. Nothing is
downloaded.

    SD_LORA_REQUIRED_TARGET=<target>  a built Linux target; macOS defaults to
                                      the host's
    SD_REQUIRE_RUNTIME=1              fail instead of skipping
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import struct
import tempfile
import unittest
from pathlib import Path

from tests import test_fp8_runtime as fixtures

REPO_ROOT = fixtures.REPO_ROOT
build = fixtures.build
PROBE = REPO_ROOT / "tests" / "native" / "lora_required_runtime_test.cpp"
MODES = ("forward", "merge")


class LoraRequiredRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.skip_reason = ""
        target_name = os.environ.get("SD_LORA_REQUIRED_TARGET", "")
        if not target_name and sys.platform == "darwin":
            target_name = "macos-arm64" if platform.machine() == "arm64" else "macos-x64"
        if not target_name or sys.platform == "win32":
            cls.skip_reason = "set SD_LORA_REQUIRED_TARGET to a built Linux target"
            return
        target = build.TARGETS[target_name]
        library = build.BIN_ROOT / target.name / "lib" / target.library
        if not library.is_file() or fixtures.COMPILER is None:
            cls.skip_reason = f"no built runtime for {target.name} or no C++ compiler"
            return
        cls.directory = tempfile.TemporaryDirectory()
        work = Path(cls.directory.name)
        binaries = {}
        for source in (fixtures.MODEL_WRITER, PROBE):
            binary = work / source.stem
            subprocess.run(
                [fixtures.COMPILER, "-std=c++17", "-O1", "-pthread", f"-I{REPO_ROOT / 'src'}",
                 f"-I{build.HEADER.parent}", str(source), f"-L{library.parent}",
                 "-lstable-diffusion", f"-Wl,-rpath,{library.parent}", "-o", str(binary)],
                check=True)
            binaries[source] = binary
        cls.probe = binaries[PROBE]
        source_model = work / "model.safetensors"
        subprocess.run([str(binaries[fixtures.MODEL_WRITER]), "make-model", str(source_model)],
                       check=True, timeout=600, capture_output=True)
        cls.model = work / "f16.safetensors"
        # The same model with F32 weights, and one of the same version twice
        # as wide, whose shapes no LoRA below fits: models to replace it with.
        cls.models = {"f32": work / "f32.safetensors", "wide": work / "wide.safetensors"}
        fixtures.write_weight_copies(source_model, {"F16": cls.model, "F32": cls.models["f32"]})
        wide_source = work / "wide-source.safetensors"
        subprocess.run([str(binaries[fixtures.MODEL_WRITER]), "make-model", str(wide_source), "64"],
                       check=True, timeout=600, capture_output=True)
        fixtures.write_weight_copies(wide_source, {"F16": cls.models["wide"]})
        header, _ = fixtures.read_safetensors(cls.model)
        linear_shape = header[f"{fixtures.LINEAR_TARGET}.weight"]["shape"]
        te_shape = header[f"{fixtures.TE_TARGET}.weight"]["shape"]
        tae_shape = header[f"{fixtures.TAE_TARGET}.weight"]["shape"]
        cls.loras = {name: work / f"lora-{name}.safetensors" for name in
                     ("linear", "te", "tae", "unmatched", "incompatible", "no-tensors", "empty")}
        fixtures.write_lora(cls.loras["linear"], fixtures.LINEAR_TARGET, linear_shape, "F16")
        fixtures.write_lora(cls.loras["te"], fixtures.TE_TARGET, te_shape, "F16")
        fixtures.write_lora(cls.loras["tae"], fixtures.TAE_TARGET, tae_shape, "F16")
        # Named like a diffusion model weight that the model does not have.
        fixtures.write_lora(cls.loras["unmatched"], "model.diffusion_model.no_such_layer", linear_shape, "F16")
        # One output feature more than the weight it names.
        fixtures.write_lora(cls.loras["incompatible"], fixtures.LINEAR_TARGET,
                            [linear_shape[0] + 1, *linear_shape[1:]], "F16")
        fixtures.write_safetensors(cls.loras["no-tensors"], {"notes": {"dtype": "F32", "shape": [4]}},
                                   {"notes": fixtures.encode([0.0], "F32", 4)})
        fixtures.write_safetensors(cls.loras["empty"], {}, {})
        cls.loras["missing"] = work / "missing.safetensors"
        # Registers, then fails to load: its alpha metadata is not a number.
        header, data = fixtures.read_safetensors(cls.loras["linear"])
        text = json.dumps({"__metadata__": {"alpha": "not-a-number"}, **header}, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 8)
        cls.loras["bad-alpha"] = work / "lora-bad-alpha.safetensors"
        cls.loras["bad-alpha"].write_bytes(struct.pack("<Q", len(text)) + text + data)
        # A valid header whose tensor data ends early.
        cls.loras["truncated"] = work / "lora-truncated.safetensors"
        data = cls.loras["linear"].read_bytes()
        cls.loras["truncated"].write_bytes(data[:len(data) - 16])

        unmatched_te = work / "unmatched-te.safetensors"
        fixtures.write_lora(unmatched_te, "text_encoders.t5xxl.transformer.no_such_layer", te_shape, "F16")
        entries, blobs = {}, {}
        for part in (cls.loras["linear"], unmatched_te):
            header, data = fixtures.read_safetensors(part)
            for name, tensor in header.items():
                start, end = tensor["data_offsets"]
                entries[name] = tensor
                blobs[name] = data[start:end]
        cls.loras["mixed"] = work / "mixed.safetensors"
        fixtures.write_safetensors(cls.loras["mixed"], entries, blobs)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "directory"):
            cls.directory.cleanup()

    def setUp(self) -> None:
        if self.skip_reason:
            if os.environ.get("SD_REQUIRE_RUNTIME"):
                self.fail(self.skip_reason)
            self.skipTest(self.skip_reason)

    def run_calls(self, mode: str, calls: str, *loras: str, replacement: str | None = None,
                  model: Path | None = None,
                  model_replacement: str | None = None) -> tuple[list[str], list[bytes], str]:
        """Runs `calls` on one context; returns each call's line and image, and the log."""
        output = Path(self.directory.name) / "image"
        for n in range(len(calls)):
            Path(f"{output}.{n}").unlink(missing_ok=True)
        command = [str(self.probe), str(model or self.model), "CPU", mode, calls, str(output),
                   *(f"high:{self.loras[name[5:]]}" if name.startswith("high:") else str(self.loras[name])
                     for name in loras)]
        env = dict(os.environ)
        if replacement is not None:
            env["SD_LORA_REPLACEMENT"] = str(self.loras[replacement])
        if model_replacement is not None:
            env["SD_MODEL_REPLACEMENT"] = str(self.models[model_replacement])
        result = subprocess.run(command, capture_output=True, text=True, timeout=600, env=env)
        self.assertEqual(0, result.returncode, f"{command}:\n{result.stderr[-4000:]}\n{result.stdout[-4000:]}")
        lines = [line for line in result.stdout.splitlines() if line.startswith("call ")]
        self.assertEqual(len(calls), len(lines), result.stdout[-4000:])
        images = [Path(f"{output}.{n}").read_bytes() if Path(f"{output}.{n}").is_file() else b""
                  for n in range(len(calls))]
        return lines, images, result.stdout

    def assert_mode(self, mode: str, log: str) -> None:
        self.assertIn(f"LoRA apply mode: {mode}", log)

    def assert_ok(self, line: str, n: int, what: str, log: str) -> None:
        self.assertEqual(f"call {n} ok", line, f"{what}:\n{log[-4000:]}")

    def assert_refused(self, line: str, n: int, lora: str, what: str, log: str) -> None:
        self.assertTrue(line.startswith(f"call {n} failed: "), f"{what}:\n{log[-4000:]}")
        self.assertIn(f"required LoRA '{self.loras[lora]}'", line, what)

    def test_a_lora_that_applies_passes(self) -> None:
        for mode in MODES:
            for lora in ("linear", "te"):
                with self.subTest(mode=mode, lora=lora):
                    what = f"{lora} LoRA {mode}"
                    (plain, required), images, log = self.run_calls(mode, "pr", lora)
                    self.assert_ok(plain, 0, what, log)
                    self.assert_ok(required, 1, what, log)
                    self.assert_mode(mode, log)
                    fixtures.RuntimeTestCase.assert_matches(self, images[0], images[1], what)

    def test_a_tae_only_lora_is_refused_in_every_mode(self) -> None:
        for mode in MODES:
            with self.subTest(mode=mode):
                (plain, required), _, log = self.run_calls(mode, "pr", "tae")
                self.assertTrue(plain.startswith("call 0 failed:"), log)
                self.assert_refused(required, 1, "tae", mode, log)

    def test_upstream_refuses_unusable_loras_in_both_exports(self) -> None:
        for mode in MODES:
            for lora in ("missing", "truncated", "bad-alpha", "no-tensors", "unmatched"):
                with self.subTest(mode=mode, lora=lora):
                    (plain, required), _, log = self.run_calls(mode, "pr", lora)
                    self.assertTrue(plain.startswith("call 0 failed:"), log)
                    self.assert_refused(required, 1, lora, mode, log)
                    self.assertNotIn("sampling completed", log)

    def test_shape_incompatible_lora_fails_only_when_required(self) -> None:
        for mode in MODES:
            with self.subTest(mode=mode):
                (plain, required), _, log = self.run_calls(mode, "pr", "incompatible")
                self.assert_ok(plain, 0, mode, log)
                self.assert_refused(required, 1, "incompatible", mode, log)

    def test_high_noise_lora_fails_only_when_required(self) -> None:
        for mode in MODES:
            with self.subTest(mode=mode):
                (plain, required), _, log = self.run_calls(mode, "pr", "high:linear")
                self.assert_ok(plain, 0, mode, log)
                self.assert_refused(required, 1, "linear", mode, log)
                self.assertIn("high-noise", required)

    def test_adapter_matching_only_one_component_is_refused_in_both_exports(self) -> None:
        for mode in MODES:
            with self.subTest(mode=mode):
                (plain, required), _, log = self.run_calls(mode, "pr", "mixed")
                self.assertTrue(plain.startswith("call 0 failed:"), log)
                self.assert_refused(required, 1, "mixed", mode, log)

    def test_merge_alias(self) -> None:
        (line,), _, log = self.run_calls("immediately", "r", "linear")
        self.assert_ok(line, 0, "deprecated immediately spelling", log)
        self.assert_mode("merge", log)

    def test_required_lora_after_unloading_models(self) -> None:
        for mode in MODES:
            with self.subTest(mode=mode):
                (first, unload, second), images, log = self.run_calls(mode, "rur", "linear")
                self.assert_ok(first, 0, mode, log)
                self.assertEqual("call 1 unloaded", unload)
                self.assert_ok(second, 2, mode, log)
                fixtures.RuntimeTestCase.assert_matches(self, images[0], images[2], mode)

    def test_required_refusal_names_long_caller_spelling(self) -> None:
        source = self.loras["unmatched"]
        work = Path(self.directory.name)
        target = work / ("a" * 190)
        padding = 465 - len(os.fsencode(target / "alias" / source.name)) - 1
        target /= "b" * padding
        target.mkdir(parents=True)
        alias = target / "alias"
        alias.symlink_to(work, target_is_directory=True)
        requested = alias / source.name
        self.assertEqual(465, len(os.fsencode(requested)))
        self.loras["caller-spelling"] = requested
        for mode in MODES:
            with self.subTest(mode=mode):
                (line,), _, log = self.run_calls(mode, "r", "caller-spelling")
                self.assert_refused(line, 0, "caller-spelling", mode, log)

    def test_the_lora_that_changes_nothing_is_named(self) -> None:
        for mode in MODES:
            with self.subTest(mode=mode):
                (line,), _, log = self.run_calls(mode, "r", "linear", "unmatched")
                self.assert_refused(line, 0, "unmatched", mode, log)
                self.assertNotIn(str(self.loras["linear"]), line, mode)

    def test_later_generations_of_one_context_pass(self) -> None:
        # Merged weights stay merged while the LoRA set is unchanged.
        for mode in MODES:
            with self.subTest(mode=mode):
                lines, images, log = self.run_calls(mode, "rrpr", "linear")
                for n, line in enumerate(lines):
                    self.assert_ok(line, n, f"{mode} call {n}", log)
                self.assert_mode(mode, log)
                for n in range(1, len(images)):
                    fixtures.RuntimeTestCase.assert_matches(self, images[0], images[n], f"{mode} call {n}")

    def test_a_lora_file_replaced_in_place_is_checked_again(self) -> None:
        for mode in MODES:
            with self.subTest(mode=mode):
                path = Path(self.directory.name) / f"replaced-{mode}.safetensors"
                path.write_bytes(self.loras["linear"].read_bytes())
                self.loras["replaced"] = path
                (first, _, second), _, log = self.run_calls(mode, "rxr", "replaced", replacement="unmatched")
                self.assert_ok(first, 0, mode, log)
                self.assert_refused(second, 2, "replaced", mode, log)

    def test_a_lora_replaced_in_place_must_load_tensors(self) -> None:
        for mode in MODES:
            for replacement in ("bad-alpha", "empty"):
                with self.subTest(mode=mode, replacement=replacement):
                    path = Path(self.directory.name) / f"replaced-{mode}-{replacement}.safetensors"
                    path.write_bytes(self.loras["linear"].read_bytes())
                    self.loras["replaced"] = path
                    (first, _, second), _, log = self.run_calls(mode, "rxr", "replaced", replacement=replacement)
                    what = f"{mode} LoRA replaced by {replacement}"
                    self.assert_mode(mode, log)
                    self.assert_ok(first, 0, what, log)
                    self.assert_refused(second, 2, "replaced", what, log)

    def test_a_model_replaced_in_place_is_checked_again(self) -> None:
        # The wide model has the LoRA's target layer at another shape: upstream
        # skips the LoRA, as it would on any model it does not fit.
        for mode in MODES:
            for replacement, refused in (("f32", False), ("wide", True)):
                with self.subTest(mode=mode, replacement=replacement):
                    model = Path(self.directory.name) / f"model-{mode}-{replacement}.safetensors"
                    model.write_bytes(self.model.read_bytes())
                    (first, _, second, plain), _, log = self.run_calls(
                        mode, "rmrn", "linear", model=model, model_replacement=replacement)
                    what = f"{mode} model replaced by {replacement}"
                    self.assert_ok(first, 0, what, log)
                    if refused:
                        self.assert_refused(second, 2, "linear", what, log)
                    else:
                        self.assert_ok(second, 2, what, log)
                    self.assert_ok(plain, 3, f"{what} (plain)", log)

    def test_a_lora_that_fails_to_load_is_refused_alone(self) -> None:
        # A required LoRA that fails to load in the middle of a component's
        # compute once aborted the process; a first call alone reaches it.
        for mode in MODES:
            for lora in ("bad-alpha", "no-tensors"):
                with self.subTest(mode=mode, lora=lora):
                    (refused, plain), _, log = self.run_calls(mode, "rn", lora)
                    self.assert_refused(refused, 0, lora, f"{lora} LoRA {mode}", log)
                    self.assert_ok(plain, 1, f"{lora} LoRA {mode}", log)

    def test_a_failed_generation_leaves_the_context_usable(self) -> None:
        for mode in MODES:
            with self.subTest(mode=mode):
                (refused, plain), _, log = self.run_calls(mode, "rn", "missing")
                self.assert_refused(refused, 0, "missing", mode, log)
                self.assert_ok(plain, 1, mode, log)


if __name__ == "__main__":
    unittest.main()
