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
import math
import os
import platform
import subprocess
import sys
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

from tests import test_fp8_runtime as fixtures

REPO_ROOT = fixtures.REPO_ROOT
build = fixtures.build
PROBE = REPO_ROOT / "tests" / "native" / "lora_required_runtime_test.cpp"
MODES = ("forward", "merge")


def write_gguf_lora(path: Path, entries: dict) -> None:
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(entries), 0))
    data = bytearray()
    for name, (shape, tensor_type, weights) in entries.items():
        encoded = name.encode()
        header.extend(struct.pack("<Q", len(encoded)) + encoded)
        header.extend(struct.pack("<I", len(shape)))
        header.extend(struct.pack(f"<{len(shape)}Q", *reversed(shape)))
        header.extend(struct.pack("<IQ", tensor_type, len(data)))
        data.extend(weights)
        data.extend(bytes(-len(data) % 32))
    path.write_bytes(header + bytes(-len(header) % 32) + data)


def write_pickle_lora(path: Path, entries: dict) -> None:
    from tests.test_torch_zip_lookup import integer, pickle_data, string

    def integer_tuple(values):
        return b"(" + b"".join(map(integer, values)) + b"t"

    tensors = []
    with zipfile.ZipFile(path, "w") as archive:
        for index, (name, (shape, storage_type, weights)) in enumerate(entries.items()):
            strides = [math.prod(shape[i + 1:]) for i in range(len(shape))]
            tensors.append(
                string(name) + b"ctorch._utils\n_rebuild_tensor_v2\n((" +
                string("storage") + f"ctorch\n{storage_type}\n".encode() + string(str(index)) +
                string("cpu") + integer(math.prod(shape)) + b"tQ" + integer(0) +
                integer_tuple(shape) + integer_tuple(strides) + b"\x89ccollections\nOrderedDict\n)RtR"
            )
            archive.writestr(f"archive/data/{index}", weights)
        archive.writestr("archive/data.pkl", pickle_data(tensors))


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

        header, raw = fixtures.read_safetensors(cls.loras["linear"])
        down = f"{fixtures.LINEAR_TARGET}.lora_down.weight"
        up = f"{fixtures.LINEAR_TARGET}.lora_up.weight"
        blobs = {name: raw[begin:end] for name, info in header.items()
                 for begin, end in [info["data_offsets"]]}
        cls.integer_loras = {}
        for dtype, code in (("I8", "b"), ("I32", "i"), ("I64", "q"), ("F64", "d")):
            key = f"safetensors-{dtype.lower()}"
            cls.loras[key] = work / f"{key}.safetensors"
            integer_header = {name: dict(info) for name, info in header.items()}
            integer_header[down]["dtype"] = dtype
            fixtures.write_safetensors(
                cls.loras[key], integer_header,
                {**blobs, down: struct.pack(f"<{math.prod(header[down]['shape'])}{code}",
                                          *([1] * math.prod(header[down]["shape"])))})
            if dtype != "F64":
                cls.integer_loras[key] = dtype.lower()
        for dtype in ("F32", "BF16"):
            key = f"safetensors-{dtype.lower()}"
            cls.loras[key] = work / f"{key}.safetensors"
            fixtures.write_lora(cls.loras[key], fixtures.LINEAR_TARGET, linear_shape, dtype)

        # A matching target with no complementary factor, an absent layer, and a scalar
        # with no adapter meaning all reach the LoRA runner without contributing to its graph.
        extra = {
            f"{fixtures.LINEAR_TARGET}.unused_integer": [1],
            "model.diffusion_model.no_such_layer.lora_down.weight": [4, 32],
            "model.diffusion_model.t_embedder.mlp.0.lora_down.weight": [4, 32],
        }
        cls.loras["ignored-integer"] = work / "ignored-integer.safetensors"
        fixtures.write_safetensors(
            cls.loras["ignored-integer"],
            {**header, **{name: {"dtype": "I32", "shape": shape} for name, shape in extra.items()}},
            {**blobs, **{name: bytes(4 * math.prod(shape)) for name, shape in extra.items()}})
        for dtype, fmt in (("float", ("F32", "f", "F32", "f")),
                           ("integer", ("I32", "i", "I64", "q"))):
            alpha, scale = (f"{fixtures.LINEAR_TARGET}.{kind}" for kind in ("alpha", "scale"))
            cls.loras[f"{dtype}-scalars"] = work / f"{dtype}-scalars.safetensors"
            fixtures.write_safetensors(
                cls.loras[f"{dtype}-scalars"],
                {**header, alpha: {"dtype": fmt[0], "shape": []},
                 scale: {"dtype": fmt[2], "shape": []}},
                {**blobs, alpha: struct.pack("<" + fmt[1], 4),
                 scale: struct.pack("<" + fmt[3], 2)})

        down_shape, up_shape = header[down]["shape"], header[up]["shape"]
        for dtype, type_id, size in (("i8", 24, 1), ("i16", 25, 2), ("i32", 26, 4),
                                     ("i64", 27, 8), ("f64", 28, 8),
                                     ("q8_0", 8, 34), ("q8_1", 9, 36)):
            key = f"gguf-{dtype}"
            cls.loras[key] = work / f"{key}.gguf"
            if dtype == "q8_0":
                payload = (struct.pack("<e", 0.25) + bytes([1] * 32)) * down_shape[0]
            elif dtype == "q8_1":
                payload = bytes(down_shape[0] * size)
            else:
                payload = bytes(math.prod(down_shape) * size)
            write_gguf_lora(cls.loras[key], {down: (down_shape, type_id, payload),
                                            up: (up_shape, 1, blobs[up])})
            if dtype != "q8_0":
                cls.integer_loras[key] = dtype

        for dtype, storage, width in (("i32", "IntStorage", 4), ("i64", "LongStorage", 8)):
            key = f"pickle-{dtype}"
            cls.loras[key] = work / f"{key}.pt"
            write_pickle_lora(cls.loras[key], {
                down: (down_shape, storage, bytes(math.prod(down_shape) * width)),
                up: (up_shape, "HalfStorage", blobs[up]),
            })
            cls.integer_loras[key] = dtype

        header, raw = fixtures.read_safetensors(cls.model)
        target = f"{fixtures.LINEAR_TARGET}.weight"
        blobs = {name: raw[begin:end] for name, info in header.items()
                 for begin, end in [info["data_offsets"]]}
        header[target]["dtype"] = "I8"
        count = math.prod(header[target]["shape"])
        blobs[target] = (bytes((255, 0, 1, 0)) * ((count + 3) // 4))[:count]
        cls.models["plain-i8"] = work / "pixart-plain-i8.safetensors"
        fixtures.write_safetensors(cls.models["plain-i8"], header, blobs)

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
                  model_replacement: str | None = None, backend: str = "CPU") -> tuple[list[str], list[bytes], str]:
        """Runs `calls` on one context; returns each call's line and image, and the log."""
        output = Path(self.directory.name) / "image"
        for n in range(len(calls)):
            Path(f"{output}.{n}").unlink(missing_ok=True)
        command = [str(self.probe), str(model or self.model), backend, mode, calls, str(output),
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

    def test_active_unsupported_weights_refuse_and_preserve_the_context(self) -> None:
        backend = os.environ.get("SD_LORA_TEST_BACKEND", "CPU")
        for mode in MODES:
            for lora, dtype in self.integer_loras.items():
                for call in ("p", "r"):
                    with self.subTest(mode=mode, lora=lora, call=call, backend=backend):
                        (first, refusal, last), images, log = self.run_calls(
                            mode, "n" + call + "n", lora, backend=backend)
                        self.assert_ok(first, 0, lora, log)
                        self.assert_ok(last, 2, lora, log)
                        self.assertTrue(refusal.startswith("call 1 failed: "), refusal)
                        self.assertIn(
                            f"LoRA '{os.path.realpath(self.loras[lora])}' has unsupported tensor type '{dtype}'",
                            refusal)
                        if call == "r":
                            self.assert_refused(refusal, 1, lora, lora, log)
                        self.assertEqual(b"", images[1])
                        self.assertEqual(images[0], images[2])

    def test_unused_integer_weights_keep_the_same_image(self) -> None:
        backend = os.environ.get("SD_LORA_TEST_BACKEND", "CPU")
        for mode in MODES:
            with self.subTest(mode=mode, backend=backend):
                (reference,), expected, log = self.run_calls(mode, "p", "linear", backend=backend)
                self.assert_ok(reference, 0, mode, log)
                (line,), actual, log = self.run_calls(mode, "p", "ignored-integer", backend=backend)
                self.assert_ok(line, 0, mode, log)
                self.assertEqual(expected, actual)

    def test_plain_i8_diffusion_weight_still_generates(self) -> None:
        backend = os.environ.get("SD_LORA_TEST_BACKEND", "CPU")
        (first, second), images, log = self.run_calls(
            "forward", "nn", "linear", model=self.models["plain-i8"], backend=backend)
        self.assert_ok(first, 0, backend, log)
        self.assert_ok(second, 1, backend, log)
        self.assertEqual(images[0], images[1])
        (reference,), expected, log = self.run_calls("forward", "n", "linear", backend=backend)
        self.assert_ok(reference, 0, backend, log)
        self.assertNotEqual(expected[0], images[0])

    def test_other_weight_types_and_integer_scales_keep_working(self) -> None:
        backend = os.environ.get("SD_LORA_TEST_BACKEND", "CPU")
        for mode in MODES:
            for lora in ("safetensors-f32", "safetensors-bf16", "safetensors-f64", "integer-scalars"):
                with self.subTest(mode=mode, lora=lora, backend=backend):
                    (plain, applied), images, log = self.run_calls(mode, "nr", lora, backend=backend)
                    self.assert_ok(plain, 0, lora, log)
                    self.assert_ok(applied, 1, lora, log)
                    self.assertNotEqual(images[0], images[1])
                    if lora == "integer-scalars":
                        (line,), reference, log = self.run_calls(mode, "r", "float-scalars", backend=backend)
                        self.assert_ok(line, 0, lora, log)
                        self.assertEqual(reference[0], images[1])
        (line,), _, log = self.run_calls("forward", "r", "gguf-q8_0", backend=backend)
        self.assert_ok(line, 0, "Q8_0 LoRA", log)
        self.assertIn("LoRA tensors have been applied", log)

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
