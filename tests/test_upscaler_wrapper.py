"""Exercises the guarded upscaler against the built runtime and synthetic weights."""

import math
import os
import platform
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from test_exit_teardown_runtime import COMPILER, REPO_ROOT, build, build_test
from test_fp8_runtime import write_safetensors as write_fixture_safetensors
from test_torch_zip_lookup import integer, pickle_data, string

SOURCE = REPO_ROOT / "tests/native/upscaler_wrapper_test.cpp"


def convolutions(shapes, name, inputs, outputs, kernel=3):
    shapes[name + ".weight"] = (outputs, inputs, kernel, kernel)
    shapes[name + ".bias"] = (outputs,)


def esrgan_shapes():
    shapes = {}
    convolutions(shapes, "conv_first", 3, 64)
    for block in range(1, 4):
        for layer in range(1, 6):
            convolutions(shapes, f"body.0.rdb{block}.conv{layer}",
                         64 + (layer - 1) * 32, 64 if layer == 5 else 32)
    convolutions(shapes, "conv_body", 64, 64)
    convolutions(shapes, "conv_hr", 64, 64)
    convolutions(shapes, "conv_last", 64, 3)
    return shapes


def mosr_shapes(scale=2, *, dim=4, hidden=6, conv_ch=4, kernel=3, blocks=1):
    shapes = {}
    convolutions(shapes, "gblocks.0", 3, dim)
    for block in range(1, blocks + 1):
        shapes.update({f"gblocks.{block}.norm.weight": (dim,), f"gblocks.{block}.norm.bias": (dim,)})
        convolutions(shapes, f"gblocks.{block}.fc1", dim, 2 * hidden)
        convolutions(shapes, f"gblocks.{block}.conv", 1, conv_ch, kernel)
        convolutions(shapes, f"gblocks.{block}.fc2", hidden, dim)
    convolutions(shapes, f"gblocks.{blocks + 1}", dim, 2 * dim)
    convolutions(shapes, f"gblocks.{blocks + 3}", 2 * dim, dim)
    convolutions(shapes, f"gblocks.{blocks + 5}", dim, dim, 1)
    convolutions(shapes, "shortcut.block.0", 3, dim)
    convolutions(shapes, "shortcut.block.2", dim, dim)
    convolutions(shapes, "shortcut.conv11", 3, dim, 1)
    convolutions(shapes, "upsampler.0", dim, 3 * scale * scale)
    return shapes


def write_safetensors(path, shapes):
    header = {name: {"dtype": "F32", "shape": shape} for name, shape in shapes.items()}
    blobs = {name: bytes(4 * math.prod(shape)) for name, shape in shapes.items()}
    write_fixture_safetensors(path, header, blobs)


def write_gguf(path, shapes):
    metadata = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(shapes), 0))
    offset = 0
    for name, shape in shapes.items():
        name = name.encode()
        metadata.extend(struct.pack("<Q", len(name)) + name)
        metadata.extend(struct.pack("<I", len(shape)))
        metadata.extend(struct.pack("<" + "Q" * len(shape), *reversed(shape)))
        metadata.extend(struct.pack("<IQ", 0, offset))
        offset += 4 * math.prod(shape)
        offset += -offset % 32
    path.write_bytes(metadata + bytes(-len(metadata) % 32 + offset))


def write_pth(path, shapes, *, truncated):
    def tuple_of(values):
        return b"(" + b"".join(integer(value) for value in values) + b"t"

    tensors = []
    with zipfile.ZipFile(path, "w") as archive:
        for index, (name, shape) in enumerate(shapes.items()):
            strides = [math.prod(shape[i + 1:]) for i in range(len(shape))]
            elements = math.prod(shape)
            tensors.append(
                string(name) + b"ctorch._utils\n_rebuild_tensor_v2\n((" +
                string("storage") + b"ctorch\nFloatStorage\n" + string(str(index)) +
                string("cpu") + integer(elements) + b"tQ" + integer(0) +
                tuple_of(shape) + tuple_of(strides) + b"\x89ccollections\nOrderedDict\n)RtR"
            )
            archive.writestr(f"archive/data/{index}", bytes(4 * elements - (4 if truncated and index == 0 else 0)))
        archive.writestr("archive/data.pkl", pickle_data(tensors))


class UpscalerWrapperTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform not in ("linux", "darwin") or not COMPILER:
            raise unittest.SkipTest("needs a macOS or Linux runtime and compiler")
        arch = "arm64" if platform.machine() in ("arm64", "aarch64") else "x64"
        system = "macos" if sys.platform == "darwin" else "linux"
        target = os.environ.get("SD_UPSCALER_TEST_TARGET", f"{system}-{arch}")
        library = build.BIN_ROOT / target / "lib" / build.TARGETS[target].library
        if not library.is_file():
            message = f"no runtime at {library}; build {target} first"
            if os.environ.get("SD_REQUIRE_RUNTIME"):
                raise AssertionError(message)
            raise unittest.SkipTest(message)
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.binary = cls.root / "upscaler_wrapper_test"
        build_test(library, cls.binary, source=SOURCE)
        cls.esrgan = cls.root / "esrgan.safetensors"
        cls.mosr = cls.root / "mosr.safetensors"
        write_safetensors(cls.esrgan, esrgan_shapes())
        write_safetensors(cls.mosr, mosr_shapes())

    def run_scenario(self, scenario, model, *args):
        result = subprocess.run([str(self.binary), scenario, str(model), "cpu", *args],
                                capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_esrgan(self):
        self.run_scenario("exercise", self.esrgan, "esrgan", "1")

    def test_cancellation_at_pass_boundaries(self):
        self.run_scenario("boundaries", self.esrgan)

    def test_pixelshuffle_mosr(self):
        self.run_scenario("exercise", self.mosr, "mosr", "2")

    def test_pixelshuffle_mosr_without_identity_channels(self):
        model = self.root / "mosr-no-identity.safetensors"
        write_safetensors(model, mosr_shapes(hidden=1, conv_ch=1, kernel=1))
        self.run_scenario("exercise", model, "mosr", "2")

    def test_refuses_incompatible_mosr_layers_at_load_and_refresh(self):
        layouts = {
            "empty features": mosr_shapes(dim=0),
            "empty depthwise width": mosr_shapes(conv_ch=0),
            "even kernel": mosr_shapes(kernel=4),
            "extra inputs per depthwise group": {
                **mosr_shapes(), "gblocks.1.conv.weight": (4, 2, 3, 3),
            },
        }
        for tensor, shape in {
            "gblocks.1.conv.weight": (4, 1, 3, 5),
            "gblocks.1.fc1.weight": (13, 4, 3, 3),
            "gblocks.1.fc2.weight": (4, 7, 3, 3),
            "gblocks.1.norm.weight": (5,),
            "upsampler.0.weight": (12, 5, 3, 3),
        }.items():
            layouts[tensor] = {**mosr_shapes(), tensor: shape}

        for layout, shapes in layouts.items():
            with self.subTest(layout=layout):
                model = self.root / "mutable-layout.safetensors"
                invalid = self.root / "invalid-layout.safetensors"
                recovery = self.root / "recovered-layout.safetensors"
                write_safetensors(model, mosr_shapes())
                write_safetensors(invalid, shapes)
                write_safetensors(recovery, mosr_shapes())
                self.run_scenario("reject-layout", model, str(invalid), str(recovery))

    def assert_refused(self, shapes):
        model = self.root / "mutable-bounds.safetensors"
        invalid = self.root / "invalid-bounds.safetensors"
        recovery = self.root / "recovered-bounds.safetensors"
        write_safetensors(model, mosr_shapes())
        write_safetensors(invalid, shapes)
        write_safetensors(recovery, mosr_shapes())
        return self.run_scenario("reject-layout", model, str(invalid), str(recovery))

    def test_refuses_absurd_block_counts_and_extents_at_load_and_refresh(self):
        maximum = 2**31 - 1
        mosr = mosr_shapes()
        esrgan = esrgan_shapes()
        layouts = {
            "mosr block 5000": {**mosr, "gblocks.5000.x": (1,)},
            "esrgan block 5000": {**esrgan, "body.5000.x": (1,)},
            "mosr width": {**mosr, "gblocks.0.weight": (maximum, 3, 0, 0)},
            "mosr kernel": {**mosr, "gblocks.1.conv.weight": (4, 0, maximum, maximum)},
            "mosr last index": {**mosr, f"gblocks.{maximum}.x": (1,)},
            "esrgan last index": {**esrgan, f"body.{maximum}.x": (1,)},
        }
        for layout, shapes in layouts.items():
            with self.subTest(layout=layout):
                self.assert_refused(shapes)

    def test_block_and_extent_bounds(self):
        model = self.root / "mosr-128-blocks.safetensors"
        write_safetensors(model, mosr_shapes(blocks=128))
        self.run_scenario("exercise", model, "mosr", "2")
        # Complete files at the other bounds are too large to write, so a detection
        # refusal is told from the later weight mismatch by its message.
        mosr = mosr_shapes()
        esrgan = esrgan_shapes()
        detection = "unsupported image upscaler weights"
        self.assertIn(detection, self.assert_refused(mosr_shapes(blocks=129)))
        for name, at_bound, past_bound in (
            ("esrgan blocks", {**esrgan, "body.127.x": (1,)}, {**esrgan, "body.128.x": (1,)}),
            ("dim", {**mosr, "gblocks.0.weight": (4096, 3, 0, 0)},
             {**mosr, "gblocks.0.weight": (4097, 3, 0, 0)}),
            ("kernel", {**mosr, "gblocks.1.conv.weight": (4, 0, 4095, 4095)},
             {**mosr, "gblocks.1.conv.weight": (4, 0, 4097, 4097)}),
        ):
            with self.subTest(bound=name):
                self.assertNotIn(detection, self.assert_refused(at_bound))
                self.assertIn(detection, self.assert_refused(past_bound))

    def test_reports_model_selected_after_replacement(self):
        for scale, cancel in ((1, False), (2, False), (2, True)):
            with self.subTest(scale=scale, cancel=cancel):
                model = self.root / "mutable.safetensors"
                replacement = self.root / "replacement.safetensors"
                invalid = self.root / "invalid.safetensors"
                recovery = self.root / "recovery.safetensors"
                write_safetensors(model, esrgan_shapes())
                write_safetensors(replacement, mosr_shapes(scale))
                invalid.write_bytes(b"invalid")
                write_safetensors(recovery, esrgan_shapes())
                self.run_scenario("refresh", model, str(replacement), str(invalid), str(recovery),
                                  str(scale), str(int(cancel)))

    def test_ids_are_unique_across_live_and_reopened_handles(self):
        self.run_scenario("unique-ids", self.esrgan)

    def test_rejects_models_without_supported_architecture(self):
        gps = self.root / "mosr-gps.safetensors"
        shapes = mosr_shapes()
        shapes["upsampler.weight"] = shapes.pop("upsampler.0.weight")
        shapes["upsampler.bias"] = shapes.pop("upsampler.0.bias")
        write_safetensors(gps, shapes)
        diffusion = self.root / "diffusion.safetensors"
        write_safetensors(diffusion, {"model.diffusion_model.input_blocks.0.0.weight": (8, 4, 3, 3)})
        random = self.root / "random.pth"
        random.write_bytes(b"I am not a checkpoint")
        for model in (gps, diffusion, random):
            with self.subTest(model=model.name):
                self.run_scenario("reject", model)

    def test_short_payloads_fail_with_a_diagnostic(self):
        shapes = esrgan_shapes()
        for extension in ("safetensors", "gguf", "pth"):
            with self.subTest(format=extension):
                healthy = self.root / f"healthy.{extension}"
                short = self.root / f"short.{extension}"
                if extension == "pth":
                    write_pth(healthy, shapes, truncated=False)
                    write_pth(short, shapes, truncated=True)
                else:
                    (write_safetensors if extension == "safetensors" else write_gguf)(healthy, shapes)
                    data = healthy.read_bytes()
                    short.write_bytes(data[:-32])
                self.run_scenario("exercise", healthy, "esrgan", "1")
                output = self.run_scenario("truncated", short)
                print(extension, output.strip().replace("\n", ", "), flush=True)

    def test_corrupted_payload_is_reported_at_use_without_poisoning(self):
        model = self.root / "crc-error.pth"
        write_pth(model, esrgan_shapes(), truncated=False)
        with zipfile.ZipFile(model) as archive:
            entry = archive.getinfo("archive/data/0")
        data = bytearray(model.read_bytes())
        name_length, extra_length = struct.unpack_from("<HH", data, entry.header_offset + 26)
        data[entry.header_offset + 30 + name_length + extra_length] ^= 1
        model.write_bytes(data)
        output = self.run_scenario("truncated", model)
        self.assertEqual(2, output.count("rejected at upscale"))
