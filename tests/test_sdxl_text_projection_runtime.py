"""Check projection layout in the built converter and native loader."""

import ctypes
import json
import os
import platform
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build  # noqa: E402

OPENCLIP = "conditioner.embedders.1.model.text_projection"
LINEAR = "cond_stage_model.1.transformer.text_model.text_projection"
SD3 = "text_encoders.clip_g.transformer.text_model.text_projection"
UNET_INPUT = "model.diffusion_model.input_blocks.0.0.weight"
LABEL_EMBED = "model.diffusion_model.label_emb.0.0.weight"
MATRIX = tuple(range(1, 17))


def transpose(values, cols):
    return tuple(value for col in range(cols) for value in values[col::cols])


def encode(dtype, values):
    if dtype == "BF16":
        return b"".join(struct.pack("<f", value)[2:] for value in values)
    code = {"F16": "e", "F32": "f"}[dtype]
    return struct.pack(f"<{len(values)}{code}", *values)


def write_model(path, tensors):
    header, data = {}, bytearray()
    for name, (dtype, shape, values) in tensors.items():
        start = len(data)
        data.extend(encode(dtype, values))
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(data)]}
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


class Lora(ctypes.Structure):
    _fields_ = [("high_noise", ctypes.c_bool), ("multiplier", ctypes.c_float), ("path", ctypes.c_char_p)]


class SdxlTextProjectionRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        target = os.environ.get("SD_RUNTIME_API_TARGET")
        if not target and sys.platform == "darwin":
            target = "macos-arm64" if platform.machine() == "arm64" else "macos-x64"
        library = None
        if target and sys.platform != "win32":
            config = build.TARGETS[target]
            library = build.BIN_ROOT / target / "lib" / config.library
        if library is None or not library.is_file():
            reason = f"no built macOS or Linux runtime for {target}"
            if os.environ.get("SD_REQUIRE_RUNTIME"):
                raise AssertionError(reason)
            raise unittest.SkipTest(reason)
        cls.target = target
        cls.lib = ctypes.CDLL(str(library))
        cls.lib.sd_dart_progress_enable()
        cls.lib.sd_dart_log_enable()
        cls.lib.str_to_sd_type.argtypes = [ctypes.c_char_p]
        cls.lib.str_to_sd_type.restype = ctypes.c_int
        cls.lib.convert_with_components.argtypes = [ctypes.c_char_p] * 7 + [
            ctypes.c_int, ctypes.c_char_p, ctypes.c_bool, ctypes.c_int, ctypes.POINTER(Lora), ctypes.c_int
        ]
        cls.lib.convert_with_components.restype = ctypes.c_bool
        cls.lib.sd_dart_log_read.argtypes = [
            ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p
        ]
        cls.lib.sd_dart_log_read.restype = ctypes.c_uint64

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def convert(self, source, output="output.safetensors", *, dtype="f32", names=True, clip_g=None, lora=None):
        target = self.root / output
        adapter = ctypes.byref(Lora(False, 1.0, bytes(lora))) if lora else None
        self.assertTrue(self.lib.convert_with_components(
            bytes(source), None, bytes(clip_g) if clip_g else None, None, None, None, bytes(target),
            self.lib.str_to_sd_type(dtype.encode()), b"", names, 1, adapter, int(lora is not None),
        ))
        return target

    def assert_tensor(self, path, name, dtype, shape, values):
        data = path.read_bytes()
        payload = 8 + struct.unpack_from("<Q", data)[0]
        item = json.loads(data[8:payload])[name]
        self.assertEqual(dtype, item["dtype"])
        self.assertEqual(shape, item["shape"])
        start, end = item["data_offsets"]
        self.assertEqual(encode(dtype, values), data[payload + start:payload + end])

    def checkpoint(self, key, dtype, shape, values, **others):
        model = self.root / "checkpoint.safetensors"
        write_model(model, {
            UNET_INPUT: ("F32", [4, 4], MATRIX),
            LABEL_EMBED: ("F32", [4, 4], MATRIX),
            key: (dtype, shape, values),
            **others,
        })
        return model

    def test_single_file(self):
        for dtype, shape in (("F32", [4, 4]), ("F16", [4, 4]), ("BF16", [4, 4]), ("F32", [4, 2])):
            source = self.checkpoint(OPENCLIP, dtype, shape, MATRIX[:shape[0] * shape[1]])
            values = MATRIX[:shape[0] * shape[1]]
            for destination in dict.fromkeys(("F32", "F16", dtype)):
                with self.subTest(source=dtype, shape=shape, destination=destination):
                    output = self.convert(source, dtype=destination.lower())
                    self.assert_tensor(output, LINEAR, destination, shape[::-1], transpose(values, shape[1]))
                    self.assert_tensor(output, LABEL_EMBED, "F32", [4, 4], MATRIX)
            with self.subTest(source=dtype, shape=shape, names=False):
                output = self.convert(source, dtype=dtype.lower(), names=False)
                self.assert_tensor(output, OPENCLIP, dtype, shape, values)

    def test_refiner_key(self):
        source = self.checkpoint(OPENCLIP.replace(".1.", ".0."), "F16", [4, 4], MATRIX)
        self.assert_tensor(self.convert(source), LINEAR.replace(".1.", "."), "F32", [4, 4], transpose(MATRIX, 4))

    def test_linear_and_canonical(self):
        for source_name in (OPENCLIP + ".weight", LINEAR):
            with self.subTest(name=source_name):
                source = self.checkpoint(source_name, "F16", [4, 4], MATRIX, **{
                    "conditioner.embedders.1.model.transformer.resblocks.0.ln_1.weight": ("F16", [4], MATRIX[:4]),
                })
                output = self.convert(source, dtype="f16")
                self.assert_tensor(output, LINEAR, "F16", [4, 4], MATRIX)

    def test_diffusers_directory(self):
        model = self.root / "diffusers"
        for folder, filename, tensors in (
            ("unet", "diffusion_pytorch_model.safetensors", {
                "down_blocks.0.resnets.0.conv1.weight": ("F32", [4, 4], MATRIX),
                "add_embedding.linear_1.weight": ("F32", [4, 4], MATRIX),
            }),
            ("text_encoder_2", "model.safetensors", {"text_projection.weight": ("F16", [4, 4], MATRIX)}),
        ):
            directory = model / folder
            directory.mkdir(parents=True)
            write_model(directory / filename, tensors)
        self.assert_tensor(self.convert(model, dtype="f16"), LINEAR, "F16", [4, 4], MATRIX)

    def test_sd1_and_sd2(self):
        for width in (768, 1024):
            with self.subTest(encoder_width=width):
                source = self.root / "sd.safetensors"
                write_model(source, {
                    UNET_INPUT: ("F32", [4, 4], MATRIX),
                    "model.diffusion_model.middle_block.1.weight": ("F32", [4, 4], MATRIX),
                    "cond_stage_model.model.token_embedding.weight": ("F16", [2, width], (1,) * (2 * width)),
                    "cond_stage_model.model.text_projection": ("F16", [4, 4], MATRIX),
                })
                output = self.convert(source, dtype="f16")
                self.assert_tensor(output, LINEAR.replace(".1.", "."), "F16", [4, 4], MATRIX)

    def test_sd3_single_file_and_split(self):
        source = self.root / "sd3.safetensors"
        marker = {"model.diffusion_model.joint_blocks.0.weight": ("F32", [4, 4], MATRIX)}
        write_model(source, {**marker, SD3.replace("text_model.", "") + ".weight": ("F16", [4, 4], MATRIX)})
        self.assert_tensor(self.convert(source, dtype="f16"), SD3, "F16", [4, 4], MATRIX)
        write_model(source, marker)
        clip_g = self.root / "clip_g.safetensors"
        write_model(clip_g, {"text_projection.weight": ("F16", [4, 4], MATRIX)})
        self.assert_tensor(self.convert(source, dtype="f16", clip_g=clip_g), SD3, "F16", [4, 4], MATRIX)

    def test_gguf_round_trip(self):
        # Every row and column has a maximum of 127, so Q8_0 has scale 1 in both layouts.
        values = tuple(127 if row == col else (3 * row + col) % 19 - 9
                       for row in range(32) for col in range(32))
        for dtype in ("f32", "f16", "q8_0"):
            with self.subTest(dtype=dtype):
                source = self.checkpoint(OPENCLIP, "F32", [32, 32], values)
                raw = self.convert(source, "raw.gguf", dtype=dtype, names=False)
                self.assert_tensor(self.convert(raw, names=False), OPENCLIP, "F32", [32, 32], values)
                self.assert_tensor(self.convert(raw), LINEAR, "F32", [32, 32], transpose(values, 32))
                canonical = self.convert(raw, "canonical.gguf", dtype=dtype)
                self.assert_tensor(self.convert(canonical), LINEAR, "F32", [32, 32], transpose(values, 32))
                legacy = self.checkpoint(LINEAR, "F32", [32, 32], values)
                legacy_gguf = self.convert(legacy, "legacy.gguf", dtype=dtype, names=False)
                self.assert_tensor(self.convert(legacy_gguf), LINEAR, "F32", [32, 32], values)

    def test_f32_projection_is_loaded_instead_of_bound_to_mmap(self):
        build_dir = build.BUILD_ROOT / self.target
        if not (build_dir / "CMakeCache.txt").is_file():
            reason = f"no CMake build tree for the {self.target} native mmap probe"
            if os.environ.get("SD_REQUIRE_RUNTIME"):
                self.fail(reason)
            self.skipTest(reason)
        result = subprocess.run(
            ["cmake", "--build", str(build_dir), "--config", "Release", "--target", "sd_projection_mmap_test", "-j", "2"],
            capture_output=True, text=True, timeout=300,
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        source = self.checkpoint(OPENCLIP, "F32", [4, 4], MATRIX)
        result = subprocess.run(
            [str(build_dir / "bin" / "sd_projection_mmap_test"), str(source)],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_quantized_projection_with_narrow_transposed_rows_exports_as_f32(self):
        # Each source row fills one Q8_0 block with scale 1. The transposed rows have two elements.
        values = (127, *range(1, 32), 127, *range(30, -1, -1))
        source = self.checkpoint(OPENCLIP, "F32", [2, 32], values)
        raw = self.convert(source, "narrow.gguf", dtype="q8_0", names=False)
        # GGUF tensor entries store the projection's name, two dimensions and its ggml type.
        encoded_name = struct.pack("<Q", len(OPENCLIP)) + OPENCLIP.encode()
        data = raw.read_bytes()
        metadata = data.index(encoded_name) + len(encoded_name)
        self.assertEqual((2, 32, 2, 8), struct.unpack_from("<IQQI", data, metadata))
        output = self.convert(raw, dtype="q8_0")
        self.assert_tensor(output, LINEAR, "F32", [32, 2], transpose(values, 32))

    def test_lora_merge_preserves_adapter_on_another_encoder_weight(self):
        layer = "te2.text_model.encoder.layers.0.self_attn.out_proj"
        source = self.checkpoint(OPENCLIP, "F32", [4, 2], MATRIX[:8], **{
            "conditioner.embedders.1.model.transformer.resblocks.0.attn.out_proj.weight": ("F32", [4, 4], MATRIX),
        })
        adapter = self.root / "adapter.safetensors"
        write_model(adapter, {
            layer + ".lora_down.weight": ("F32", [2, 4], (1, 2, 3, 4, 1, 0, 0, 1)),
            layer + ".lora_up.weight": ("F32", [4, 2], (1, 0, 0, 1, 1, 1, 0, 2)),
        })
        merged = (2, 4, 6, 8, 6, 6, 7, 9, 11, 12, 14, 17, 15, 14, 15, 18)
        after = 0
        while sequence := self.lib.sd_dart_log_read(after, None, 0, None, None):
            after = sequence
        for names, layer_name in (
            (True, layer.replace("te2.", "cond_stage_model.1.transformer.") + ".weight"),
            (False, "conditioner.embedders.1.model.transformer.resblocks.0.attn.out_proj.weight"),
        ):
            with self.subTest(names=names):
                line = ctypes.create_string_buffer(4096)
                output = self.convert(source, "merged.safetensors", names=names, lora=adapter)
                self.assert_tensor(output, layer_name, "F32", [4, 4], merged)
                found = False
                while sequence := self.lib.sd_dart_log_read(after, line, len(line), None, None):
                    after = sequence
                    found |= b"(2 / 2) LoRA tensors have been applied" in line.value
                self.assertTrue(found)
                if names:
                    self.assert_tensor(output, LINEAR, "F32", [2, 4], transpose(MATRIX[:8], 2))
                else:
                    self.assert_tensor(output, OPENCLIP, "F32", [4, 2], MATRIX[:8])
                    self.assert_tensor(self.convert(output), LINEAR, "F32", [2, 4], transpose(MATRIX[:8], 2))
