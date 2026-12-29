"""Runs the owner image programs against the built runtime and a synthetic model."""

import array
import json
import math
import os
import random
import struct
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_exit_teardown_runtime import COMPILER, REPO_ROOT, build, build_test
from test_fp8_runtime import write_safetensors as write_fixture_safetensors

SOURCE = REPO_ROOT / "tests/native/program_runtime_test.cpp"
# Optional real weights: sd15.safetensors, clip-vit-h.safetensors and
# ip-adapter_sd15.safetensors. SD_IP_ADAPTER_BACKEND (cpu), _SIZE (256) and
# _STEPS (4) set the run, and SD_IP_ADAPTER_OUTPUT_DIR (a temporary directory)
# keeps its images.
MODEL_DIR = os.environ.get("SD_IP_ADAPTER_MODEL_DIR", "")


# Ranges that keep the synthetic model's images away from all black or white.
WEIGHT_SCALE = (-0.1, 0.1)
DECODER_SCALE = (-0.05, 0.05)
WIDTHS = {"F32": 4, "F16": 2, "BF16": 2, "I32": 4, "I64": 8}


def write_tensors(path, tensors):
    """Zero-filled tensors given as name: shape, or name: (dtype, shape)."""
    header, blobs = {}, {}
    for name, value in tensors.items():
        dtype, shape = value if isinstance(value[0], str) else ("F32", value)
        header[name] = {"dtype": dtype, "shape": shape}
        blobs[name] = bytes(WIDTHS[dtype] * math.prod(shape))
    write_fixture_safetensors(path, header, blobs)


def adapter_tensors(dtype="F32"):
    shapes = {"image_proj.proj.weight": (12, 1024), "image_proj.proj.bias": (12,),
              "image_proj.norm.weight": (3,), "image_proj.norm.bias": (3,),
              "ip_adapter.1.to_k_ip.weight": (8, 3), "ip_adapter.1.to_v_ip.weight": (8, 3)}
    return {name: (dtype, shape) for name, shape in shapes.items()}


def vision_tensors(dtype="F32"):
    return {"vision_model.encoder.layers.0.self_attn.k_proj.weight": (dtype, (32, 32)),
            "visual_projection.weight": (dtype, (32, 32)),
            "vision_model.embeddings.position_ids": ("I64", (1, 257)),
            "text_model.embeddings.position_ids": ("I64", (1, 77))}


def bad_adapters(directory):
    """Adapter files that must be refused, as (path, part of the reason)."""
    good = adapter_tensors()
    projection = "image projection has inconsistent shapes"
    attention = "IP-Adapter attention weights"
    float_only = "is not a floating-point tensor"
    layouts = {
        "zero-tokens": ({"image_proj.proj.weight": (0, 1024), "image_proj.proj.bias": (0,)}, projection),
        "indivisible": ({"image_proj.proj.weight": (10, 1024), "image_proj.proj.bias": (10,)}, projection),
        "zero-width": ({"image_proj.norm.weight": (0,), "image_proj.norm.bias": (0,)}, projection),
        "wrong-embedding": ({"image_proj.proj.weight": (12, 4)}, projection),
        "wrong-bias": ({"image_proj.proj.bias": (9,)}, projection),
        "flat-projection": ({"image_proj.proj.weight": (12,)}, "no classic image projection"),
        "uneven-attention": ({"ip_adapter.1.to_v_ip.weight": (9, 3)}, attention),
        "wrong-attention-width": ({"ip_adapter.1.to_k_ip.weight": (8, 4)}, attention),
        "integer-key": ({"ip_adapter.1.to_k_ip.weight": ("I32", (8, 3))}, float_only),
        "long-value": ({"ip_adapter.1.to_v_ip.weight": ("I64", (8, 3))}, float_only),
        "integer-projection": ({"image_proj.proj.weight": ("I32", (12, 1024))}, float_only),
        "long-projection": ({"image_proj.proj.weight": ("I64", (12, 1024))}, float_only),
    }
    cases = [(name, {**good, **changes}, reason) for name, (changes, reason) in layouts.items()]
    cases.append(("faceid", {**{k: v for k, v in good.items() if "proj.weight" not in k},
                             "image_proj.proj.0.weight": (12, 1024)}, "no classic image projection"))
    cases.append(("no-attention", {k: v for k, v in good.items() if "_ip" not in k}, "no attention weights"))
    result = []
    for name, tensors, reason in cases:
        result.append((directory / f"{name}.safetensors", reason))
        write_tensors(result[-1][0], tensors)
    return result


def file_cases(directory):
    """(adapter, vision encoder, part of the reason or "-" for accepted files)."""
    cases = []
    for dtype in ("F32", "F16", "BF16"):
        adapter = directory / f"adapter-{dtype}.safetensors"
        vision = directory / f"vision-{dtype}.safetensors"
        write_tensors(adapter, adapter_tensors(dtype))
        write_tensors(vision, vision_tensors(dtype))
        cases.append((adapter, vision, "-"))
    adapter, vision = cases[0][0], cases[0][1]
    quantized = directory / "vision-Q8_0.gguf"
    write_q8_gguf(quantized, "vision_model.encoder.layers.0.self_attn.k_proj.weight", 32, 32)
    cases.append((adapter, quantized, "-"))
    cases += [(path, vision, reason) for path, reason in bad_adapters(directory)]
    for name, tensor in (("key-I32", ("I32", (32, 32))), ("key-I64", ("I64", (32, 32)))):
        path = directory / f"vision-{name}.safetensors"
        write_tensors(path, {**vision_tensors(), "vision_model.encoder.layers.0.self_attn.k_proj.weight": tensor})
        cases.append((adapter, path, "vision encoder tensor"))
    path = directory / "vision-long-projection.safetensors"
    write_tensors(path, {**vision_tensors(), "visual_projection.weight": ("I64", (32, 32))})
    cases.append((adapter, path, "vision encoder tensor"))
    cases.append((directory / "absent.safetensors", vision, "cannot read the IP-Adapter file"))
    cases.append((adapter, directory / "absent.safetensors", "cannot read the vision encoder file"))
    return cases


def write_q8_gguf(path, name, columns, rows):
    name = name.encode()
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + struct.pack("<Q", len(name)) + name
    header += struct.pack("<IQQIQ", 2, columns, rows, 8, 0)
    # A Q8_0 block is a float scale and 32 values.
    path.write_bytes(header + bytes(-len(header) % 32 + rows * columns // 32 * 36))


def randomize(model):
    """Varies the weights, so that prompts, guidance and samplers change the image."""
    data = bytearray(model.read_bytes())
    size = struct.unpack("<Q", data[:8])[0]
    values = random.Random(0)
    for name, tensor in sorted(json.loads(data[8:8 + size]).items()):
        if name == "__metadata__":
            continue
        start, end = tensor["data_offsets"]
        scale = DECODER_SCALE if name.startswith("tae.decoder.") else WEIGHT_SCALE
        count = (end - start) // 4
        data[8 + size + start:8 + size + end] = array.array(
            "f", (values.uniform(*scale) for _ in range(count))).tobytes()
    model.write_bytes(data)


class ProgramRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform not in ("linux", "darwin") or not COMPILER:
            raise unittest.SkipTest("needs a macOS or Linux runtime and compiler")
        arch = "arm64" if platform.machine() in ("arm64", "aarch64") else "x64"
        system = "macos" if sys.platform == "darwin" else "linux"
        target = os.environ.get("SD_RUNTIME_API_TARGET", f"{system}-{arch}")
        library = build.BIN_ROOT / target / "lib" / build.TARGETS[target].library
        if not library.is_file():
            message = f"no runtime at {library}; build {target} first"
            if os.environ.get("SD_REQUIRE_RUNTIME"):
                raise AssertionError(message)
            raise unittest.SkipTest(message)
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.binary = Path(directory.name) / "program_runtime_test"
        build_test(library, cls.binary, source=SOURCE)
        maker = Path(directory.name) / "make_model"
        build_test(library, maker)
        # A path the program text has to escape.
        odd = Path(directory.name) / 'a "quoted" } dir'
        odd.mkdir()
        cls.model = odd / "model.safetensors"
        subprocess.run([str(maker), "make-model", str(cls.model)], check=True, timeout=600)
        randomize(cls.model)

    def run_binary(self, *args, timeout=600):
        result = subprocess.run([str(self.binary), *args], capture_output=True, text=True,
                                timeout=timeout, errors="replace")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    @unittest.skipUnless(MODEL_DIR, "set SD_IP_ADAPTER_MODEL_DIR to the pinned weights")
    def test_ip_adapter_on_real_weights(self):
        models = Path(MODEL_DIR)
        file_cases(self.binary.parent)
        output = os.environ.get("SD_IP_ADAPTER_OUTPUT_DIR") or str(self.binary.parent)
        print(self.run_binary(
            "ip-adapter", str(models / "sd15.safetensors"), str(models / "clip-vit-h.safetensors"),
            str(models / "ip-adapter_sd15.safetensors"), os.environ.get("SD_IP_ADAPTER_BACKEND", "cpu"),
            os.environ.get("SD_IP_ADAPTER_SIZE", "256"), os.environ.get("SD_IP_ADAPTER_STEPS", "4"), output,
            str(self.binary.parent / "integer-key.safetensors"), str(self.binary.parent / "vision-key-I32.safetensors"),
            *(str(path) for path, _ in bad_adapters(self.binary.parent)), timeout=3600), flush=True)

    def test_every_program_compiles(self):
        self.run_binary("status")

    def test_programs_keep_the_guarantees_of_a_generation(self):
        adapter, vision, _ = file_cases(self.binary.parent)[0]
        self.run_binary("run", str(self.model), "cpu", str(adapter), str(vision))

    def test_model_files_are_checked_before_they_load(self):
        arguments = [str(value) for case in file_cases(self.binary.parent) for value in case]
        self.run_binary("files", str(self.model), "cpu", *arguments)


if __name__ == "__main__":
    unittest.main()
