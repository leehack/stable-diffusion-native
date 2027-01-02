"""Runs the owner image programs against the built runtime and a synthetic model."""

import array
import hashlib
import json
import math
import os
import random
import re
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
SD_CLI = os.environ.get("SD_IP_ADAPTER_SD_CLI", "")
STOCK_PLUS = (build.UPSTREAM_DIR / "dgl-templates/ip_adapter/ip-adapter-plus-sd1-5.dgl")
PLUS_REFERENCE = REPO_ROOT / "tests/fixtures/ip_adapter/plus-sd15.dgl"
STOCK_SHA256 = "0017eb2958866165de25c0326c1261243703a50b7c34fc2e8f7b18bdb7739a9f"


class PlusReferenceTest(unittest.TestCase):
    def test_reference_only_selects_penultimate_hidden_states(self):
        source = STOCK_PLUS.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(source).hexdigest(), STOCK_SHA256)
        fixed = source.replace(b"encode_vision(vision, reference)", b"encode_vision(vision, reference, clip_skip = 2)")
        fixed = fixed.replace(b"encode_vision(vision, reference, zero_input",
                              b"encode_vision(vision, reference, clip_skip = 2, zero_input")
        self.assertEqual(PLUS_REFERENCE.read_bytes().replace(b"\r\n", b"\n"), fixed)


# Ranges that keep the synthetic model's images away from all black or white.
WEIGHT_SCALE = (-0.1, 0.1)
DECODER_SCALE = (-0.05, 0.05)
WIDTHS = {"F32": 4, "F16": 2, "BF16": 2, "I32": 4, "I64": 8}


def write_tensors(path, tensors, *, sparse=False):
    """Zero-filled tensors given as name: shape, or name: (dtype, shape)."""
    header, blobs, offset = {}, {}, 0
    for name, value in tensors.items():
        dtype, shape = value if isinstance(value[0], str) else ("F32", value)
        header[name] = {"dtype": dtype, "shape": shape}
        size = WIDTHS[dtype] * math.prod(shape)
        if sparse:
            header[name]["data_offsets"] = [offset, offset + size]
            offset += size
        else:
            blobs[name] = bytes(size)
    if sparse:
        payload = json.dumps(header).encode()
        payload += b" " * (-len(payload) % 8)
        with path.open("wb") as stream:
            stream.write(struct.pack("<Q", len(payload)) + payload)
            stream.truncate(stream.tell() + offset)
    else:
        write_fixture_safetensors(path, header, blobs)


def adapter_tensors(dtype="F32"):
    shapes = {"image_proj.proj.weight": (3072, 1024), "image_proj.proj.bias": (3072,),
              "image_proj.norm.weight": (768,), "image_proj.norm.bias": (768,),
              "ip_adapter.1.to_k_ip.weight": (320, 768), "ip_adapter.1.to_v_ip.weight": (320, 768)}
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
        "flat-projection": ({"image_proj.proj.weight": (3072,)}, "no classic image projection"),
        "uneven-attention": ({"ip_adapter.1.to_v_ip.weight": (640, 768)}, attention),
        "wrong-unet-width": ({"ip_adapter.1.to_k_ip.weight": (640, 768),
                              "ip_adapter.1.to_v_ip.weight": (640, 768)}, attention),
        "wrong-attention-width": ({"ip_adapter.1.to_k_ip.weight": (320, 769)}, attention),
        "integer-key": ({"ip_adapter.1.to_k_ip.weight": ("I32", (320, 768))}, float_only),
        "long-value": ({"ip_adapter.1.to_v_ip.weight": ("I64", (320, 768))}, float_only),
        "integer-projection": ({"image_proj.proj.weight": ("I32", (3072, 1024))}, float_only),
        "long-projection": ({"image_proj.proj.weight": ("I64", (3072, 1024))}, float_only),
    }
    cases = [(name, {**good, **changes}, reason) for name, (changes, reason) in layouts.items()]
    cases.append(("faceid", {**{k: v for k, v in good.items() if "proj.weight" not in k},
                             "image_proj.proj.0.weight": (3072, 1024)}, "no classic image projection"))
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
    gguf_adapter = directory / "adapter-F16.gguf"
    write_gguf(gguf_adapter, {name: (shape[::-1], 1) for name, (_, shape) in adapter_tensors().items()})
    cases.append((gguf_adapter, vision, "-"))
    quantized = directory / "vision-Q8_0.gguf"
    write_gguf(quantized, {"vision_model.encoder.layers.0.self_attn.k_proj.weight": ((32, 32), 8)})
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


def plus_adapter_tensors(dim=64):
    return {
        "image_proj.latents": (1, 16, dim),
        "image_proj.proj_in.weight": (dim, 1280),
        "image_proj.proj_in.bias": (dim,),
        "image_proj.proj_out.weight": (768, dim),
        "image_proj.proj_out.bias": (768,),
        "image_proj.norm_out.weight": (768,),
        "image_proj.norm_out.bias": (768,),
        **{"image_proj.layers.0." + name: shape for name, shape in {
            "0.norm1.weight": (dim,), "0.norm1.bias": (dim,),
            "0.norm2.weight": (dim,), "0.norm2.bias": (dim,),
            "0.to_q.weight": (dim, dim), "0.to_kv.weight": (2 * dim, dim),
            "0.to_out.weight": (dim, dim), "1.0.weight": (dim,), "1.0.bias": (dim,),
            "1.1.weight": (256, dim), "1.3.weight": (dim, 256),
        }.items()},
        "ip_adapter.1.to_k_ip.weight": (320, 768),
        "ip_adapter.1.to_v_ip.weight": (320, 768),
    }


def plus_vision_tensors():
    prefix = "vision_model."
    shapes = {
        "embeddings.patch_embedding.weight": (1280, 3, 14, 14),
        "embeddings.class_embedding": (1280,),
        "embeddings.position_embedding.weight": (257, 1280),
        "pre_layernorm.weight": (1280,), "pre_layernorm.bias": (1280,),
        "post_layernorm.weight": (1280,), "post_layernorm.bias": (1280,),
    }
    for layer in range(32):
        for name in ("layer_norm1", "layer_norm2"):
            for suffix in ("weight", "bias"):
                shapes[f"encoder.layers.{layer}.{name}.{suffix}"] = (1280,)
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            shapes[f"encoder.layers.{layer}.self_attn.{name}.weight"] = (1280, 1280)
            shapes[f"encoder.layers.{layer}.self_attn.{name}.bias"] = (1280,)
        for name, shape in (("fc1", (5120, 1280)), ("fc2", (1280, 5120))):
            shapes[f"encoder.layers.{layer}.mlp.{name}.weight"] = shape
            shapes[f"encoder.layers.{layer}.mlp.{name}.bias"] = (shape[0],)
    return {"visual_projection.weight": ("F16", (1024, 1280)),
            **{prefix + k: ("F16", v) for k, v in shapes.items()}}


def plus_file_cases(directory):
    adapter = directory / "plus-adapter.safetensors"
    vision = directory / "plus-vision.safetensors"
    write_tensors(adapter, plus_adapter_tensors())
    write_tensors(vision, plus_vision_tensors(), sparse=True)
    cases = [(adapter, vision, "-")]

    def bad_adapter(name, reason, shapes):
        path = directory / f"plus-{name}.safetensors"
        write_tensors(path, shapes)
        cases.append((path, vision, reason))

    good = plus_adapter_tensors()
    bad_adapter("classic", "no Plus image projection", adapter_tensors())
    bad_adapter("bad-head", "invalid latent dimensions", plus_adapter_tensors(dim=65))
    bad_adapter("sdxl", "inconsistent shapes", {**good, "image_proj.proj_out.weight": (2048, 64)})
    bad_adapter("vision-input", "inconsistent shapes", {**good, "image_proj.proj_in.weight": (64, 1024)})
    bad_adapter("no-layers", "no resampler layers", {k: v for k, v in good.items() if ".layers." not in k})
    bad_adapter("skipped-layer", "noncontiguous resampler layers",
                {**good, "image_proj.layers.2.0.to_q.weight": (64, 64)})
    bad_adapter("wrong-kv", "inconsistent shapes", {**good, "image_proj.layers.0.0.to_kv.weight": (64, 64)})
    bad_adapter("integer", "not a floating-point tensor", {**good, "image_proj.latents": ("I32", (1, 16, 64))})
    bad_adapter("orphan-value", "inconsistent shapes", {**good, "ip_adapter.3.to_v_ip.weight": (320, 768)})
    bad_adapter("wrong-kv-width", "inconsistent shapes", {
        **good, "ip_adapter.1.to_k_ip.weight": (640, 768), "ip_adapter.1.to_v_ip.weight": (640, 768)})
    bad_adapter("flat-safetensors", "invalid latent dimensions", {
        **plus_adapter_tensors(dim=768), "image_proj.latents": (16, 768)})
    for name, payload in (("malformed", b"\x05\x00\x00\x00\x00\x00\x00\x00{...."),
                          ("truncated", adapter.read_bytes()[:-1])):
        path = directory / f"plus-{name}.safetensors"
        path.write_bytes(payload)
        cases.append((path, vision, "cannot read the IP-Adapter file"))

    for name, header in (
        ("missing-offsets", {"image_proj.latents.comfy_quant": {"dtype": "U8", "shape": [16]}}),
        ("fractional-shape", {"image_proj.latents": {"dtype": "F16", "shape": [0.5], "data_offsets": [0, 0]}}),
    ):
        path = directory / f"plus-{name}.safetensors"
        payload = json.dumps(header).encode()
        path.write_bytes(struct.pack("<Q", len(payload)) + payload)
        cases.append((path, vision, "cannot read the IP-Adapter file"))

    good_vision = plus_vision_tensors()
    key = "vision_model.encoder.layers.30.self_attn.k_proj.weight"
    for name, shapes in (
        ("short", {k: v for k, v in good_vision.items() if ".layers.30." not in k}),
        ("no-projection", {k: v for k, v in good_vision.items() if k != "visual_projection.weight"}),
        ("width", {**good_vision, key: ("F16", (1280, 1024))}),
        ("integer", {**good_vision, key: ("I32", (1280, 1280))}),
    ):
        path = directory / f"plus-vision-{name}.safetensors"
        write_tensors(path, shapes, sparse=True)
        cases.append((adapter, path, "vision encoder tensor"))
    return cases


def write_gguf(path, tensors):
    """Zero-filled GGUF tensors with their declared GGML axis order."""
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 0))
    offset = 0
    for name, (shape, kind) in tensors.items():
        name = name.encode()
        header += struct.pack("<Q", len(name)) + name
        header += struct.pack("<I", len(shape))
        header += struct.pack(f"<{len(shape)}QIQ", *shape, kind, offset)
        count = math.prod(shape)
        size = count * 2 if kind == 1 else count // 32 * 34  # F16 or Q8_0.
        offset += size + (-size % 32)
    with path.open("wb") as stream:
        stream.write(header + bytes(-len(header) % 32))
        stream.truncate(stream.tell() + offset)


def plus_gguf_cases(directory, vision):
    def tensors(width):
        return {name: (shape[::-1], 1) for name, shape in plus_adapter_tensors(dim=width).items()}

    latent = "image_proj.latents"
    invalid = "invalid latent dimensions"
    cases = (
        ("collapsed", (768, 16), 768, "-"),
        ("batch-one", (768, 16, 1), 768, "-"),
        ("width", (64, 16), 64, invalid),
        ("tokens", (768, 15), 768, invalid),
        ("batches", (768, 16, 2), 768, invalid),
        ("rank-one", (768,), 768, invalid),
        ("rank-four", (768, 16, 1, 1), 768, invalid),
    )
    for name, shape, width, reason in cases:
        path = directory / f"plus-{name}.gguf"
        write_gguf(path, {**tensors(width), latent: (shape, 1)})
        yield path, vision, reason
    quantized = directory / "plus-quantized.gguf"
    write_gguf(quantized, {**tensors(768), "image_proj.layers.0.0.to_q.weight": ((768, 768), 8),
                          latent: ((768, 16), 1)})
    yield quantized, vision, "not a floating-point tensor"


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

    @unittest.skipUnless(MODEL_DIR and SD_CLI, "set SD_IP_ADAPTER_MODEL_DIR and SD_IP_ADAPTER_SD_CLI")
    def test_plus_matches_upstream_template(self):
        models = Path(MODEL_DIR)
        model, vision, adapter = [models / name for name in
                                  ("sd15.safetensors", "clip-vit-h.safetensors", "ip-adapter-plus_sd15.safetensors")]
        self.assertTrue(all(path.is_file() for path in (model, vision, adapter)))
        file_cases(self.binary.parent)
        cases = plus_file_cases(self.binary.parent)
        cases_by_name = {path.name: path for path, _, _ in cases}
        invalid_adapter = cases_by_name["plus-integer.safetensors"]
        invalid_vision = self.binary.parent / "vision-key-I32.safetensors"
        backend = os.environ.get("SD_IP_ADAPTER_BACKEND", "cpu")
        size, steps = os.environ.get("SD_IP_ADAPTER_SIZE", "256"), os.environ.get("SD_IP_ADAPTER_STEPS", "4")
        output = Path(os.environ.get("SD_IP_ADAPTER_OUTPUT_DIR") or self.binary.parent)
        print(self.run_binary(
            "ip-adapter-plus-parity" if backend == "cpu" else "ip-adapter-plus",
            str(model), str(vision), str(adapter), backend, size, steps, str(output),
            str(invalid_adapter), str(invalid_vision), str(models / "ip-adapter_sd15.safetensors"),
            timeout=3600), flush=True)

        self.compare_plus_with_cli(model, vision, adapter, backend, size, steps, output)

    def compare_plus_with_cli(self, model, vision, adapter, backend, size, steps, output):
        # The DGL CLI does not forward --backend to its model loaders. Hide
        # Metal devices from the CPU run so the template stays byte-identical.
        env = dict(os.environ)
        env["GGML_METAL_DEVICES"] = "0" if backend == "cpu" else "1"
        owner = (output / "orange.ppm").read_bytes().split(b"\n", 3)[3]
        for name, template in (("reference", PLUS_REFERENCE), ("stock", STOCK_PLUS)):
            image = output / f"{name}.png"
            raw = output / f"{name}.rgb"
            overrides = {"weights": model, "vision_encoder_path": vision, "ip_adapter_path": adapter,
                         "input_path": output / "reference.ppm", "output_path": image, "prompt": "a lighthouse",
                         "negative_prompt": "", "seed": 7, "width": size, "height": size, "steps": steps,
                         "cfg_scale": 7.0, "method": "euler", "scheduler": "discrete"}
            command = [SD_CLI, "-M", "dgl", "--script", str(template), "--threads", "2", "-v"]
            for key, value in overrides.items():
                command += ["--dgl-arg", f"{key}={value}"]
            with (output / f"{name}.log").open("w") as log:
                result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
            log = (output / f"{name}.log").read_text(errors="replace")
            self.assertEqual(result.returncode, 0, log)
            expected_device = "CPU" if backend == "cpu" else backend
            self.assertRegex(log, rf"unet compute buffer size:[^\n]* on {re.escape(expected_device)} \(")
            self.run_binary("rgb", str(image), str(raw), size)
            pixels = raw.read_bytes()
            self.assertEqual(len(pixels), len(owner))
            if name == "reference":
                self.assertTrue(pixels == owner, f"owner RGB {hashlib.sha256(owner).hexdigest()} differs from "
                                                   f"CLI RGB {hashlib.sha256(pixels).hexdigest()}")
            else:
                differences = [abs(a - b) for a, b in zip(pixels, owner)]
                print(f"stock template: {sum(d != 0 for d in differences)}/{len(differences)} changed channels, "
                      f"mean delta {sum(differences) / len(differences):.4f}, max delta {max(differences)}")
                self.assertNotEqual(pixels, owner)
            print(f"{backend} {name} RGB SHA-256: {hashlib.sha256(pixels).hexdigest()}", flush=True)

    def test_every_program_compiles(self):
        self.run_binary("status")

    def test_programs_keep_the_guarantees_of_a_generation(self):
        adapter, vision, _ = file_cases(self.binary.parent)[0]
        self.run_binary("run", str(self.model), "cpu", str(adapter), str(vision))

    def test_plus_model_files_are_checked_before_they_load(self):
        cases = plus_file_cases(self.binary.parent)
        self.run_binary("plus-files", str(self.model), "cpu", *(str(value) for case in cases for value in case))
        adapter, vision, _ = cases[0]
        self.run_binary("files", str(self.model), "cpu", str(adapter), str(vision), "no classic image projection")

    def test_plus_gguf_latents_are_checked_before_they_load(self):
        vision = self.binary.parent / "plus-gguf-vision.safetensors"
        write_tensors(vision, plus_vision_tensors(), sparse=True)
        cases = plus_gguf_cases(self.binary.parent, vision)
        self.run_binary("plus-files", str(self.model), "cpu", *(str(value) for case in cases for value in case))

    def test_model_files_are_checked_before_they_load(self):
        arguments = [str(value) for case in file_cases(self.binary.parent) for value in case]
        self.run_binary("files", str(self.model), "cpu", *arguments)


if __name__ == "__main__":
    unittest.main()
