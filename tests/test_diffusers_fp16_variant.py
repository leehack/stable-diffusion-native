"""Exercise Diffusers variant selection in the compiled native runtime."""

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

from tests.test_sdxl_text_projection_runtime import build, write_model

COMPONENTS = {
    "unet": ("diffusion_pytorch_model", "unet."),
    "vae": ("diffusion_pytorch_model", "vae."),
    "text_encoder": ("model", "te."),
    "text_encoder_2": ("model", "te.1."),
}


def weight(root, component, fp16=False):
    base, _ = COMPONENTS[component]
    suffix = ".fp16.safetensors" if fp16 else ".safetensors"
    return root / component / (base + suffix)


def make_directory(root, *, family="sdxl", variants=(), value=1):
    width = 1024 if family == "sd2" else 768
    tensors = {
        "unet": {
            "down_blocks.0.resnets.0.conv1.weight": ("F16", [4, 4], (value,) * 16),
            "mid_block.resnets.1.conv1.weight": ("F16", [1], (value,)),
        },
        "vae": {"decoder.conv_out.bias": ("F16", [1], (value + 1,))},
        "text_encoder": {
            "text_model.embeddings.token_embedding.weight":
                ("F16", [1, width], (value + 2,) * width),
        },
    }
    if family == "sdxl":
        tensors["unet"]["add_embedding.linear_1.weight"] = ("F16", [1], (value,))
        tensors["text_encoder_2"] = {"text_projection.weight": ("F16", [1, 1], (value + 3,))}
    for component, entries in tensors.items():
        path = weight(root, component, component in variants)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_model(path, entries)


def read_tensors(path):
    data = path.read_bytes()
    payload = 8 + struct.unpack_from("<Q", data)[0]
    tensors = {}
    for name, spec in json.loads(data[8:payload]).items():
        if name != "__metadata__":
            start, end = spec["data_offsets"]
            tensors[name] = (spec["dtype"], spec["shape"], data[payload + start:payload + end])
    return tensors


class DiffusersFp16VariantTest(unittest.TestCase):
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
        cls.build_dir = build.BUILD_ROOT / target
        cls.lib = ctypes.CDLL(str(library))
        cls.lib.sd_dart_log_enable()
        cls.lib.sd_dart_log_read.argtypes = [
            ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.lib.sd_dart_log_read.restype = ctypes.c_uint64
        cls.lib.str_to_sd_type.argtypes = [ctypes.c_char_p]
        cls.lib.str_to_sd_type.restype = ctypes.c_int
        cls.lib.convert_with_components.argtypes = [ctypes.c_char_p] * 7 + [
            ctypes.c_int, ctypes.c_char_p, ctypes.c_bool, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ]
        cls.lib.convert_with_components.restype = ctypes.c_bool

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="sd-diffusers-fp16-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.log_sequence = 0

    def convert(self, source):
        target = self.root / "output.safetensors"
        if not self.lib.convert_with_components(
            bytes(source), None, None, None, None, None, bytes(target),
            self.lib.str_to_sd_type(b"f16"), b"", False, 1, None, 0,
        ):
            return None
        return read_tensors(target)

    def read_log(self):
        lines = []
        line = ctypes.create_string_buffer(4096)
        while sequence := self.lib.sd_dart_log_read(self.log_sequence, line, len(line), None, None):
            self.log_sequence = sequence
            lines.append(line.value)
        return lines

    def failure_log(self, source):
        self.read_log()
        self.assertIsNone(self.convert(source))
        lines = self.read_log()
        self.assertTrue(lines, "missing diagnostic for rejected Diffusers model")
        return lines

    def assert_components(self, tensors, components):
        self.assertIsNotNone(tensors, "the shared library rejected the Diffusers directory")
        for component in components:
            prefix = COMPONENTS[component][1]
            self.assertTrue(any(name.startswith(prefix) for name in tensors), prefix)

    def test_all_fp16_matches_canonical_for_sd1_sd2_sdxl(self):
        for family in ("sd1", "sd2", "sdxl"):
            with self.subTest(family=family):
                canonical = self.root / family / "canonical"
                variant = self.root / family / "variant"
                make_directory(canonical, family=family)
                make_directory(variant, family=family, variants=COMPONENTS)
                reference = self.convert(canonical)
                components = COMPONENTS if family == "sdxl" else ("unet", "vae", "text_encoder")
                self.assert_components(reference, components)
                self.assertEqual(reference, self.convert(variant))

    def test_canonical_wins_with_distinct_fp16_tensors(self):
        model = self.root / "dual"
        make_directory(model)
        reference = self.convert(model)
        self.assert_components(reference, COMPONENTS)
        variants = self.root / "variants"
        make_directory(variants, variants=COMPONENTS, value=20)
        for component in COMPONENTS:
            weight(variants, component, True).rename(weight(model, component, True))
        self.assertEqual(reference, self.convert(model))

    def test_mixed_directory_ignores_component_index(self):
        model = self.root / "mixed"
        make_directory(model)
        reference = self.convert(model)
        self.assert_components(reference, COMPONENTS)
        canonical = weight(model, "unet")
        canonical.rename(weight(model, "unet", True))
        canonical.with_suffix(".safetensors.index.json").write_text("{}")
        self.assertEqual(reference, self.convert(model))

    def test_optional_fp16_components_with_canonical_unet(self):
        for component in ("vae", "text_encoder"):
            with self.subTest(component=component):
                model = self.root / component
                make_directory(model)
                reference = self.convert(model)
                self.assert_components(reference, COMPONENTS)
                weight(model, component).rename(weight(model, component, True))
                self.assertEqual(reference, self.convert(model))

    def root_index(self, model):
        write_model(model / "shard.safetensors", {"shard.weight": ("F16", [1], (30,))})
        (model / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"shard.weight": "shard.safetensors"}})
        )

    def test_fp16_unet_takes_precedence_over_root_index(self):
        model = self.root / "indexed"
        make_directory(model)
        reference = self.convert(model)
        self.assert_components(reference, COMPONENTS)
        weight(model, "unet").rename(weight(model, "unet", True))
        self.root_index(model)
        self.assertEqual(reference, self.convert(model))

    def test_missing_unet_still_fails(self):
        model = self.root / "missing"
        make_directory(model)
        canonical = weight(model, "unet")
        canonical.unlink()
        diagnostic = b"\n".join(self.failure_log(model))
        self.assertIn(bytes(canonical), diagnostic)
        self.assertNotIn(bytes(weight(model, "unet", True)), diagnostic)

    def make_symlink(self, path, target):
        try:
            path.symlink_to(target)
        except OSError:
            if sys.platform != "win32":
                raise
            self.skipTest("symlink creation is unavailable")

    def test_dangling_unet_preserves_failure_and_root_index_routing(self):
        model = self.root / "dangling-unet"
        make_directory(model)
        canonical = weight(model, "unet")
        parked = self.root / "parked.safetensors"
        canonical.rename(parked)
        self.make_symlink(canonical, "absent.safetensors")
        expected = self.failure_log(model)
        parked.rename(weight(model, "unet", True))
        self.assertEqual(expected, self.failure_log(model))
        self.root_index(model)
        self.assertEqual({"shard.weight": ("F16", [1], struct.pack("<e", 30))}, self.convert(model))

    def test_dangling_optional_canonical_remains_skipped(self):
        model = self.root / "dangling-vae"
        make_directory(model)
        canonical = weight(model, "vae")
        variant = weight(model, "vae", True)
        parked = self.root / "parked.safetensors"
        canonical.rename(parked)
        self.make_symlink(canonical, "absent.safetensors")
        expected = self.convert(model)
        self.assert_components(expected, ("unet", "text_encoder", "text_encoder_2"))
        self.assertFalse(any(name.startswith("vae.") for name in expected))
        parked.rename(variant)
        self.assertEqual(expected, self.convert(model))

    def test_resolving_symlink_still_uses_canonical(self):
        model = self.root / "symlink"
        make_directory(model)
        reference = self.convert(model)
        self.assert_components(reference, COMPONENTS)
        canonical = weight(model, "unet")
        target = canonical.with_name("target.safetensors")
        canonical.rename(target)
        self.make_symlink(canonical, target.name)
        write_model(weight(model, "unet", True), {"conv_in.weight": ("F16", [1], (30,))})
        self.assertEqual(reference, self.convert(model))

    def test_broken_canonical_fails_even_with_valid_fp16(self):
        for component in ("unet", "vae"):
            for kind in ("directory", "truncated", "unreadable"):
                with self.subTest(component=component, kind=kind):
                    model = self.root / component / kind
                    make_directory(model)
                    canonical = weight(model, component)
                    variant = weight(model, component, True)
                    parked = self.root / "parked.safetensors"
                    canonical.rename(parked)
                    if kind == "directory":
                        canonical.mkdir()
                    elif kind == "truncated":
                        canonical.write_bytes(parked.read_bytes()[:-1])
                    else:
                        canonical.write_bytes(parked.read_bytes())
                        canonical.chmod(0)
                        if os.access(canonical, os.R_OK):
                            self.skipTest("cannot make fixture unreadable for this user")
                    expected = self.failure_log(model)
                    parked.rename(variant)
                    self.assertEqual(expected, self.failure_log(model))

    def native_probe(self):
        if not (self.build_dir / "CMakeCache.txt").is_file():
            reason = "no CMake build tree for the native dependency probe"
            if os.environ.get("SD_REQUIRE_RUNTIME"):
                self.fail(reason)
            self.skipTest(reason)
        result = subprocess.run(
            ["cmake", "--build", str(self.build_dir), "--config", "Release", "--target",
             "sd_diffusers_fp16_variant_test", "-j", "2"],
            text=True, capture_output=True, timeout=300,
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        return self.build_dir / "bin" / "sd_diffusers_fp16_variant_test"

    def run_probe(self, probe, *args):
        result = subprocess.run([probe, *args], text=True, capture_output=True, timeout=30)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_compiled_loader_family_and_dependency_stamps(self):
        probe = self.native_probe()
        for family in ("sd1", "sd2", "sdxl"):
            with self.subTest(family=family):
                model = self.root / family
                make_directory(model, family=family, variants=COMPONENTS)
                self.run_probe(probe, model, family)
        for component in ("unet", "vae", "text_encoder"):
            with self.subTest(component=component):
                model = self.root / component
                make_directory(model, variants=COMPONENTS)
                self.run_probe(probe, model, "sdxl", weight(model, component, True), weight(model, component))

    def test_missing_fp16_probe_records_dependency_and_checks_access(self):
        probe = self.native_probe()
        model = self.root / "missing-fp16"
        make_directory(model)
        source = weight(model, "vae")
        parked = self.root / "parked.safetensors"
        source.rename(parked)
        variant = weight(model, "vae", True)
        with self.subTest(check="access"):
            # With no variant to parse, only the initial optional-file probe can enforce the policy.
            self.run_probe(probe, model, "deny", variant)
        with self.subTest(check="dependency"):
            self.run_probe(probe, model, "sdxl", parked, variant)


if __name__ == "__main__":
    unittest.main()
