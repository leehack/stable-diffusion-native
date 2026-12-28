"""Runs the owner image programs against the built runtime and a synthetic model."""

import os
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_exit_teardown_runtime import COMPILER, REPO_ROOT, build, build_test
from test_upscaler_wrapper import write_safetensors

SOURCE = REPO_ROOT / "tests/native/program_runtime_test.cpp"
# Optional real weights: sd15.safetensors, clip-vit-h.safetensors and
# ip-adapter_sd15.safetensors.
MODEL_DIR = os.environ.get("SD_IP_ADAPTER_MODEL_DIR", "")


def bad_adapters(directory):
    """Adapter files a load or a run must refuse without aborting."""
    attention = {"ip_adapter.1.to_k_ip.weight": (8, 3), "ip_adapter.1.to_v_ip.weight": (8, 3)}
    projection = {"image_proj.proj.weight": (9, 4), "image_proj.proj.bias": (9,),
                  "image_proj.norm.weight": (3,), "image_proj.norm.bias": (3,)}
    layouts = {
        "indivisible": {**projection, "image_proj.proj.weight": (10, 4), "image_proj.proj.bias": (10,)},
        "zero-width": {**projection, "image_proj.norm.weight": (0,), "image_proj.norm.bias": (0,)},
        "faceid": {"image_proj.proj.0.weight": (9, 4), "image_proj.proj.0.bias": (9,),
                   "image_proj.norm.weight": (3,), "image_proj.norm.bias": (3,)},
        "wrong-embedding": projection,
        "plus-zero-latents": {"image_proj.latents": (1, 16, 0), "image_proj.proj_in.weight": (8, 4),
                              "image_proj.proj_in.bias": (8,), "image_proj.proj_out.weight": (3, 8),
                              "image_proj.proj_out.bias": (3,), "image_proj.norm_out.weight": (3,),
                              "image_proj.norm_out.bias": (3,)},
        "flat-projection": {**projection, "image_proj.proj.weight": (9,)},
    }
    files = []
    for name, shapes in [*((n, {**s, **attention}) for n, s in layouts.items()),
                         ("no-attention", projection)]:
        files.append(directory / f"{name}.safetensors")
        write_safetensors(files[-1], shapes)
    return files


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

    def run_binary(self, *args, timeout=600):
        result = subprocess.run([str(self.binary), *args], capture_output=True, text=True,
                                timeout=timeout, errors="replace")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    @unittest.skipUnless(MODEL_DIR, "set SD_IP_ADAPTER_MODEL_DIR to the pinned weights")
    def test_ip_adapter_on_real_weights(self):
        models = Path(MODEL_DIR)
        output = os.environ.get("SD_IP_ADAPTER_OUTPUT_DIR") or str(self.binary.parent)
        print(self.run_binary(
            "ip-adapter", str(models / "sd15.safetensors"), str(models / "clip-vit-h.safetensors"),
            str(models / "ip-adapter_sd15.safetensors"), os.environ.get("SD_IP_ADAPTER_BACKEND", "cpu"),
            os.environ.get("SD_IP_ADAPTER_SIZE", "256"), os.environ.get("SD_IP_ADAPTER_STEPS", "4"), output,
            *map(str, bad_adapters(self.binary.parent)), timeout=3600), flush=True)

    def test_every_program_compiles(self):
        self.run_binary("status")

    def test_programs_keep_the_guarantees_of_a_generation(self):
        self.run_binary("run", str(self.model), "cpu")


if __name__ == "__main__":
    unittest.main()
