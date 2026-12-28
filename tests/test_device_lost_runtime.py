"""Loses the Vulkan device under a built Linux runtime.

`tests/native/device_lost_layer.cpp` returns VK_ERROR_DEVICE_LOST from queue
submits or fence calls. Each scenario has to fail its call, refuse the GPU
afterwards, still run on the CPU, free everything and exit.

    SD_DEVICE_LOST_TARGET=<target>  a built Linux Vulkan target
    GGML_VK_VISIBLE_DEVICES=0       for lavapipe, which ggml skips otherwise
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_exit_teardown_runtime import COMPILER, REPO_ROOT, build, build_test
from test_upscaler_wrapper import esrgan_shapes, write_safetensors

NATIVE = REPO_ROOT / "tests" / "native"
TARGET = os.environ.get("SD_DEVICE_LOST_TARGET", "")
LAYER = "VK_LAYER_SD_TEST_device_lost"


@unittest.skipUnless(sys.platform == "linux" and TARGET.endswith("-vulkan"),
                     "set SD_DEVICE_LOST_TARGET to a built Linux Vulkan target")
class DeviceLostRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        library = build.BIN_ROOT / TARGET / "lib" / build.TARGETS[TARGET].library
        if not library.is_file():
            raise AssertionError(f"no runtime at {library}")
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name)
        layer = root / "libdevice_lost_layer.so"
        subprocess.run([COMPILER, "-std=c++17", "-O1", "-shared", "-fPIC",
                        str(NATIVE / "device_lost_layer.cpp"), "-o", str(layer)], check=True)
        (root / "device_lost_layer.json").write_text(json.dumps({
            "file_format_version": "1.0.0",
            "layer": {"name": LAYER, "type": "GLOBAL", "library_path": str(layer),
                      "api_version": "1.3.0", "implementation_version": "1",
                      "description": "loses the device"},
        }))
        cls.probe = root / "device_lost_runtime_test"
        build_test(library, cls.probe, source=NATIVE / "device_lost_runtime_test.cpp")
        model_writer = root / "model_writer"
        build_test(library, model_writer, source=NATIVE / "exit_teardown_runtime_test.cpp")
        cls.model = root / "model.safetensors"
        subprocess.run([str(model_writer), "make-model", str(cls.model)], check=True, timeout=600,
                       capture_output=True)
        cls.upscaler = root / "esrgan.safetensors"
        write_safetensors(cls.upscaler, esrgan_shapes())
        cls.environment = {**os.environ, "VK_ADD_LAYER_PATH": str(root), "VK_INSTANCE_LAYERS": LAYER}

    def run_scenario(self, scenario: str, model: Path) -> None:
        for mode in ("submit", "fence"):
            with self.subTest(mode=mode):
                result = subprocess.run([str(self.probe), scenario, str(model), mode],
                                        capture_output=True, text=True, timeout=300,
                                        env=self.environment)
                self.assertEqual(0, result.returncode, result.stdout + result.stderr[-4000:])
                self.assertIn("survived", result.stdout)

    def test_loss_in_a_load(self) -> None:
        self.run_scenario("load", self.model)

    def test_loss_in_a_generation(self) -> None:
        self.run_scenario("generate", self.model)

    def test_loss_in_an_upscale(self) -> None:
        self.run_scenario("upscale", self.upscaler)


if __name__ == "__main__":
    unittest.main()
