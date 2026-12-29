"""Loses the Vulkan device under a built Linux runtime.

`tests/native/device_lost_layer.cpp` returns VK_ERROR_DEVICE_LOST from one
queue submit or fence wait of a scenario and from every call after it. Each
scenario runs once per such call (or every nth), until a run has fewer calls
than asked for. It has to fail or finish its call, refuse the GPU afterwards, still run on the
CPU, free everything and exit.

    SD_DEVICE_LOST_TARGET=<target>  a built Linux Vulkan target
    SD_DEVICE_LOST_STRIDE=<n>       try every nth call only; 1 by default
    SD_DEVICE_LOST_WIDE=1           also combine LoRA mode, weight placement,
                                    max_vram and the context's history
    GGML_VK_VISIBLE_DEVICES=0       for lavapipe, which ggml skips otherwise
"""

import itertools
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_exit_teardown_runtime import COMPILER, REPO_ROOT, build, build_test
from test_fp8_runtime import LINEAR_TARGET, read_safetensors, write_lora
from test_upscaler_wrapper import esrgan_shapes, write_safetensors

NATIVE = REPO_ROOT / "tests" / "native"
TARGET = os.environ.get("SD_DEVICE_LOST_TARGET", "")
STRIDE = int(os.environ.get("SD_DEVICE_LOST_STRIDE", "1"))
WIDE = bool(os.environ.get("SD_DEVICE_LOST_WIDE"))
LAYER = "VK_LAYER_SD_TEST_device_lost"
# No scenario makes this many submits or fence waits.
LIMIT = 2000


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
        header, _ = read_safetensors(cls.model)
        cls.lora = root / "lora.safetensors"
        write_lora(cls.lora, LINEAR_TARGET, header[f"{LINEAR_TARGET}.weight"]["shape"], "F16")
        cls.upscaler = root / "esrgan.safetensors"
        write_safetensors(cls.upscaler, esrgan_shapes())
        cls.environment = {**os.environ, "VK_ADD_LAYER_PATH": str(root), "VK_INSTANCE_LAYERS": LAYER}

    def sweep(self, scenario: str, *extra: str) -> None:
        model = self.upscaler if scenario.startswith("upscale") else self.model
        for kind in ("submit", "fence"):
            with self.subTest(kind=kind):
                for index in range(1, LIMIT, STRIDE):
                    command = [str(self.probe), scenario, str(model), f"{kind}:{index}", *extra]
                    result = subprocess.run(command, capture_output=True, text=True, timeout=300,
                                            env=self.environment)
                    self.assertEqual(0, result.returncode,
                                     f"{kind}:{index}\n{result.stdout}{result.stderr[-4000:]}")
                    if "survived hit=0" in result.stdout:
                        self.assertGreater(index, 1, f"{scenario} makes no {kind} call to lose")
                        break
                    self.assertIn("survived hit=1", result.stdout, f"{kind}:{index}")
                else:
                    self.fail(f"{scenario} still made a {kind} call after {LIMIT}")
                print(f"{scenario} {kind}: {index - 1} calls lost", file=sys.stderr, flush=True)

    def test_freeing_staged_uploads(self) -> None:
        work = build.BUILD_ROOT / TARGET
        subprocess.run(["cmake", "--build", str(work), "--config", "Release",
                        "--target", "sd_weight_cleanup_test", "-j", "2"],
                       check=True, capture_output=True, timeout=900)
        result = subprocess.run([str(work / "bin" / "sd_weight_cleanup_test")], capture_output=True,
                                text=True, timeout=300, env=self.environment)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr[-4000:])

    def test_load(self) -> None:
        self.sweep("load")

    def test_eager_load(self) -> None:
        self.sweep("load-eager")

    def test_first_generation(self) -> None:
        self.sweep("cold")

    def test_first_generation_after_an_eager_load(self) -> None:
        self.sweep("eager")

    def test_later_generation(self) -> None:
        self.sweep("generate")

    def test_streaming_generation(self) -> None:
        self.sweep("streaming")

    def test_streaming_generation_from_ram(self) -> None:
        self.sweep("streaming-ram")

    def test_generation_with_graph_cuts(self) -> None:
        self.sweep("cuts")

    def test_generation_with_lora_and_vae_tiling(self) -> None:
        self.sweep("features", str(self.lora))

    def test_first_generation_merging_a_lora_into_weights_in_ram(self) -> None:
        self.sweep("lora-ram", str(self.lora))

    @unittest.skipUnless(WIDE, "set SD_DEVICE_LOST_WIDE=1 for every combination")
    def test_combinations(self) -> None:
        # max_vram takes weights on the GPU only: the wrapper refuses it otherwise.
        placements = (("gpu", "full"), ("gpu", "streaming"), ("ram", "full"), ("disk", "full"))
        for lora, (weights, budget), state in itertools.product(
                ("merge", "runtime", "none"), placements, ("cold", "warm", "cancelled")):
            scenario = f"wide:{lora}:{weights}:{budget}:{state}"
            with self.subTest(scenario=scenario):
                self.sweep(scenario, str(self.lora))

    def test_image_program(self) -> None:
        self.sweep("program")

    def test_first_image_program(self) -> None:
        self.sweep("program-cold")

    def test_cancelled_generation(self) -> None:
        self.sweep("cancel")

    def test_exit_teardown(self) -> None:
        self.sweep("teardown")

    def test_later_upscale(self) -> None:
        self.sweep("upscale")

    def test_first_upscale(self) -> None:
        self.sweep("upscale-cold")


if __name__ == "__main__":
    unittest.main()
