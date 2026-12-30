"""Attention is bounded per node and per submission (stable-diffusion-native#112).

The probe links the runtime's objects. On every device it compares attention
split into query pieces with the whole node, counts the cuts, and checks that a
graph under the bound keeps its nodes, no callback and its fusion.

    SD_GRAPH_SPLIT_TARGET=<target>   a built target; macOS defaults to the host's
    SD_REQUIRE_RUNTIME=1             require a built runtime
    SD_GRAPH_SPLIT_EXPECT_VULKAN=1   require an available Vulkan device
    SD_REQUIRE_METAL_GENERATION=1    require the Metal attention probes
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_graph_eval_callback import build_probe  # noqa: E402


class FlashAttentionSplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.probe = build_probe(cls, "sd_flash_attention_split_test")
        listing = subprocess.run([str(cls.probe), "devices"], check=True, capture_output=True,
                                 text=True, timeout=120).stdout
        cls.devices = listing.split()
        if os.environ.get("SD_GRAPH_SPLIT_EXPECT_VULKAN") == "1" and not any(
            device.startswith("Vulkan") for device in cls.devices
        ):
            raise AssertionError("Expected a Vulkan device in the attention probes")

    def check_attention(self, mode: str) -> None:
        for device in self.devices:
            if device == "BLAS":
                continue
            with self.subTest(device=device):
                result = subprocess.run([str(self.probe), device, mode], capture_output=True,
                                        text=True, timeout=600)
                report = f"exit {result.returncode}\n{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
                self.assertEqual(0, result.returncode, report)
                if result.stdout.split()[-1:] == ["UNSUPPORTED"]:
                    if device.startswith("MTL") and not os.environ.get("SD_REQUIRE_METAL_GENERATION"):
                        self.skipTest(f"{device} does not support the {mode} attention probe's operations")
                    self.fail(f"{device} must support the {mode} attention probe\n{report}")
                outcome = result.stdout.split()[-2:]
                self.assertEqual("OK", outcome[0], report)
                # The CPU kernels always fuse the probe's group.
                if device == "CPU":
                    self.assertEqual("fused", outcome[1], report)

    def test_regular_attention(self) -> None:
        self.check_attention("regular")

    def run_planning_probe(self, device: str, mode: str, **env: str) -> str:
        result = subprocess.run([str(self.probe), device, mode], capture_output=True,
                                text=True, timeout=120, env={**os.environ, **env})
        self.assertEqual(0, result.returncode, f"{result.stdout}\n{result.stderr}")
        return result.stdout

    def test_production_bounds(self) -> None:
        self.run_planning_probe("CPU", "defaults")

    def test_real_graph_compute_plans_do_not_grow(self) -> None:
        self.run_planning_probe("CPU", "plan")
        for device in self.devices:
            if device.startswith("Vulkan"):
                for mib in (1024, 4096):
                    with self.subTest(device=device, allocation_block_mib=mib):
                        output = self.run_planning_probe(
                            device, "plan", GGML_VK_SUBALLOCATION_BLOCK_SIZE=str(mib << 20),
                            GGML_VK_FORCE_MAX_ALLOCATION_SIZE=str(4096 << 20),
                            GGML_VK_FORCE_MAX_BUFFER_SIZE=str(4096 << 20))
                        self.assertIn(f"allocator block bytes: {mib << 20}", output)

    def test_unmasked_flash_attention(self) -> None:
        self.check_attention("flash")

    def test_broadcast_mask_flash_attention(self) -> None:
        self.check_attention("broadcast")

    def test_per_query_mask_flash_attention(self) -> None:
        self.check_attention("per-query")


if __name__ == "__main__":
    unittest.main()
