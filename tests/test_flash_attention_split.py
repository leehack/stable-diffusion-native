"""Flash attention is bounded per node and per submission (llamadart#3457).

The probe links the runtime's objects. On every device it compares attention
split into query pieces with the whole node, counts the cuts, and checks that a
graph under the bound keeps its nodes, no callback and its fusion.

    SD_GRAPH_SPLIT_TARGET=<target>   a built target; macOS defaults to the host's
    SD_REQUIRE_RUNTIME=1             fail instead of skipping
"""

from __future__ import annotations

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

    def test_attention_is_split_and_cut_at_the_bound(self) -> None:
        for device in self.devices:
            if device == "BLAS":
                continue
            with self.subTest(device=device):
                result = subprocess.run([str(self.probe), device], capture_output=True,
                                        text=True, timeout=600)
                report = f"exit {result.returncode}\n{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
                self.assertEqual(0, result.returncode, report)
                # GitHub's virtual Mac GPU has no flash attention.
                if device != "CPU" and result.stdout.split()[-1:] == ["UNSUPPORTED"]:
                    self.skipTest(f"{device} has no flash attention")
                outcome = result.stdout.split()[-2:]
                self.assertEqual("OK", outcome[0], report)
                # The CPU kernels always fuse the probe's group.
                if device == "CPU":
                    self.assertEqual("fused", outcome[1], report)


if __name__ == "__main__":
    unittest.main()
