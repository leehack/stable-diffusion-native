"""LoRA and ControlNet weights ggml cannot compute with are refused (#106).

    SD_GRAPH_SPLIT_TARGET=<target>   a built target; macOS defaults to the host's
    SD_REQUIRE_RUNTIME=1             fail instead of skipping
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_graph_eval_callback import build_probe  # noqa: E402


class AdapterWeightTypesTest(unittest.TestCase):
    def test_only_uncomputable_adapter_weights_are_refused(self) -> None:
        probe = build_probe(type(self), "sd_adapter_weight_types_test")
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([str(probe), directory], capture_output=True, text=True, timeout=120)
        self.assertEqual((0, "OK"), (result.returncode, result.stdout.strip()[-2:]),
                         result.stdout[-4000:] + result.stderr[-4000:])


if __name__ == "__main__":
    unittest.main()
