"""A graph evaluation callback must not crash a graph ggml would fuse.

The probe links the runtime's objects and runs RMS norm, multiply and RoPE,
which the CPU and Vulkan extension kernels fuse, with and without a callback.

    SD_GRAPH_SPLIT_TARGET=<target>   a built target; macOS defaults to the host's
    SD_REQUIRE_RUNTIME=1             fail instead of skipping
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import build  # noqa: E402


def build_probe(test: type[unittest.TestCase], name: str) -> Path:
    """Builds a CMake probe target in the built runtime's tree, or skips."""
    target = os.environ.get("SD_GRAPH_SPLIT_TARGET", "")
    if not target and sys.platform == "darwin":
        target = "macos-arm64" if platform.machine() == "arm64" else "macos-x64"
    build_dir = build.BUILD_ROOT / target
    if not target or not (build_dir / "CMakeCache.txt").is_file():
        reason = f"no CMake build tree for {target or 'this host'}"
        if os.environ.get("SD_REQUIRE_RUNTIME"):
            raise AssertionError(reason)
        raise unittest.SkipTest(reason)
    result = subprocess.run(
        ["cmake", "--build", str(build_dir), "--config", "Release", "--target", name, "-j", "2"],
        text=True, capture_output=True, timeout=1800)
    if result.returncode != 0:
        raise AssertionError(result.stdout[-8000:] + result.stderr[-8000:])
    return build_dir / "bin" / (name + (".exe" if sys.platform == "win32" else ""))


class GraphEvalCallbackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.probe = build_probe(cls, "sd_graph_eval_callback_test")
        listing = subprocess.run([str(cls.probe), "devices"], check=True, capture_output=True,
                                 text=True, timeout=120).stdout
        cls.devices = listing.split()

    def check(self, mode: str) -> None:
        for device in self.devices:
            if device == "BLAS":
                continue
            with self.subTest(device=device):
                result = subprocess.run([str(self.probe), mode, device], capture_output=True,
                                        text=True, timeout=600)
                report = f"exit {result.returncode}\n{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
                self.assertEqual(0, result.returncode, report)
                outcome = result.stdout.split()[-1]
                # Only a GPU without the needed features may run unfused.
                if outcome != "NOT_FUSED" or device == "CPU":
                    self.assertEqual("FUSED", outcome, report)

    def test_callback_runs_a_fused_graph_node_by_node(self) -> None:
        self.check("run")

    def test_memory_estimate_uses_the_callback(self) -> None:
        self.check("estimate")


if __name__ == "__main__":
    unittest.main()
