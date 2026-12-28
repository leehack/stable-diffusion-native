"""An upload that throws on a model loader thread fails the load.

ggml-vulkan's set_tensor throws on a lost device, and upstream's loader calls
it on its own threads, where nothing caught it: the process ended.
`patches/loader_worker_catch.patch` catches it. The probe also checks which
options the wrapper takes for CPU-only.

    SD_RUNTIME_API_TARGET=<target>  a built target; macOS defaults to the host's
    SD_REQUIRE_RUNTIME=1            fail instead of skipping
"""

import os
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_fp8_runtime import write_safetensors
from test_upscaler_wrapper import build

TARGET = "sd_loader_worker_test"


class LoaderWorkerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        target = os.environ.get("SD_RUNTIME_API_TARGET")
        if not target and sys.platform == "darwin":
            target = "macos-arm64" if platform.machine() == "arm64" else "macos-x64"
        work = build.BUILD_ROOT / target if target else None
        if sys.platform == "win32" or work is None or not (work / "CMakeCache.txt").is_file():
            reason = f"no macOS or Linux build tree for {target}"
            if os.environ.get("SD_REQUIRE_RUNTIME"):
                raise AssertionError(reason)
            raise unittest.SkipTest(reason)
        subprocess.run(["cmake", "--build", str(work), "--config", "Release", "--target", TARGET,
                        "-j", "2"], check=True, capture_output=True, timeout=900)
        cls.probe = work / "bin" / TARGET
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.model = Path(directory.name) / "model.safetensors"
        names = [f"weight.{index}" for index in range(16)]
        header = {name: {"dtype": "F32", "shape": [64]} for name in names}
        write_safetensors(cls.model, header, {name: bytes(256) for name in names})

    def run_probe(self, *arguments: str) -> None:
        result = subprocess.run([str(self.probe), *arguments], capture_output=True, text=True,
                                timeout=60)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_a_working_upload_loads(self) -> None:
        self.run_probe(str(self.model), "ok")

    def test_a_throwing_upload_fails_the_load(self) -> None:
        for mode in ("throw", "throw-unknown"):
            with self.subTest(mode=mode):
                self.run_probe(str(self.model), mode)

    def test_which_options_are_cpu_only(self) -> None:
        self.run_probe("options")


if __name__ == "__main__":
    unittest.main()
