"""Opt-in CPU validation with local SDXS 512-DS and SD-Turbo GGUFs."""

import os
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests import test_fp8_runtime as fixtures


class AysSchedulerRuntimeTest(unittest.TestCase):
    def test_ays_uses_the_family_refreshed_during_generation(self):
        sd1 = Path(os.environ.get("SD_INTRINSIC_TINY_MODEL", ""))
        sd2 = Path(os.environ.get("SD_FULL_VAE_MODEL", ""))
        if not sd1.is_file() or not sd2.is_file():
            self.skipTest("set SD_INTRINSIC_TINY_MODEL and SD_FULL_VAE_MODEL to SDXS and SD-Turbo GGUFs")
        target = os.environ.get("SD_RUNTIME_API_TARGET")
        if not target and sys.platform == "darwin":
            target = "macos-arm64" if platform.machine() == "arm64" else "macos-x64"
        if not target:
            self.fail("set SD_RUNTIME_API_TARGET to a built target")
        runtime = fixtures.build.TARGETS[target]
        library = fixtures.build.BIN_ROOT / target / "lib" / runtime.library
        self.assertTrue(library.is_file(), f"no built library at {library}")

        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            probe = work / "ays_scheduler"
            source = Path(__file__).parent / "native" / "ays_scheduler_runtime_test.cpp"
            subprocess.run([
                fixtures.COMPILER, "-std=c++17", "-O1", f"-I{fixtures.REPO_ROOT / 'src'}",
                f"-I{fixtures.build.HEADER.parent}", str(source), f"-L{library.parent}",
                "-lstable-diffusion", f"-Wl,-rpath,{library.parent}", "-o", str(probe),
            ], check=True, timeout=120)

            for scheduler, refresh, custom in (
                ("ays", False, False), ("discrete", True, False),
                ("ays", True, True), ("ays", True, False),
            ):
                with self.subTest(scheduler=scheduler, refresh=refresh, custom=custom):
                    live = work / "live.gguf"
                    replacement = work / "replacement.gguf"
                    for dest in (live, replacement):
                        dest.unlink(missing_ok=True)
                    copies = ((sd1, live), (sd2, replacement)) if refresh else ((sd1, live),)
                    for source, dest in copies:
                        if sys.platform == "darwin":
                            subprocess.run(["cp", "-c", str(source), str(dest)], check=True)
                        else:
                            shutil.copyfile(source, dest)
                    args = [str(probe), str(live), str(replacement) if refresh else "-", scheduler]
                    if custom:
                        args.append("custom")
                    result = subprocess.run(args, capture_output=True, text=True, timeout=180)
                    self.assertEqual(0, result.returncode, result.stdout + result.stderr)
