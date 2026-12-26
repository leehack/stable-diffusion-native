"""Check one-step schedules and compare multi-step float bytes with the pin."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from carried_patch_fixture import (
    CXX, DEAD_STRIP, INCLUDES, NATIVE, UPSTREAM, apply_patch, compile_util, require_toolchain,
)

SOURCE = UPSTREAM / "src/runtime/denoiser.hpp"
PATCH = "one_step_schedulers.patch"


def compile_probe(source: Path, util: Path, binary: Path) -> None:
    subprocess.run(
        [CXX, "-std=c++17", "-O1", "-g", "-pthread", "-fsanitize=address,undefined",
         "-fno-sanitize-recover=all", DEAD_STRIP, f"-I{source.parents[1]}", *INCLUDES,
         str(NATIVE / "one_step_schedulers_test.cpp"), str(util),
         str(UPSTREAM / "src/core/parallel.cpp"), "-o", str(binary)],
        check=True,
    )


@unittest.skipIf(sys.platform == "win32", "uses a GCC or Clang sanitizer build")
class OneStepSchedulersTest(unittest.TestCase):
    def test_one_step_and_multistep_parity(self) -> None:
        require_toolchain(self)
        with tempfile.TemporaryDirectory(prefix="one-step-schedulers-") as tmp:
            directory = Path(tmp)
            util = directory / "util.o"
            compile_util(util)
            baseline = directory / "baseline"
            patched = directory / "patched"
            compile_probe(SOURCE, util, baseline)
            compile_probe(apply_patch(directory / "carry", SOURCE, PATCH), util, patched)

            for scheduler in ("karras", "exponential", "gits"):
                with self.subTest(scheduler=scheduler, steps=1):
                    one = subprocess.run(
                        [str(patched), scheduler, "one"], capture_output=True, text=True, timeout=10,
                    )
                    self.assertEqual(one.returncode, 0, one.stdout + one.stderr)
                with self.subTest(scheduler=scheduler, steps="2–1000"):
                    before = subprocess.check_output([str(baseline), scheduler, "multi"], timeout=10)
                    after = subprocess.check_output([str(patched), scheduler, "multi"], timeout=10)
                    self.assertTrue(after == before, "multi-step float bytes differ")
