"""Exercise both ends of the pinned CompVis sigma table under UBSan."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from carried_patch_fixture import (
    CXX, DEAD_STRIP, INCLUDES, NATIVE, UPSTREAM, apply_patch, compile_util, require_toolchain,
)

SOURCE = UPSTREAM / "src/runtime/denoiser.hpp"
PATCH = "compvis_timestep_clamp.patch"


def compile_probe(source: Path, util: Path, binary: Path) -> None:
    subprocess.run(
        [CXX, "-std=c++17", "-O1", "-g", "-pthread", "-fsanitize=bounds",
         "-fno-sanitize-recover=bounds", DEAD_STRIP, f"-I{source.parents[1]}", *INCLUDES,
         str(NATIVE / "compvis_timestep_clamp_test.cpp"), str(util),
         str(UPSTREAM / "src/core/parallel.cpp"), "-o", str(binary)],
        check=True,
    )


def probe(binary: Path, mode: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(binary), mode], capture_output=True, text=True, timeout=10)


@unittest.skipIf(sys.platform == "win32", "uses a GCC or Clang UBSan build")
class CompVisTimestepClampTest(unittest.TestCase):
    def test_sigma_table_endpoints(self) -> None:
        require_toolchain(self)
        with tempfile.TemporaryDirectory(prefix="timestep-clamp-") as tmp:
            directory = Path(tmp)
            util = directory / "util.o"
            compile_util(util)
            baseline = directory / "baseline"
            compile_probe(SOURCE, util, baseline)
            patched = apply_patch(directory / "patched", SOURCE, PATCH)
            current = directory / "current"
            compile_probe(patched, util, current)

            for mode, index in (("below", -1), ("above", 1000)):
                with self.subTest(mode=mode, upstream="pinned"):
                    result = probe(baseline, mode)
                    self.assertNotEqual(0, result.returncode)
                    self.assertIn(f"index {index} out of bounds", result.stderr)

            for mode in ("zero", "last"):
                with self.subTest(mode=mode, upstream="pinned"):
                    result = probe(baseline, mode)
                    self.assertEqual(0, result.returncode, result.stderr)

            for mode in ("below", "zero", "last", "above"):
                with self.subTest(mode=mode, upstream="patched"):
                    result = probe(current, mode)
                    self.assertEqual(0, result.returncode, result.stderr)
