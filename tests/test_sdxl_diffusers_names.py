"""Exercise the pinned and carried versions of the real name converter."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from carried_patch_fixture import (
    CXX, DEAD_STRIP, INCLUDES, NATIVE, UPSTREAM, apply_patch, compile_util, require_toolchain,
)

SOURCE = UPSTREAM / "src/name_conversion.cpp"
PATCH = "sdxl_diffusers_text_encoder_names.patch"
PREFIXES = ("te.1.", "te.2.", "text_encoder.2.")
SDXL_FAMILIES = ("SDXL", "SDXL inpaint", "SDXL pix2pix", "SDXL SSD1B", "SDXL Vega")
SUFFIX = "text_model.encoder.layers.0.weight"


def conversions(source: Path, util: Path, binary: Path) -> dict:
    subprocess.run(
        [CXX, "-std=c++17", "-O1", DEAD_STRIP, *INCLUDES, str(source), str(util),
         str(NATIVE / "sdxl_diffusers_names_test.cpp"), "-o", str(binary)],
        check=True,
    )
    output = subprocess.check_output([str(binary)], text=True, timeout=10)
    return {(family, prefix): name for family, prefix, name in
            (line.split("\t") for line in output.splitlines())}


@unittest.skipIf(sys.platform == "win32", "uses a GCC or Clang command line")
class SdxlDiffusersNamesTest(unittest.TestCase):
    def test_second_encoder_names(self) -> None:
        require_toolchain(self)
        with tempfile.TemporaryDirectory(prefix="sdxl-names-") as tmp:
            directory = Path(tmp)
            util = directory / "util.o"
            compile_util(util)
            baseline = conversions(SOURCE, util, directory / "baseline")
            patched = apply_patch(directory / "patched", SOURCE, PATCH)
            current = conversions(patched, util, directory / "current")

        for family in ("SD1", "SD2"):
            for prefix in ("text_encoder.", *PREFIXES):
                with self.subTest(family=family, prefix=prefix):
                    self.assertEqual(baseline[family, prefix], current[family, prefix])

        expected = "cond_stage_model.1.transformer." + SUFFIX
        for family in SDXL_FAMILIES:
            self.assertEqual("cond_stage_model.transformer." + SUFFIX,
                             current[family, "text_encoder."])
            for prefix in PREFIXES:
                with self.subTest(family=family, prefix=prefix):
                    self.assertEqual(expected, current[family, prefix])

        # libc++ may already choose the specific text_encoder.2. fallback.
        # GCC/libstdc++ in Linux CI exercises the overlapping generic fallback.
        for prefix in ("te.1.", "te.2."):
            self.assertNotEqual(expected, baseline["SDXL", prefix],
                                f"the pinned upstream already normalizes {prefix}")
