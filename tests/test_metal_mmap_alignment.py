"""Regression for direct Metal mapping of misaligned Safetensors weights."""

import json
import os
import platform
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_upscaler_wrapper import build

TARGET = "sd_metal_mmap_alignment_test"


@unittest.skipUnless(sys.platform == "darwin", "requires Metal device mapping")
class MetalMmapAlignmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        arch = "arm64" if platform.machine() == "arm64" else "x64"
        work = build.BUILD_ROOT / os.environ.get("SD_RUNTIME_API_TARGET", f"macos-{arch}")
        if not (work / "CMakeCache.txt").is_file():
            message = f"no native build tree at {work}"
            if os.environ.get("SD_REQUIRE_RUNTIME"):
                raise AssertionError(message)
            raise unittest.SkipTest(message)
        result = subprocess.run(["cmake", "--build", str(work), "--config", "Release", "--target", TARGET, "-j", "2"],
                                capture_output=True, text=True, timeout=900)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)
        cls.probe = work / "bin" / TARGET

        f16 = struct.pack("<4e", 1, 2, 3, 4)
        f32 = struct.pack("<4f", 5, 6, 7, 8)
        tensors = [
            ("aligned_f16", "F16", 4, f16), ("pad_1", "F16", 1, bytes(2)),
            ("split_f16", "F16", 4, f16), ("pad_2", "F16", 7, bytes(14)),
            ("aligned_f32", "F32", 4, f32), ("pad_3", "F32", 1, bytes(4)),
            ("split_f32", "F32", 4, f32),
            ("pad_4", "U8", 1, bytes(1)), ("unaligned", "F16", 4, f16),
        ]
        header, data = {}, bytearray()
        for name, dtype, size, payload in tensors:
            header[name] = {"dtype": dtype, "shape": [size], "data_offsets": [len(data), len(data) + len(payload)]}
            data.extend(payload)
        header = json.dumps(header).encode()
        header += b" " * (-(8 + len(header)) % 16)

        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.path = Path(directory.name) / "mixed-alignment.safetensors"
        cls.path.write_bytes(struct.pack("<Q", len(header)) + header + data)

    def run_probe(self, backend):
        result = subprocess.run([str(self.probe), str(self.path), backend],
                                capture_output=True, text=True, timeout=60)
        if result.returncode == 77 and not os.environ.get("SD_REQUIRE_METAL_GENERATION"):
            self.skipTest("the Metal device cannot map a host buffer")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_cpu_maps_scalar_aligned_weights(self):
        self.run_probe("cpu")

    def test_metal_only_maps_vector_aligned_weights(self):
        self.run_probe("metal")


if __name__ == "__main__":
    unittest.main()
