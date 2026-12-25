"""A GGUF tensor's name length and dimension count are bounded before allocation.

The probe refuses any allocation above 1 MiB, so a count that upstream trusts
shows as a refused allocation instead of using gigabytes of memory.
"""

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from carried_patch_fixture import (
    CXX, INCLUDES, NATIVE, UPSTREAM, apply_patch, require_toolchain,
)

SOURCE = UPSTREAM / "src/model_io/gguf_reader_ext.h"
PATCH = "gguf_tensor_info_bounds.patch"
NAME_FAILED = "read tensor name failed\n"
SHAPE_FAILED = "read tensor shape failed\n"


def gguf(*tensors: bytes) -> bytes:
    return b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 0) + b"".join(tensors)


def tensor(name: bytes, shape: tuple, name_len=None, n_dims=None, tail=True) -> bytes:
    return b"".join((
        struct.pack("<Q", len(name) if name_len is None else name_len), name,
        struct.pack("<I", len(shape) if n_dims is None else n_dims),
        struct.pack(f"<{len(shape)}q", *shape),
        struct.pack("<IQ", 0, 64) if tail else b"",
    ))


OVERSIZED = {
    "name 2 GiB": (gguf(tensor(b"", (), name_len=2 << 30)), NAME_FAILED),
    "name wraps": (gguf(tensor(b"", (), name_len=2**64 - 1)), NAME_FAILED),
    "dims at limit": (gguf(tensor(b"w", (), n_dims=2**32 - 1)), SHAPE_FAILED),
    "dims 256 Ki": (gguf(tensor(b"w", (), n_dims=256 * 1024)), SHAPE_FAILED),
    # Eight times this count wraps to zero in 32 bits.
    "dims wrap": (gguf(tensor(b"w", (), n_dims=2**29)), SHAPE_FAILED),
    # Fewer dimensions than bytes left, but more than those bytes can hold.
    "dims over padding": (gguf(tensor(b"w", (), n_dims=150 * 1024)) + bytes(200 * 1024),
                          SHAPE_FAILED),
    "second tensor": (gguf(tensor(b"w", (4,)), tensor(b"", (), name_len=2 << 30)), NAME_FAILED),
}
# One more than the file holds, and exactly what it holds.
BOUNDARY = {
    "name one over": (gguf(struct.pack("<Q", 5) + b"four"), NAME_FAILED),
    "name to the end": (gguf(struct.pack("<Q", 4) + b"four"), "read tensor dims failed\n"),
    "dims one over": (gguf(tensor(b"w", (2, 3), n_dims=3, tail=False)), SHAPE_FAILED),
    "dims to the end": (gguf(tensor(b"w", (2, 3), tail=False)), "read tensor type failed\n"),
}
VALID = {
    "no tensors": gguf(),
    "empty name and scalar": gguf(tensor(b"", ())),
    "ordinary": gguf(tensor(b"model.weight", (4, 8)), tensor(b"b" * 300, (1, 2, 3, 4))),
    "beyond ggml dims": gguf(tensor(b"wide", (2, 3, 4, 5, 6))),
}


def compile_probe(include: Path, binary: Path) -> None:
    subprocess.run(
        [CXX, "-std=c++17", "-O1", "-Wno-deprecated-declarations", f"-I{include}", *INCLUDES,
         str(NATIVE / "gguf_tensor_info_bounds_test.cpp"), "-o", str(binary)],
        check=True,
    )


@unittest.skipIf(sys.platform == "win32", "uses a GCC or Clang command line")
class GgufTensorInfoBoundsTest(unittest.TestCase):
    def test_counts_are_bounded_before_allocation(self) -> None:
        require_toolchain(self)
        with tempfile.TemporaryDirectory(prefix="gguf-bounds-") as tmp:
            directory = Path(tmp)
            pinned, carried = directory / "pinned", directory / "carried"
            compile_probe(UPSTREAM / "src", pinned)
            patched = apply_patch(directory / "patched", SOURCE, PATCH)
            compile_probe(patched.parents[1], carried)
            model = directory / "model.gguf"

            def load(binary: Path, data: bytes) -> tuple:
                model.write_bytes(data)
                result = subprocess.run([str(binary), str(model)], capture_output=True,
                                        text=True, timeout=10)
                return result.returncode, result.stdout

            for name, (data, message) in OVERSIZED.items():
                with self.subTest(name=name):
                    self.assertEqual(3, load(pinned, data)[0], "the pinned upstream already bounds this")
                    self.assertEqual((1, message), load(carried, data))
            for name, (data, message) in BOUNDARY.items():
                with self.subTest(name=name):
                    self.assertEqual((1, message), load(carried, data))
            for name, data in VALID.items():
                with self.subTest(name=name):
                    expected = load(pinned, data)
                    self.assertEqual(0, expected[0], expected[1])
                    self.assertEqual(expected, load(carried, data))


if __name__ == "__main__":
    unittest.main()
