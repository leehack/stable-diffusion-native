"""Runs the program runner's input handling without a runtime or a model."""

import subprocess
import tempfile
import unittest
from pathlib import Path

from test_exit_teardown_runtime import COMPILER, REPO_ROOT, build


class ProgramInputsTest(unittest.TestCase):
    @unittest.skipUnless(COMPILER and not COMPILER.lower().endswith(("cl", "cl.exe")), "needs a C++ compiler")
    def test_references_are_bounded_before_the_resize(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "program_inputs_test"
            subprocess.run(
                [COMPILER, "-std=c++17", "-O1", f"-I{REPO_ROOT / 'src'}", f"-I{build.HEADER.parent}",
                 str(REPO_ROOT / "tests/native/program_inputs_test.cpp"),
                 str(REPO_ROOT / "src/sd_dart_program.cpp"), "-o", str(binary)],
                check=True)
            subprocess.run([str(binary)], check=True, timeout=60)


if __name__ == "__main__":
    unittest.main()
