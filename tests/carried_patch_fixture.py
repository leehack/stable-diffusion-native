"""Compile focused regressions against build-tree copies of upstream files."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "third_party" / "stable-diffusion.cpp"
NATIVE = ROOT / "tests" / "native"
INCLUDES = [f"-I{UPSTREAM / path}" for path in ("src", "include", "ggml/include", "thirdparty")]
CXX = os.environ.get("CXX") or shutil.which("c++")
GIT = shutil.which("git")
DEAD_STRIP = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"


def require_toolchain(test: unittest.TestCase) -> None:
    if CXX and GIT and (UPSTREAM / "ggml/include/ggml.h").is_file():
        return
    message = "requires a C++ compiler, git and initialized upstream submodules"
    if os.environ.get("CI"):
        test.fail(message)
    test.skipTest(message)


def compile_util(output: Path) -> None:
    subprocess.run(
        [CXX, "-std=c++17", "-O1", "-ffunction-sections", "-fdata-sections",
         "-Wno-deprecated-declarations", *INCLUDES, "-c",
         str(UPSTREAM / "src/core/util.cpp"), "-o", str(output)],
        check=True,
    )


def apply_patch(directory: Path, source: Path, patch: str) -> Path:
    patch_file = ROOT / "patches" / patch
    for line in patch_file.read_text().splitlines():
        if line.startswith("--- a/"):
            path = line.removeprefix("--- a/")
            copy = directory / path
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes((UPSTREAM / path).read_bytes().replace(b"\r\n", b"\n"))
    subprocess.run(
        [GIT, "apply", str(patch_file)],
        cwd=directory,
        env={**os.environ, "GIT_CEILING_DIRECTORIES": str(directory.parent.resolve())},
        check=True,
    )
    return directory / source.relative_to(UPSTREAM)
