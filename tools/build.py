#!/usr/bin/env python3
"""Builds stable-diffusion.cpp runtime libraries per target.

Each build exports only the public `stable-diffusion.h` API and this
repository's `src/sd_dart_wrapper.h` additions, so the bundled ggml copy cannot
collide with another ggml loaded in the same process.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from sd_api import api_symbols

REPO_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_DIR = REPO_ROOT / "third_party" / "stable-diffusion.cpp"
HEADER = UPSTREAM_DIR / "include" / "stable-diffusion.h"
WRAPPER_HEADER = REPO_ROOT / "src" / "sd_dart_wrapper.h"
# Shipped with every payload; their `SD_API` declarations are the export list.
HEADERS = (HEADER, WRAPPER_HEADER)
BUILD_ROOT = REPO_ROOT / "build"
BIN_ROOT = REPO_ROOT / "bin"

APPLE_MACOS_MIN = "13.3"
APPLE_IOS_MIN = "16.4"
ANDROID_PLATFORM = "android-28"
# Armv8.2 dot-product and fp16 arithmetic: every arm64 SoC shipped with
# Cortex-A55/A75 or newer. Consumers must probe `asimddp` before loading.
ANDROID_ARM64_CPU_ARCH = "armv8.2-a+dotprod+fp16"
ANDROID_PAGE_SIZE = 16384
VULKAN_SHADER_PATCH = "ggml_vulkan_fp16_zero.patch"
METAL_LIBRARY_PATCH = "ggml_metal_embedded_metallib.patch"

COMMON_CMAKE_ARGS = [
    "-DCMAKE_BUILD_TYPE=Release",
    "-DSD_BUILD_SHARED_LIBS=ON",
    "-DSD_BUILD_EXAMPLES=OFF",
    "-DSD_OPENSSL=OFF",
    "-DSD_BUILD_BORINGSSL=OFF",
    "-DSD_WEBP=OFF",
    "-DSD_WEBM=OFF",
    "-DGGML_NATIVE=OFF",
    "-DGGML_OPENMP=OFF",
]


@dataclass(frozen=True)
class Target:
    name: str
    os: str
    library: str
    accelerators: tuple[str, ...]
    cmake_args: tuple[str, ...] = field(default_factory=tuple)
    host: str = ""
    # Native targets must build on a matching host CPU; cross targets leave it empty.
    host_arch: str = ""


def _apple(name: str, sdk: str, arch: str, min_version: str) -> Target:
    system = "Darwin" if sdk == "macosx" else "iOS"
    args = [
        f"-DCMAKE_SYSTEM_NAME={system}",
        f"-DCMAKE_OSX_SYSROOT={sdk}",
        f"-DCMAKE_OSX_ARCHITECTURES={arch}",
        f"-DCMAKE_OSX_DEPLOYMENT_TARGET={min_version}",
        "-DSD_METAL=ON",
        "-DGGML_METAL_EMBED_LIBRARY=ON",
    ]
    return Target(
        name,
        "macos" if sdk == "macosx" else "ios",
        "libstable-diffusion.dylib",
        ("metal", "cpu"),
        tuple(args),
        host="darwin",
    )


def _desktop(name: str, os_name: str, library: str, arch: str) -> list[Target]:
    # The Vulkan variant links the Vulkan loader and fails to load without it,
    # so consumers need the CPU variant as a fallback.
    return [
        Target(name, os_name, library, ("cpu",), host=os_name, host_arch=arch),
        Target(f"{name}-vulkan", os_name, library, ("vulkan", "cpu"),
               ("-DSD_VULKAN=ON",), host=os_name, host_arch=arch),
    ]


TARGETS: dict[str, Target] = {
    t.name: t
    for t in [
        _apple("macos-arm64", "macosx", "arm64", APPLE_MACOS_MIN),
        _apple("macos-x64", "macosx", "x86_64", APPLE_MACOS_MIN),
        _apple("ios-arm64", "iphoneos", "arm64", APPLE_IOS_MIN),
        _apple("ios-arm64-sim", "iphonesimulator", "arm64", APPLE_IOS_MIN),
        # Xcode builds generic and Intel-host simulator destinations for x86_64.
        _apple("ios-x64-sim", "iphonesimulator", "x86_64", APPLE_IOS_MIN),
        Target(
            "android-arm64",
            "android",
            "libstable-diffusion.so",
            ("cpu",),
            (
                "-DANDROID_ABI=arm64-v8a",
                f"-DANDROID_PLATFORM={ANDROID_PLATFORM}",
                # Google Play requires 16 KB page alignment for apps targeting
                # API 35+; NDKs before r28 default to 4 KB.
                "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON",
                f"-DGGML_CPU_ARM_ARCH={ANDROID_ARM64_CPU_ARCH}",
            ),
        ),
        *_desktop("linux-x64", "linux", "libstable-diffusion.so", "x86_64"),
        *_desktop("linux-arm64", "linux", "libstable-diffusion.so", "aarch64"),
        *_desktop("windows-x64", "windows", "stable-diffusion.dll", "amd64"),
    ]
}


def fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    sys.exit(1)


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def android_ndk() -> Path:
    for key in ("ANDROID_NDK_HOME", "ANDROID_NDK_ROOT", "ANDROID_NDK_LATEST_HOME"):
        value = os.environ.get(key)
        if value and Path(value, "build/cmake/android.toolchain.cmake").is_file():
            return Path(value)
    sdk = Path(os.environ.get("ANDROID_HOME", Path.home() / "Library/Android/sdk"))
    candidates = sorted((sdk / "ndk").glob("*/build/cmake/android.toolchain.cmake"))
    if candidates:
        return candidates[-1].parent.parent.parent
    fail("Android NDK not found; set ANDROID_NDK_HOME.")
    raise AssertionError


def llvm_tool(target: Target, name: str) -> str:
    if target.os == "android":
        prebuilt = android_ndk() / "toolchains" / "llvm" / "prebuilt"
        host_dirs = sorted(prebuilt.iterdir())
        return str(host_dirs[0] / "bin" / name)
    return shutil.which(name) or name


def export_linker_flags(target: Target, work_dir: Path) -> list[str]:
    symbols = api_symbols(*HEADERS)
    if target.os in ("macos", "ios"):
        path = work_dir / "exported_symbols.txt"
        path.write_text("".join(f"_{s}\n" for s in symbols))
        return [f"-Wl,-exported_symbols_list,{path}"]
    if target.os in ("android", "linux"):
        path = work_dir / "exports.map"
        body = "".join(f"    {s};\n" for s in symbols)
        path.write_text(f"{{\n  global:\n{body}  local:\n    *;\n}};\n")
        flags = [f"-Wl,--version-script={path}"]
        if target.os == "android":
            flags.append(f"-Wl,-z,max-page-size={ANDROID_PAGE_SIZE}")
        return flags
    # Windows exports only SD_API (dllexport) declarations already.
    return []


def configure_args(target: Target, work_dir: Path) -> list[str]:
    args = [*COMMON_CMAKE_ARGS, *target.cmake_args]
    if target.os == "android":
        toolchain = android_ndk() / "build" / "cmake" / "android.toolchain.cmake"
        args.append(f"-DCMAKE_TOOLCHAIN_FILE={toolchain}")
    # On Windows, Ninja picks up whatever compiler is on PATH (MinGW on CI
    # runners); the default Visual Studio generator guarantees MSVC.
    if shutil.which("ninja") and target.os != "windows":
        args += ["-G", "Ninja"]
    flags = " ".join(export_linker_flags(target, work_dir))
    if flags:
        args.append(f"-DCMAKE_SHARED_LINKER_FLAGS={flags}")
    return args


def wrapper_definition_problems(target: Target, definitions: set[str]) -> list[str]:
    """What the wrapper sources were configured with that this target contradicts."""
    expected = {
        f"SD_DART_METAL={1 if 'metal' in target.accelerators else 0}",
        f"SD_DART_GPU_BACKEND={1 if set(target.accelerators) - {'cpu'} else 0}",
    }
    if "metal" in target.accelerators:
        expected.add("SD_DART_METAL_PRECOMPILED=1")
    return [f"{target.name} configured stable-diffusion without {definition}"
            for definition in sorted(expected - definitions)]


def check_wrapper_definitions(target: Target, work_dir: Path) -> None:
    path = work_dir / "sd_dart_definitions-Release.txt"
    definitions = set(path.read_text().split()) if path.is_file() else set()
    for problem in wrapper_definition_problems(target, definitions):
        fail(problem)


def find_library(build_dir: Path, library: str) -> Path:
    matches = [p for p in build_dir.rglob(library) if p.is_file() and not p.is_symlink()]
    if not matches:
        fail(f"{library} not produced under {build_dir}")
    return matches[0]


def strip(target: Target, source: Path, dest: Path) -> None:
    if target.os in ("macos", "ios"):
        shutil.copy2(source, dest)
        run(["strip", "-x", str(dest)])
    elif target.os in ("android", "linux"):
        run([llvm_tool(target, "llvm-strip") if target.os == "android" else "strip",
             "--strip-unneeded", "-o", str(dest), str(source)])
    else:
        shutil.copy2(source, dest)


def upstream_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=UPSTREAM_DIR, text=True
    ).strip()


def upstream_info() -> dict:
    return {
        "repository": "leejet/stable-diffusion.cpp",
        "commit": upstream_commit(),
        "patches": sorted(p.name for p in (REPO_ROOT / "patches").glob("*.patch")),
    }


def build(target: Target, jobs: int) -> Path:
    if not HEADER.is_file():
        fail("third_party/stable-diffusion.cpp is missing; run "
             "`git submodule update --init --recursive`.")
    work_dir = BUILD_ROOT / target.name
    work_dir.mkdir(parents=True, exist_ok=True)
    cmake_args = configure_args(target, work_dir)
    run(["cmake", "-S", str(REPO_ROOT), "-B", str(work_dir), *cmake_args])
    check_wrapper_definitions(target, work_dir)
    run(["cmake", "--build", str(work_dir), "--config", "Release", "-j", str(jobs)])

    out_dir = BIN_ROOT / target.name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "lib").mkdir(parents=True)
    (out_dir / "symbols").mkdir()
    (out_dir / "include").mkdir()

    built = find_library(work_dir, target.library)
    shutil.copy2(built, out_dir / "symbols" / target.library)
    strip(target, built, out_dir / "lib" / target.library)
    windows_info = {}
    if target.os == "windows":
        import_lib = next(work_dir.rglob("stable-diffusion.lib"), None)
        if import_lib:
            shutil.copy2(import_lib, out_dir / "lib" / import_lib.name)
        from windows_runtime import crt_digests, read_bundle, stage_vc_runtime, vc_redist_dir
        toolset = (work_dir / "sd_native_msvc_toolset.txt").read_text().strip()
        staged = stage_vc_runtime(
            out_dir / "lib", "x64", vc_redist_dir(), allow_vulkan="vulkan" in target.accelerators,
            msvc_toolset=toolset,
        )
        windows_info = {
            "libraries": [target.library, *sorted(staged)],
            "windowsMsvcToolset": toolset,
            "windowsCrtSha256": crt_digests(read_bundle(out_dir / "lib")),
        }
    for header in HEADERS:
        shutil.copy2(header, out_dir / "include" / header.name)

    applied_patches = (work_dir / "sd_native_applied_patches.txt").read_text().splitlines()
    vulkan_info = {}
    if 'vulkan' in target.accelerators:
        # Without it glslang can store garbage for a rejected triangle or
        # diagonal element.
        if VULKAN_SHADER_PATCH not in applied_patches:
            fail(f"{target.name} compiled its shaders without patches/{VULKAN_SHADER_PATCH}")
        from vulkan_tri import build_diag_record, build_record, validate_artifact, validate_diag_artifact
        vulkan_info['vulkanTriF16'] = build_record(work_dir)
        vulkan_info['vulkanDiagF16'] = build_diag_record(work_dir)
        library = out_dir / 'lib' / target.library
        validate_artifact(library, vulkan_info['vulkanTriF16'])
        validate_diag_artifact(library, vulkan_info['vulkanDiagF16'])

    metal_library = None
    if 'metal' in target.accelerators:
        if METAL_LIBRARY_PATCH not in applied_patches:
            fail(f"{target.name} compiled Metal without patches/{METAL_LIBRARY_PATCH}")
        from metal_metallib import build_record, validate_artifact
        metal_library = build_record(work_dir)
        validate_artifact(out_dir / 'lib' / target.library, metal_library)

    info = {
        "target": target.name,
        "os": target.os,
        "library": target.library,
        **windows_info,
        **vulkan_info,
        "accelerators": list(target.accelerators),
        "upstream": upstream_info(),
        # upstream.patches is the retained patch inventory, including historical
        # allocator controls. Record actual target application separately.
        "patchApplication": {
            "applied": applied_patches,
            "appleAllocatorSource": (work_dir / "sd_native_apple_allocator_selection.txt").read_text().strip(),
        },
        "cmakeArgs": [a for a in cmake_args if not a.startswith("-DCMAKE_SHARED_LINKER_FLAGS")],
        "exportedSymbols": api_symbols(*HEADERS),
    }
    if metal_library is not None:
        info['metalLibrary'] = metal_library
    (out_dir / "build-info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"built {target.name}: {out_dir / 'lib' / target.library}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List build targets.")
    build_parser = sub.add_parser("build", help="Build one or more targets.")
    build_parser.add_argument("--target", action="append", required=True,
                              help="Target name, repeatable, or `all-host`.")
    build_parser.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args()

    if args.command == "list":
        for target in TARGETS.values():
            print(f"{target.name:20} {target.library:28} {','.join(target.accelerators)}")
        return

    host = {"Darwin": "darwin", "Linux": "linux", "Windows": "windows"}[platform.system()]
    host_arch = {"arm64": "aarch64"}.get(platform.machine().lower(), platform.machine().lower())
    names: list[str] = []
    for name in args.target:
        if name == "all-host":
            names += [
                t.name for t in TARGETS.values()
                if t.host in ("", host) and t.host_arch in ("", host_arch)
            ]
        elif name in TARGETS:
            names.append(name)
        else:
            fail(f"unknown target {name}; see `build.py list`.")
    for name in names:
        target = TARGETS[name]
        if target.host and target.host != host:
            fail(f"{name} must be built on a {target.host} host.")
        if target.host_arch and target.host_arch != host_arch:
            fail(f"{name} must be built on a {target.host_arch} host, not {host_arch}.")
        build(target, args.jobs)


if __name__ == "__main__":
    main()
