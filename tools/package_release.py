#!/usr/bin/env python3
"""Packages `bin/<target>/` payloads into release archives.

Writes `dist/stable-diffusion-native-runtime-<target>-<tag>.tar.gz` (stripped
runtime, headers, licenses, build info), a matching `-symbols` archive with the
unstripped library for crash symbolication, `manifest.json` and `SHA256SUMS`.
`--apple-xcframework` also writes the SwiftPM XCFramework zip; its `sha256` is
the `binaryTarget` checksum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import apple_xcframework
import metal_metallib
from build import BIN_ROOT, HEADERS, REPO_ROOT, TARGETS, UPSTREAM_DIR, upstream_info

PACKAGE = "stable-diffusion-native"
TAG_PATTERN = re.compile(r"^v\d+\.\d+\.\d+(-[1-9]\d*)?$")
LICENSES = {
    "LICENSE": REPO_ROOT / "LICENSE",
    "licenses/stable-diffusion.cpp.LICENSE": UPSTREAM_DIR / "LICENSE",
    "licenses/ggml.LICENSE": UPSTREAM_DIR / "ggml" / "LICENSE",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reset(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = 0
    return info


def write_archive(dest: Path, entries: dict[str, Path]) -> None:
    from runtime_archive import validate_names
    validate_names(entries)
    if any(not path.is_file() or path.is_symlink() for path in entries.values()):
        raise ValueError('archive source contains a linked or nonregular file')
    with tarfile.open(dest, "w:gz") as archive:
        for name in sorted(entries):
            archive.add(entries[name], arcname=name, filter=_reset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--dist", type=Path, default=REPO_ROOT / "dist")
    parser.add_argument("--apple-xcframework", action="store_true",
                        help="Also package the Apple slices as a SwiftPM XCFramework.")
    args = parser.parse_args()
    if not TAG_PATTERN.match(args.tag):
        print(f"error: tag {args.tag!r} must look like v0.1.0 or v0.1.0-2", file=sys.stderr)
        sys.exit(1)

    if args.dist.exists():
        shutil.rmtree(args.dist)
    args.dist.mkdir(parents=True)

    artifacts = []
    for name, target in TARGETS.items():
        root = BIN_ROOT / name
        if not root.is_dir():
            continue
        info = json.loads((root / "build-info.json").read_text())
        lib_dir = root / "lib"
        if 'vulkan' in target.accelerators:
            from vulkan_tri import validate_artifact, validate_diag_artifact
            validate_artifact(lib_dir / target.library, info.get('vulkanTriF16'))
            validate_diag_artifact(lib_dir / target.library, info.get('vulkanDiagF16'))
        if 'metal' in target.accelerators:
            metal_metallib.validate_artifact(lib_dir / target.library, info.get('metalLibrary'))
        if target.os == "windows":
            from windows_runtime import read_bundle, require_bundle
            require_bundle(read_bundle(lib_dir), target.library, info, allow_vulkan="vulkan" in target.accelerators)
        runtime = args.dist / f"{PACKAGE}-runtime-{name}-{args.tag}.tar.gz"
        entries = {
            f"lib/{p.name}": p for p in sorted(lib_dir.iterdir())
        }
        for header in HEADERS:
            entries[f"include/{header.name}"] = root / "include" / header.name
        entries["build-info.json"] = root / "build-info.json"
        entries.update(LICENSES)
        write_archive(runtime, entries)

        symbols = args.dist / f"{PACKAGE}-symbols-{name}-{args.tag}.tar.gz"
        write_archive(symbols, {f"symbols/{target.library}": root / "symbols" / target.library})

        for kind, path in (("runtime", runtime), ("symbols", symbols)):
            artifacts.append({
                "target": name,
                "kind": kind,
                "file": path.name,
                "sha256": sha256(path),
                "size": path.stat().st_size,
                "library": target.library,
                **({"libraries": sorted(
                    p.name for p in lib_dir.iterdir() if p.is_file()
                    and p.suffix.lower() in (".dll", ".so", ".dylib")
                )} if kind == "runtime" and target.os == "windows" else {}),
                "accelerators": info["accelerators"],
            })

    if not artifacts:
        print("error: nothing to package under bin/", file=sys.stderr)
        sys.exit(1)

    if args.apple_xcframework:
        xcframework = apple_xcframework.build_xcframework(args.tag, args.dist)
        artifacts.append({
            "target": "apple",
            "kind": "xcframework",
            "file": xcframework.name,
            "sha256": sha256(xcframework),
            "size": xcframework.stat().st_size,
            "library": f"{apple_xcframework.FRAMEWORK}.framework",
            "accelerators": ["metal", "cpu"],
            "slices": [s.identifier for s in apple_xcframework.SLICES],
            "minimumOS": {"ios": apple_xcframework.APPLE_IOS_MIN,
                          "macos": apple_xcframework.APPLE_MACOS_MIN},
        })

    manifest = {
        "schemaVersion": 1,
        "package": PACKAGE,
        "tag": args.tag,
        "source": {
            "repository": "leehack/stable-diffusion-native",
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
            ).strip(),
        },
        "upstream": upstream_info(),
        "artifacts": artifacts,
    }
    (args.dist / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    sums = "".join(f"{a['sha256']}  {a['file']}\n" for a in artifacts)
    (args.dist / "SHA256SUMS").write_text(sums)
    for artifact in artifacts:
        print(f"{artifact['file']}  {artifact['size'] >> 20} MB")


if __name__ == "__main__":
    main()
