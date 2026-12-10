"""Validate the Metal payloads in each shipped Mach-O architecture."""
from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SECTION = b"__sd_metallib"
TENSOR_SECTION = b"__sd_metal_tens"
DEFAULT_KERNELS = (
    b"kernel_mul_mm_f16_f32",
    b"kernel_flash_attn_ext_f16_dk64_dv64",
    b"kernel_cpy_f32_f16",
    b"kernel_cpy_bf16_f32",
    b"kernel_mul_mm_bf16_f32",
    b"kernel_get_rows_bf16",
)
TENSOR_KERNELS = (b"kernel_flash_attn_ext_tensor_f16_dk64_dv64",
                  b"kernel_flash_attn_ext_tensor_bf16_dk64_dv64")
CPU_TYPES = {"arm64": 0x0100000C, "x86_64": 0x01000007}
FAT_ENTRIES = {b"\xca\xfe\xba\xbe": struct.Struct(">5I"),
               b"\xca\xfe\xba\xbf": struct.Struct(">2I2Q2I")}
THIN_MAGIC = b"\xcf\xfa\xed\xfe"
MACH_HEADER = struct.Struct("<8I")
LOAD_COMMAND = struct.Struct("<II")
SEGMENT = struct.Struct("<II16s4Q4I")
SECTION = struct.Struct("<16s16s2Q8I")
BUILD_VERSION = struct.Struct("<6I")
LC_SEGMENT_64 = 0x19
LC_BUILD_VERSION = 0x32
METAL_TARGETS = {1: ("macosx", "macos14.0", "macos26.0"),
                 2: ("iphoneos", "ios17.0", "ios26.0"),
                 7: ("iphonesimulator", "ios17.0-simulator", "ios26.0-simulator")}


@dataclass(frozen=True)
class MachSlice:
    cpu_type: int
    platform: int
    sdk_version: int
    section_spans: dict[bytes, tuple[int, int]]


def _unpack(layout: struct.Struct, data: memoryview, offset: int, limit: int) -> tuple:
    if offset < 0 or offset + layout.size > limit:
        raise ValueError("Metal metallib: truncated Mach-O structure")
    return layout.unpack_from(data, offset)


def _thin_slice(data: memoryview, slice_offset: int) -> MachSlice:
    if data[:4] != THIN_MAGIC:
        raise ValueError("Metal metallib: expected a 64-bit Mach-O slice")
    _, cpu_type, _, _, ncmds, command_bytes, _, _ = _unpack(MACH_HEADER, data, 0, len(data))
    cursor = MACH_HEADER.size
    end = cursor + command_bytes
    if end > len(data):
        raise ValueError("Metal metallib: truncated Mach-O load commands")
    section_spans: dict[bytes, tuple[int, int]] = {}
    build_version = None
    for _ in range(ncmds):
        command, size = _unpack(LOAD_COMMAND, data, cursor, end)
        limit = cursor + size
        if size < LOAD_COMMAND.size or size % 8 or limit > end:
            raise ValueError("Metal metallib: invalid Mach-O load command size")
        if command == LC_SEGMENT_64:
            _, _, segment, _, _, file_offset, file_size, _, _, count, _ = _unpack(SEGMENT, data, cursor, limit)
            start = cursor + SEGMENT.size
            if start + count * SECTION.size != limit:
                raise ValueError("Metal metallib: invalid Mach-O section count")
            if segment.rstrip(b"\0") == b"__DATA":
                for offset in range(start, limit, SECTION.size):
                    name, owner, _, length, begin, align, _, _, flags, *_ = SECTION.unpack_from(data, offset)
                    name = name.rstrip(b"\0")
                    if name not in (DEFAULT_SECTION, TENSOR_SECTION):
                        continue
                    if name in section_spans or owner.rstrip(b"\0") != b"__DATA":
                        raise ValueError(f"Metal metallib: invalid or duplicate {name.decode()} section")
                    if (align < 4 or begin % 16 or flags & 0xFF or begin < max(end, file_offset)
                            or begin + length > min(len(data), file_offset + file_size)):
                        raise ValueError(f"Metal metallib: invalid or truncated {name.decode()} section")
                    section_spans[name] = (slice_offset + begin, length)
        elif command == LC_BUILD_VERSION:
            if build_version is not None:
                raise ValueError("Metal metallib: duplicate Mach-O build version")
            _, _, platform, _, sdk_version, _ = _unpack(BUILD_VERSION, data, cursor, limit)
            build_version = (platform, sdk_version)
        cursor = limit
    if cursor != end or build_version is None:
        raise ValueError("Metal metallib: missing or malformed Mach-O build version")
    return MachSlice(cpu_type, *build_version, section_spans)


def _macho_slice(binary: bytes, arch: str | None) -> MachSlice:
    cpu_type = CPU_TYPES[arch] if arch is not None else None
    data = memoryview(binary)
    slice_offset = 0
    fat_entry = FAT_ENTRIES.get(binary[:4])
    if fat_entry is not None:
        if arch is None:
            raise ValueError("Metal metallib: specify an architecture for a universal Mach-O")
        (count,) = _unpack(struct.Struct(">I"), data, 4, len(data))
        table_end = 8 + count * fat_entry.size
        if table_end > len(data):
            raise ValueError("Metal metallib: truncated Mach-O architecture table")
        matches = []
        for offset in range(8, table_end, fat_entry.size):
            cpu, _, begin, size, *_ = fat_entry.unpack_from(data, offset)
            if cpu == cpu_type:
                if begin < table_end or begin + size > len(data):
                    raise ValueError(f"Metal metallib: truncated {arch} Mach-O slice")
                matches.append((begin, size))
        if len(matches) != 1:
            raise ValueError(f"Metal metallib: missing or duplicate {arch} Mach-O slice")
        (slice_offset, size), = matches
        data = data[slice_offset:slice_offset + size]
    result = _thin_slice(data, slice_offset)
    if result.cpu_type not in CPU_TYPES.values() or (cpu_type is not None and result.cpu_type != cpu_type):
        raise ValueError(f"Metal metallib: unexpected Mach-O architecture ({result.cpu_type:#x})")
    return result


def section_span(binary: bytes, section: bytes, *, arch: str | None = None) -> tuple[int, int]:
    """Return a Metal section's offset in the full binary and its length."""
    image = _macho_slice(binary, arch)
    if section not in image.section_spans:
        raise ValueError(f"Metal metallib: missing {section.decode()} section")
    return image.section_spans[section]


def _payload(data: memoryview, section: bytes, kernels: tuple[bytes, ...]) -> bytes:
    name = section.decode()
    if data[:4] != b"MTLB":
        raise ValueError(f"Metal metallib: bad MTLB magic in {name}")
    # The library's own file size excludes any Mach-O alignment padding.
    (size,) = _unpack(struct.Struct("<Q"), data, 16, len(data))
    if not 24 <= size <= len(data):
        raise ValueError(f"Metal metallib: invalid or truncated MTLB payload in {name}")
    if any(data[size:]):
        raise ValueError(f"Metal metallib: non-zero trailing padding in {name}")
    payload = bytes(data[:size])
    for kernel in kernels:
        name_tag = b"NAME" + struct.pack("<H", len(kernel) + 1) + kernel + b"\0"
        if name_tag not in payload:
            raise ValueError(f"Metal metallib: {name} lacks {kernel.decode()}")
    return payload


def _slice_payloads(binary: bytes, image: MachSlice, expect_tensor: bool | None) -> dict[bytes, bytes]:
    if expect_tensor is None:
        expect_tensor = image.cpu_type == CPU_TYPES["arm64"] and image.sdk_version >> 16 >= 26
    required = {DEFAULT_SECTION: DEFAULT_KERNELS}
    if expect_tensor:
        required[TENSOR_SECTION] = TENSOR_KERNELS
    for section in required:
        if section not in image.section_spans:
            raise ValueError(f"Metal metallib: missing {section.decode()} section")
    if not expect_tensor and TENSOR_SECTION in image.section_spans:
        raise ValueError("Metal metallib: unexpected tensor section")
    data = memoryview(binary)
    payloads = {}
    for section, kernels in required.items():
        offset, length = image.section_spans[section]
        payloads[section] = _payload(data[offset:offset + length], section, kernels)
    return payloads


def validate_macho_slice(binary: bytes, *, arch: str, expect_tensor: bool | None = None) -> None:
    _slice_payloads(binary, _macho_slice(binary, arch), expect_tensor)


def _provenance(kind: str, data: bytes | None) -> dict:
    return {f"{kind}MetallibBytes": len(data) if data is not None else 0,
            f"{kind}MetallibSha256": hashlib.sha256(data).hexdigest() if data is not None else None}


def build_record(build_root: Path) -> dict:
    root = build_root / "sd_metallib"
    metadata = json.loads((root / "metadata.json").read_text())
    default = (root / "default.metallib").read_bytes()
    tensor = (root / "ggml-tensor.metallib").read_bytes() if metadata["tensorTargetOS"] else None
    return {"schemaVersion": 1, **metadata,
            **_provenance("default", default), **_provenance("tensor", tensor)}


def validate_artifact_bytes(binary: bytes, record: dict | None) -> None:
    image = _macho_slice(binary, None)
    payloads = _slice_payloads(binary, image, None)
    if not isinstance(record, dict) or type(record.get("schemaVersion")) is not int or record["schemaVersion"] != 1:
        raise ValueError("Metal metallib: missing or unsupported build provenance")
    if image.platform not in METAL_TARGETS:
        raise ValueError(f"Metal metallib: unexpected Mach-O platform ({image.platform})")
    sdk, default_os, tensor_os = METAL_TARGETS[image.platform]
    sdk_version = (image.sdk_version >> 16, (image.sdk_version >> 8) & 255, image.sdk_version & 255)
    valid_sdk_versions = {".".join(map(str, sdk_version))}
    if sdk_version[-1] == 0:
        valid_sdk_versions.add(".".join(map(str, sdk_version[:2])))
    if not isinstance(record.get("sdkVersion"), str) or record["sdkVersion"] not in valid_sdk_versions:
        raise ValueError("Metal metallib: sdkVersion does not match the compiled slice")
    expect_tensor = TENSOR_SECTION in payloads
    expected = {"sdk": sdk, "defaultTargetOS": default_os, "defaultLanguage": "metal3.1",
                "tensorTargetOS": tensor_os if expect_tensor else None,
                **_provenance("default", payloads[DEFAULT_SECTION]),
                **_provenance("tensor", payloads.get(TENSOR_SECTION))}
    for field, value in expected.items():
        if field not in record or record[field] != value:
            raise ValueError(f"Metal metallib: {field} does not match the compiled slice")
    if type(record.get("kernelCount")) is not int or record["kernelCount"] < 1:
        raise ValueError("Metal metallib: missing compiled kernel source count")


def validate_artifact(library: Path, record: dict | None) -> None:
    validate_artifact_bytes(library.read_bytes(), record)
