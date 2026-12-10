"""Checks embedded metallibs and distinguishes startup from source compilation."""
from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import build  # noqa: E402
import metal_metallib as metal  # noqa: E402

DEFAULT_LIBRARY = build.BIN_ROOT / "macos-arm64/lib/libstable-diffusion.dylib"
LIBRARY = Path(os.environ.get("SD_METAL_TEST_LIBRARY", DEFAULT_LIBRARY)).resolve()
DEVICE_SOURCE = Path("src/ggml-metal/ggml-metal-device.m")
OLD_GGML = "a5915eb0e47adef21c3f25b889a008925ea838c2"


def metallib(kernels: tuple[bytes, ...]) -> bytes:
    names = b"".join(b"NAME" + struct.pack("<H", len(name) + 1) + name + b"\0" for name in kernels)
    return b"MTLB" + bytes(12) + struct.pack("<Q", 24 + len(names)) + names


def thin(sections: dict[bytes, bytes], cpu: str = "arm64", sdk: int = 25) -> bytes:
    segment_size = 72 + 80 * len(sections)
    load_size = segment_size + 24
    header = struct.pack("<8I", 0xFEEDFACF, metal.CPU_TYPES[cpu], 0, 6, 2, load_size, 0, 0)
    data_start = (len(header) + load_size + 15) & ~15
    bodies = bytearray()
    entries = bytearray()
    for name, data in sections.items():
        entries += struct.pack("<16s16s2Q8I", name, b"__DATA", 0, len(data),
                               data_start + len(bodies), 4, 0, 0, 0, 0, 0, 0)
        bodies += data + bytes(-len(data) % 16)
    segment = struct.pack("<II16s4Q4I", 0x19, segment_size, b"__DATA",
                          0, len(bodies), data_start, len(bodies), 3, 3, len(sections), 0)
    version = struct.pack("<6I", 0x32, 24, 1, 0x0D0300, sdk << 16, 0)
    return (header + segment + entries + version).ljust(data_start, b"\0") + bodies


class MetalMetallibUnitTest(unittest.TestCase):
    def test_section_span(self) -> None:
        payload = metallib(metal.DEFAULT_KERNELS) + bytes(5)
        arm = thin({metal.DEFAULT_SECTION: payload})
        intel = thin({metal.DEFAULT_SECTION: metallib(metal.DEFAULT_KERNELS[:1])}, cpu="x86_64")
        start = struct.calcsize(">12I")
        fat = (struct.pack(">12I", 0xCAFEBABE, 2,
                           metal.CPU_TYPES["x86_64"], 0, start, len(intel), 0,
                           metal.CPU_TYPES["arm64"], 0, start + len(intel), len(arm), 0)
               + intel + arm)
        for name, binary, arch in (("thin", arm, None), ("universal", fat, "arm64")):
            with self.subTest(name=name):
                offset, length = metal.section_span(binary, metal.DEFAULT_SECTION, arch=arch)
                self.assertEqual((binary.index(payload), len(payload)), (offset, length))
                self.assertEqual(payload, binary[offset:offset + length])
                with self.assertRaisesRegex(ValueError, "missing __sd_metal_tens section"):
                    metal.section_span(binary, metal.TENSOR_SECTION, arch=arch)

    def test_thin_and_universal(self) -> None:
        sections = {metal.DEFAULT_SECTION: metallib(metal.DEFAULT_KERNELS) + bytes(5)}
        arm = thin({**sections, metal.TENSOR_SECTION: metallib(metal.TENSOR_KERNELS)}, sdk=26)
        intel = thin(sections, cpu="x86_64", sdk=26)
        metal.validate_macho_slice(arm, arch="arm64")
        metal.validate_macho_slice(intel, arch="x86_64")
        for magic, entry in ((0xCAFEBABE, struct.Struct(">5I")),
                             (0xCAFEBABF, struct.Struct(">2I2Q2I"))):
            with self.subTest(magic=hex(magic)):
                start = 8 + 2 * entry.size
                fat = struct.pack(">2I", magic, 2)
                extra = (0,) if magic == 0xCAFEBABF else ()
                fat += entry.pack(metal.CPU_TYPES["arm64"], 0, start, len(arm), 0, *extra)
                fat += entry.pack(metal.CPU_TYPES["x86_64"], 0, start + len(arm), len(intel), 0, *extra)
                fat += arm + intel
                metal.validate_macho_slice(fat, arch="arm64")
                metal.validate_macho_slice(fat, arch="x86_64")
                with self.assertRaisesRegex(ValueError, "truncated x86_64 Mach-O slice"):
                    metal.validate_macho_slice(fat[:-1], arch="x86_64")

    def test_bad_or_missing_payload(self) -> None:
        good = metallib(metal.DEFAULT_KERNELS)
        for data, error in ((b"BAD!" + good[4:], "bad MTLB magic"),
                            (good[:-1], "truncated MTLB"),
                            (good + b"\x01", "non-zero trailing padding"),
                            (metallib(metal.DEFAULT_KERNELS[:3]), "lacks kernel_cpy_bf16_f32")):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                metal.validate_macho_slice(thin({metal.DEFAULT_SECTION: data}), arch="arm64")
        with self.assertRaisesRegex(ValueError, "missing __sd_metallib"):
            metal.validate_macho_slice(thin({}), arch="arm64")
        with self.assertRaisesRegex(ValueError, "missing __sd_metal_tens"):
            metal.validate_macho_slice(thin({metal.DEFAULT_SECTION: good}, sdk=26), arch="arm64")
        with self.assertRaisesRegex(ValueError, "truncated __sd_metallib section"):
            metal.validate_macho_slice(thin({metal.DEFAULT_SECTION: good})[:-16], arch="arm64")

    def test_provenance_binds_packaged_bytes(self) -> None:
        good = metallib(metal.DEFAULT_KERNELS)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "sd_metallib"
            root.mkdir()
            (root / "default.metallib").write_bytes(good)
            (root / "metadata.json").write_text(
                '{"sdk":"macosx","sdkVersion":"25.0","defaultTargetOS":"macos14.0",'
                '"defaultLanguage":"metal3.1","tensorTargetOS":null,"kernelCount":36}')
            record = metal.build_record(Path(work))
        metal.validate_artifact_bytes(thin({metal.DEFAULT_SECTION: good}), record)
        changed = good[:5] + b"\x01" + good[6:]
        with self.assertRaisesRegex(ValueError, "defaultMetallibSha256"):
            metal.validate_artifact_bytes(thin({metal.DEFAULT_SECTION: changed}), record)

    def test_runtime_patch_composes_with_allocator_backport(self) -> None:
        ggml = build.UPSTREAM_DIR / "ggml"
        for revision in ("HEAD", OLD_GGML):
            with self.subTest(revision=revision), tempfile.TemporaryDirectory() as work:
                git_path = Path("ggml") / DEVICE_SOURCE
                source = Path(work) / git_path
                source.parent.mkdir(parents=True)
                source.write_bytes(subprocess.check_output(
                    ["git", "-C", str(ggml), "show", f"{revision}:{DEVICE_SOURCE.as_posix()}"]))
                patches = ["ggml_metal_embedded_metallib.patch"]
                if revision == OLD_GGML:
                    patches.insert(0, "ggml_metal_apple_vm_allocate.patch")
                for name in patches:
                    subprocess.run(["git", "apply", str(ROOT / "patches" / name)], cwd=work, check=True)
                self.assertIn(b"newLibraryWithData:", source.read_bytes())


class MetalMetallibArtifactTest(unittest.TestCase):
    def test_runtime_contains_default_metallib(self) -> None:
        if not LIBRARY.is_file():
            if os.environ.get("SD_REQUIRE_RUNTIME"):
                self.fail(f"missing runtime {LIBRARY}")
            self.skipTest("no built Metal runtime")
        metal.validate_macho_slice(LIBRARY.read_bytes(), arch="arm64")


@unittest.skipUnless(sys.platform == "darwin" and os.uname().machine == "arm64", "requires arm64 macOS")
class MetalMetallibRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not LIBRARY.is_file():
            if os.environ.get("SD_REQUIRE_RUNTIME"):
                raise AssertionError(f"missing runtime {LIBRARY}")
            raise unittest.SkipTest("no built Metal runtime")
        work = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.probe = Path(work) / "metal_floor_check"
        subprocess.run(["clang", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal",
                        "-I", str(build.HEADER.parent), "-I", str(build.WRAPPER_HEADER.parent),
                        str(ROOT / "tools/apple/metal_floor_check.m"), "-o", str(cls.probe)], check=True)

    def _mutated_library(self, transform: Callable[[bytes], bytes]) -> Path:
        work = self.enterContext(tempfile.TemporaryDirectory())
        copy = Path(work) / LIBRARY.name
        data = LIBRARY.read_bytes()
        offset, length = metal.section_span(data, metal.DEFAULT_SECTION, arch="arm64")
        payload = transform(data[offset:offset + length])
        self.assertEqual(length, len(payload))
        copy.write_bytes(data[:offset] + payload + data[offset + length:])
        subprocess.run(["codesign", "--force", "--sign", "-", str(copy)],
                       check=True, capture_output=True)
        return copy

    def probe_library(self, library: Path = LIBRARY, *, bf16: bool = False,
                      require_precompiled: bool = False, force_source: bool = False,
                      expected_returncode: int = 0) -> str:
        args = [str(self.probe), str(library)]
        if bf16:
            args.append("--bf16")
        if require_precompiled:
            args.append("--require-precompiled")
        env = dict(os.environ, MTL_SHADER_CACHE_SIZE="0")
        env.pop("SD_DART_METAL_FORCE_SOURCE", None)
        if force_source:
            env["SD_DART_METAL_FORCE_SOURCE"] = "1"
        result = subprocess.run(args, env=env, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=120)
        if result.returncode == 3 and not os.environ.get("SD_REQUIRE_METAL_GENERATION"):
            self.skipTest(result.stdout.strip())
        self.assertEqual(expected_returncode, result.returncode, result.stdout)
        print(result.stdout.splitlines()[0], flush=True)
        return result.stdout

    def test_precompiled_skips_all_source_libraries(self) -> None:
        log = self.probe_library(require_precompiled=True)
        self.assertIn("loaded precompiled embedded metallib in", log)
        self.assertNotIn("compiled '", log)
        if os.environ.get("SD_REQUIRE_METAL_GENERATION"):
            self.assertRegex(log, r"has bfloat\s+= true")

    def test_force_source_compiles_all_embedded_libraries(self) -> None:
        log = self.probe_library(force_source=True)
        self.assertIn("SD_DART_METAL_FORCE_SOURCE set", log)
        self.assertIn("loaded 36 libraries from embedded data", log)
        self.assertNotIn("loaded precompiled embedded metallib in", log)

    def _assert_source_fallback(self, library: Path, reason: str, *, bf16: bool = False) -> None:
        log = self.probe_library(library, bf16=bf16)
        self.assertIn("MTL0\t", log)
        self.assertIn(reason, log)
        self.assertIn("falling back to embedded source", log)
        self.assertIn("loaded 36 libraries from embedded data", log)
        self.assertNotIn("loaded precompiled embedded metallib in", log)

        log = self.probe_library(library, bf16=bf16, require_precompiled=True, expected_returncode=1)
        self.assertIn("Metal did not initialize from the precompiled library", log)

    def test_corrupt_metallib_falls_back_to_embedded_source(self) -> None:
        def replace_magic(payload: bytes) -> bytes:
            self.assertEqual(b"MTLB", payload[:4])
            return b"BAD!" + payload[4:]

        library = self._mutated_library(replace_magic)
        with self.assertRaisesRegex(ValueError, "bad MTLB magic"):
            metal.validate_macho_slice(library.read_bytes(), arch="arm64")
        self._assert_source_fallback(library, "failed to load embedded precompiled metallib")

    def test_missing_bf16_kernel_falls_back_to_embedded_source(self) -> None:
        def rename_kernel(payload: bytes) -> bytes:
            name = b"kernel_cpy_bf16_f32\0"
            self.assertIn(name, payload)
            return payload.replace(name, b"kernel_cpy_bf16_f3x\0")

        library = self._mutated_library(rename_kernel)
        with self.assertRaisesRegex(ValueError, "lacks kernel_cpy_bf16_f32"):
            metal.validate_macho_slice(library.read_bytes(), arch="arm64")
        self._assert_source_fallback(
            library, "precompiled metallib lacks BF16 kernels, falling back to embedded source", bf16=True)
