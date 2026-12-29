import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import apple_xcframework  # noqa: E402
import validate_artifacts  # noqa: E402
from build import HEADERS, TARGETS, WRAPPER_HEADER, wrapper_definition_problems  # noqa: E402
from package_release import TAG_PATTERN  # noqa: E402
from sd_api import api_symbols  # noqa: E402
from validate_artifacts import (  # noqa: E402
    APPLE_STATIC_DESTRUCTOR_IMPORT,
    ELF_STATIC_DESTRUCTOR_IMPORT,
    ELF_STREAM_INIT_IMPORT,
    IOS_HOST_BUFFER_IMPORT,
    elf_imports_symbol,
    elf_undefined_symbols,
    imports_symbol,
)

HEADER = """
#if __GNUC__ >= 4
#define SD_API __attribute__((visibility("default")))
#endif
// SD_API void commented_out(void);
/* SD_API void block_commented(void); */
extern SD_API const char* sample_method_to_str[];
SD_API sd_ctx_t* new_sd_ctx(const sd_ctx_params_t* params);
SD_API bool generate_image(sd_ctx_t* sd_ctx,
                           const sd_img_gen_params_t* params,
                           sd_image_t** images_out,
                           int* num_images_out);
static inline int not_exported(void) { return 0; }
"""


class ApiSymbolsTest(unittest.TestCase):
    def test_collects_functions_and_arrays_but_not_macros_or_comments(self):
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / "stable-diffusion.h"
            header.write_text(HEADER)
            self.assertEqual(
                api_symbols(header),
                ["generate_image", "new_sd_ctx", "sample_method_to_str"],
            )

    def test_merges_the_symbols_of_several_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            upstream = Path(tmp) / "stable-diffusion.h"
            upstream.write_text(HEADER)
            wrapper = Path(tmp) / "wrapper.h"
            wrapper.write_text("SD_API void sd_dart_added(void* token);\n")
            self.assertEqual(
                api_symbols(upstream, wrapper),
                ["generate_image", "new_sd_ctx", "sample_method_to_str", "sd_dart_added"],
            )

    def test_wrapper_header_adds_only_the_documented_exports(self):
        self.assertEqual(
            api_symbols(WRAPPER_HEADER),
            [
                "sd_dart_cancel_generation",
                "sd_dart_ctx_create_intrinsic_tiny_v2",
                "sd_dart_ctx_create_v2",
                "sd_dart_ctx_has_control_net_v2",
                "sd_dart_ctx_supports_preview_v1",
                "sd_dart_exit_call_begin",
                "sd_dart_exit_call_end",
                "sd_dart_exit_free",
                "sd_dart_exit_set_wait_ms",
                "sd_dart_exit_teardown",
                "sd_dart_exit_track",
                "sd_dart_exit_tracked_count",
                "sd_dart_exit_untrack",
                "sd_dart_generate_image_preview_v1",
                "sd_dart_generate_image_required_loras_v2",
                "sd_dart_generate_image_v2",
                "sd_dart_gpu_device_count",
                "sd_dart_gpu_device_lost",
                "sd_dart_gpu_device_memory",
                "sd_dart_graph_split_cuts",
                "sd_dart_graph_split_set_threshold",
                "sd_dart_graph_split_threshold",
                "sd_dart_last_error",
                "sd_dart_log_dropped",
                "sd_dart_log_enable",
                "sd_dart_log_read",
                "sd_dart_log_set_level",
                "sd_dart_preview_next_id",
                "sd_dart_preview_read",
                "sd_dart_program_status_v1",
                "sd_dart_progress_enable",
                "sd_dart_progress_read",
                "sd_dart_run_image_program_v1",
                "sd_dart_upscale_v1",
                "sd_dart_upscaler_cancel_v1",
                "sd_dart_upscaler_create_v1",
                "sd_dart_upscaler_info_v1",
                "sd_dart_upscaler_progress_read_v1",
            ],
        )


STATIC_WITH_DESTRUCTOR = """
struct Static { ~Static(); };
Static::~Static() {}
Static instance;
"""
OWN_REGISTRATION = """
extern "C" __attribute__((visibility("hidden"))) int __cxa_atexit(void (*)(void*), void*, void*) {
    return 0;
}
"""

HOST_BUFFER_WITH_POSIX_MEMALIGN = """
#include <stdlib.h>
void *host_buffer(unsigned long n) {
    void *p = 0;
    return posix_memalign(&p, 16384, n) == 0 ? p : 0;
}
"""
HOST_BUFFER_WITH_VM_ALLOCATE = """
#include <mach/mach.h>
void *host_buffer(unsigned long n) {
    vm_address_t p = 0;
    return vm_allocate(mach_task_self(), &p, n, VM_FLAGS_ANYWHERE) == KERN_SUCCESS ? (void *) p : 0;
}
"""


@unittest.skipUnless(sys.platform == "darwin", "reads Mach-O imports with nm")
class StaticDestructorImportTest(unittest.TestCase):
    def build(self, directory: str, name: str, source: str, *archs: str,
              install_name: str | None = None) -> Path:
        path = Path(directory) / f"{name}.cpp"
        path.write_text(source)
        library = Path(directory) / f"lib{name}.dylib"
        flags = [flag for arch in archs for flag in ("-arch", arch)]
        if install_name:
            flags.extend(["-Wl,-install_name," + install_name])
        subprocess.run([shutil.which("c++"), "-std=c++17", "-shared", *flags, str(path),
                        "-o", str(library)], check=True)
        return library

    def test_tells_the_system_registration_from_the_library_s_own(self):
        with tempfile.TemporaryDirectory() as tmp:
            system = self.build(tmp, "system", STATIC_WITH_DESTRUCTOR)
            own = self.build(tmp, "own", STATIC_WITH_DESTRUCTOR + OWN_REGISTRATION)
            self.assertTrue(imports_symbol(system, APPLE_STATIC_DESTRUCTOR_IMPORT))
            self.assertFalse(imports_symbol(own, APPLE_STATIC_DESTRUCTOR_IMPORT))

    def test_reads_the_named_architecture_of_a_universal_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            system = self.build(tmp, "system", STATIC_WITH_DESTRUCTOR, "arm64", "x86_64")
            for arch in ("arm64", "x86_64"):
                self.assertTrue(imports_symbol(system, APPLE_STATIC_DESTRUCTOR_IMPORT, arch))

    def test_tells_posix_memalign_host_buffers_from_vm_allocate_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = self.build(tmp, "old", HOST_BUFFER_WITH_POSIX_MEMALIGN)
            new = self.build(tmp, "new", HOST_BUFFER_WITH_VM_ALLOCATE)
            self.assertTrue(imports_symbol(old, IOS_HOST_BUFFER_IMPORT))
            self.assertFalse(imports_symbol(new, IOS_HOST_BUFFER_IMPORT))

    def test_validate_rejects_ios_posix_memalign_and_allows_vm_allocate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            old = self.build(tmp, "old", OWN_REGISTRATION + HOST_BUFFER_WITH_POSIX_MEMALIGN,
                             install_name="@rpath/libstable-diffusion.dylib")
            new = self.build(tmp, "new", OWN_REGISTRATION + HOST_BUFFER_WITH_VM_ALLOCATE,
                             install_name="@rpath/libstable-diffusion.dylib")
            bin_root = tmp_path / "bin"

            def stage(target_name: str, built: Path) -> None:
                target_dir = bin_root / target_name
                lib_path = target_dir / "lib" / TARGETS[target_name].library
                lib_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(built, lib_path)
                (target_dir / "build-info.json").write_text(json.dumps({"target": target_name}))

            with patch.object(validate_artifacts, "BIN_ROOT", bin_root), \
                 patch.object(validate_artifacts, "HEADERS", []), \
                 patch.object(validate_artifacts, "api_symbols", return_value=[]), \
                 patch.object(validate_artifacts, "exported_symbols", return_value=set()), \
                 patch.object(validate_artifacts.metal_metallib, "validate_artifact"):
                stage("ios-arm64", old)
                problems = validate_artifacts.validate(TARGETS["ios-arm64"])
                self.assertEqual(len(problems), 1)
                self.assertIn(IOS_HOST_BUFFER_IMPORT, problems[0])

                stage("ios-arm64", new)
                self.assertEqual(validate_artifacts.validate(TARGETS["ios-arm64"]), [])

                stage("macos-arm64", old)
                self.assertEqual(validate_artifacts.validate(TARGETS["macos-arm64"]), [])


# `readelf --dyn-syms -W` of GNU binutils and of LLVM: the first appends the
# index of a symbol's version, the second does not.
GNU_DYNAMIC_SYMBOLS = """
Symbol table '.dynsym' contains 5 entries:
   Num:    Value          Size Type    Bind   Vis      Ndx Name
     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT  UND
     1: 0000000000000000     0 FUNC    WEAK   DEFAULT  UND __cxa_finalize@GLIBC_2.17 (3)
     2: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND __cxa_atexit@GLIBC_2.17 (3)
     3: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND dlsym@GLIBC_2.34 (9)
     4: 00000000005d0a40   128 FUNC    GLOBAL DEFAULT   12 new_sd_ctx
"""
LLVM_DYNAMIC_SYMBOLS = """
Symbol table '.dynsym' contains 4 entries:
   Num:    Value          Size Type    Bind   Vis       Ndx Name
     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT   UND
     1: 0000000000000000     0 FUNC    GLOBAL DEFAULT   UND dlsym@GLIBC_2.34
     2: 0000000000000000     0 FUNC    GLOBAL DEFAULT   UND __cxa_finalize
     3: 00000000005d0a40   128 FUNC    GLOBAL DEFAULT    12 __cxa_atexit
"""


class ElfUndefinedSymbolsTest(unittest.TestCase):
    def test_names_the_imports_without_their_versions(self):
        self.assertEqual(elf_undefined_symbols(GNU_DYNAMIC_SYMBOLS),
                         {"__cxa_finalize", "__cxa_atexit", "dlsym"})

    def test_a_definition_of_the_name_is_not_an_import(self):
        self.assertEqual(elf_undefined_symbols(LLVM_DYNAMIC_SYMBOLS), {"dlsym", "__cxa_finalize"})


@unittest.skipUnless(sys.platform == "linux" and shutil.which("readelf") and shutil.which("c++"),
                     "reads ELF imports with readelf")
class ElfStaticDestructorImportTest(unittest.TestCase):
    def build(self, directory: str, name: str, source: str) -> Path:
        path = Path(directory) / f"{name}.cpp"
        path.write_text(source)
        library = Path(directory) / f"lib{name}.so"
        subprocess.run([shutil.which("c++"), "-std=c++17", "-shared", "-fPIC", str(path),
                        "-o", str(library)], check=True)
        return library

    def test_tells_the_system_registration_from_the_library_s_own(self):
        with tempfile.TemporaryDirectory() as tmp:
            system = self.build(tmp, "system", STATIC_WITH_DESTRUCTOR)
            own = self.build(tmp, "own", STATIC_WITH_DESTRUCTOR + OWN_REGISTRATION)
            self.assertTrue(elf_imports_symbol(system, ELF_STATIC_DESTRUCTOR_IMPORT))
            self.assertFalse(elf_imports_symbol(own, ELF_STATIC_DESTRUCTOR_IMPORT))

    def test_finds_the_stream_initializer_of_an_older_compiler(self):
        with tempfile.TemporaryDirectory() as tmp:
            # What <iostream> defines in every source before GCC 13.
            older = self.build(tmp, "older", "#include <ios>\nstatic std::ios_base::Init init;\n")
            plain = self.build(tmp, "plain", STATIC_WITH_DESTRUCTOR)
            self.assertTrue(elf_imports_symbol(older, ELF_STREAM_INIT_IMPORT))
            self.assertFalse(elf_imports_symbol(plain, ELF_STREAM_INIT_IMPORT))


class ReleaseTagTest(unittest.TestCase):
    def test_accepts_semver_and_positive_rebuild_counters(self):
        for tag in ("v0.1.0", "v1.20.3", "v0.1.0-2"):
            self.assertRegex(tag, TAG_PATTERN)

    def test_rejects_unprefixed_zero_and_padded_counters(self):
        for tag in ("0.1.0", "v0.1", "v0.1.0-0", "v0.1.0-01", "latest"):
            self.assertNotRegex(tag, TAG_PATTERN)


class TargetsTest(unittest.TestCase):
    def test_native_hosts_declare_their_cpu(self):
        for target in TARGETS.values():
            if target.os in ("linux", "windows"):
                self.assertTrue(target.host_arch, target.name)

    def test_metal_targets_must_configure_the_metal_guard(self):
        apple = TARGETS["ios-arm64"]
        definitions = {"SD_DART_METAL=1", "SD_DART_METAL_PRECOMPILED=1", "SD_DART_GPU_BACKEND=1", "GGML_SHARED"}
        self.assertEqual([], wrapper_definition_problems(apple, definitions))
        for required in ("SD_DART_METAL=1", "SD_DART_METAL_PRECOMPILED=1"):
            for wrong in (set(), {required.replace("=1", "=0")}):
                self.assertEqual([f"ios-arm64 configured stable-diffusion without {required}"],
                                 wrapper_definition_problems(apple, definitions - {required} | wrong))

    def test_other_targets_must_leave_it_off(self):
        self.assertEqual([], wrapper_definition_problems(
            TARGETS["linux-x64-vulkan"], {"SD_DART_METAL=0", "SD_DART_GPU_BACKEND=1"}))
        self.assertEqual([], wrapper_definition_problems(
            TARGETS["android-arm64"], {"SD_DART_METAL=0", "SD_DART_GPU_BACKEND=0"}))
        self.assertEqual(["windows-x64 configured stable-diffusion without SD_DART_METAL=0"],
                         wrapper_definition_problems(
                             TARGETS["windows-x64"], {"SD_DART_METAL=1", "SD_DART_GPU_BACKEND=0"}))


class AppleXcframeworkTest(unittest.TestCase):
    def test_every_apple_target_lands_in_one_slice(self):
        packaged = [t for s in apple_xcframework.SLICES for t in s.targets]
        apple = [t.name for t in TARGETS.values() if t.os in ("ios", "macos")]
        self.assertCountEqual(packaged, apple)

    def test_module_map_exposes_every_shipped_header(self):
        module_map = apple_xcframework.module_map()
        for header in HEADERS:
            self.assertIn(f'header "{header.name}"', module_map)

    def test_bundle_version_drops_the_rebuild_counter(self):
        self.assertEqual(apple_xcframework.bundle_version("v0.2.0"), "0.2.0")
        self.assertEqual(apple_xcframework.bundle_version("v0.2.0-3"), "0.2.0")

    def test_info_plist_names_the_framework_and_its_minimum_os(self):
        ios, simulator, macos = apple_xcframework.SLICES
        plist = apple_xcframework.info_plist(ios, "0.2.0", "16.4")
        self.assertEqual(plist["CFBundleExecutable"], "stable_diffusion")
        self.assertEqual(plist["CFBundlePackageType"], "FMWK")
        self.assertEqual(plist["MinimumOSVersion"], "16.4")
        self.assertEqual(plist["CFBundleSupportedPlatforms"], ["iPhoneOS"])
        self.assertEqual(
            apple_xcframework.info_plist(simulator, "0.2.0", "16.4")
            ["CFBundleSupportedPlatforms"],
            ["iPhoneSimulator"],
        )
        macos_plist = apple_xcframework.info_plist(macos, "0.2.0", "13.3")
        self.assertEqual(macos_plist["LSMinimumSystemVersion"], "13.3")
        self.assertNotIn("MinimumOSVersion", macos_plist)

    def test_framework_binaries_use_rpath_install_names(self):
        ios, _, macos = apple_xcframework.SLICES
        self.assertEqual(ios.install_name,
                         "@rpath/stable_diffusion.framework/stable_diffusion")
        self.assertEqual(macos.install_name,
                         "@rpath/stable_diffusion.framework/Versions/A/stable_diffusion")


class BuildMetadataTest(unittest.TestCase):
    def test_linux_build_info_keeps_its_existing_fields(self):
        import build

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = TARGETS["linux-x64"]
            work = root / "build" / target.name
            work.mkdir(parents=True)
            (work / "sd_native_applied_patches.txt").write_text("")
            library = work / target.library
            library.write_bytes(b"unchanged runtime bytes")
            with patch.multiple(build, BUILD_ROOT=root / "build", BIN_ROOT=root / "bin", HEADERS=[]), \
                 patch.object(build, "configure_args", return_value=[]), patch.object(build, "run"), \
                 patch.object(build, "check_wrapper_definitions"), \
                 patch.object(build, "strip", side_effect=lambda _, src, dst: shutil.copyfile(src, dst)):
                output = build.build(target, 1)
            self.assertEqual(set(json.loads((output / "build-info.json").read_text())), {
                "target", "os", "library", "accelerators", "upstream",
                "patchApplication", "cmakeArgs", "exportedSymbols",
            })

if __name__ == "__main__":
    unittest.main()
