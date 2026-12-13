"""Model-free ABI and version-selection controls for the fixed 1236 refresh.

Historical allocator backports remain executable controls. These checks prove
source selection and layouts, never iOS footprint or retirement.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "third_party/stable-diffusion.cpp"
GGML = UPSTREAM / "ggml"
OLD_SD = "be486498eadc29dc3cd234d944c2180ed42b1415"
OLD_GGML = "a5915eb0e47adef21c3f25b889a008925ea838c2"
PREVIOUS_GGML = "eeda9ec48fc84a3df0bb9dcc19ae9053075a2539"
NEW_GGML = "5db9ef67837ac4595b7d1470ef8070bf6c69b0f3"
FILES = ("src/ggml.c", "src/ggml-metal/ggml-metal-device.m")


class UpstreamRefreshTest(unittest.TestCase):
    def selection(self, revision, source):
        script = source / "select.cmake"
        script.write_text(f'include("{ROOT}/cmake/AppleAllocatorSelection.cmake")\n'
                          f'sd_native_apple_allocator_selection("{revision}" "{source}" result)\n'
                          'message(STATUS "SELECTED=${result}")\n')
        return subprocess.run(["cmake", "-P", str(script)], capture_output=True, text=True)

    def test_allocator_selection_is_explicit_and_rejects_changed_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            for name in FILES:
                dest = source / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(GGML / name, dest)
            for revision, expected in ((OLD_GGML, "backport"),
                                       (PREVIOUS_GGML, "upstream-experimental"),
                                       (NEW_GGML, "upstream-experimental")):
                result = self.selection(revision, source)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertIn("SELECTED=" + expected, result.stdout)
            self.assertNotEqual(0, self.selection("unreviewed", source).returncode)
            for name in FILES:
                path = source / name
                path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
            self.assertEqual(0, self.selection(NEW_GGML, source).returncode,
                             "Windows CRLF checkout must select the same reviewed sources")
            for name in FILES:
                path = source / name
                path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
            for name in FILES:
                path = source / name
                original = path.read_bytes()
                # Removing the actual deallocation must close admission, even
                # when the git revision still claims the reviewed candidate.
                self.assertIn(b"vm_deallocate", original)
                path.write_bytes(original.replace(b"vm_deallocate((vm_map_t)", b"free((vm_map_t)", 1))
                self.assertNotEqual(0, self.selection(NEW_GGML, source).returncode)
                path.write_bytes(original)

    def test_historical_allocator_backports_preserve_original_negative_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            patch_env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(source.resolve().parent)}
            for name, patch in zip(FILES, ("ggml_apple_vm_allocate.patch", "ggml_metal_apple_vm_allocate.patch")):
                old = subprocess.check_output(["git", "-C", str(GGML), "show", f"{OLD_GGML}:{name}"])
                path = source / "ggml" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(old)
                self.assertIn(b"TARGET_OS_OSX", old)
                subprocess.run(["git", "apply", str(ROOT / "patches" / patch)], cwd=source,
                               env=patch_env, check=True)
                patched = path.read_bytes()
                self.assertNotEqual(old, patched)
                if name.endswith("ggml.c"):
                    self.assertEqual(2, patched.count(b"#elif defined(__APPLE__) && !defined(GGML_TSAN_ENABLED)"))
                    self.assertIn(b"vm_deallocate((vm_map_t)mach_task_self(), (vm_address_t)ptr, size)", patched)
                else:
                    begin = patched.index(b"static void * ggml_metal_host_malloc")
                    alloc = patched[begin:patched.index(b"\n}", begin)]
                    self.assertNotIn(b"posix_memalign", alloc)
                    self.assertIn(b"if (buf->is_shared && buf->owned) {\n        vm_deallocate", patched)
                # A per-carry omission really restores the old source. This is
                # a source negative control, not a substitute for original iOS.
                subprocess.run(["git", "apply", "-R", str(ROOT / "patches" / patch)], cwd=source,
                               env=patch_env, check=True)
                self.assertEqual(old, path.read_bytes())

    @unittest.skipUnless(shutil.which("c++"), "requires C++ compiler")
    def test_intrinsic_decoder_registration_is_cleared_on_context_free(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            api = work / "src/api/api.cpp"
            api.parent.mkdir(parents=True)
            shutil.copyfile(UPSTREAM / "src/api/api.cpp", api)
            subprocess.run(["git", "apply", "--include=src/api/api.cpp",
                            str(ROOT / "patches/intrinsic_tiny_decoder_policy.patch")],
                           cwd=work, env={**os.environ, "GIT_CEILING_DIRECTORIES": str(work.resolve().parent)},
                           check=True)
            patched = api.read_text()
            start = patched.index("void sd_dart_set_intrinsic_tiny_required(")
            end = patched.index("sd_dgl_ctx_t* sd_ctx_get_dgl_ctx(", start)
            cleanup = patched[start:end]

            def run(body):
                source = work / "cleanup.cpp"
                source.write_text(
                    '#include "sd_dart_internal.h"\n'
                    'struct sd_ctx_t {\n'
                    '    struct Engine { void* address; void* get() const { return address; } };\n'
                    '    Engine engine;\n'
                    '};\n'
                    + body
                    + 'int main() {\n'
                    '    int engine;\n'
                    '    auto* guarded = new sd_ctx_t{{&engine}};\n'
                    '    sd_dart_ctx_require_intrinsic_tiny_impl(guarded);\n'
                    '    if (!sd_dart_intrinsic_tiny_required(&engine)) return 2;\n'
                    '    sd_ctx_free(guarded);\n'
                    '    auto* next = new sd_ctx_t{{&engine}};\n'
                    '    const bool restricted = sd_dart_intrinsic_tiny_required(next->engine.get());\n'
                    '    sd_ctx_free(next);\n'
                    '    return restricted ? 1 : 0;\n'
                    '}\n'
                )
                binary = work / "cleanup"
                subprocess.run(["c++", "-std=c++17", "-pthread", f"-I{ROOT / 'src'}",
                                f"-I{UPSTREAM / 'include'}", str(source),
                                str(ROOT / "src/sd_dart_decoder_policy.cpp"), "-o", str(binary)], check=True)
                return subprocess.run([str(binary)], check=False).returncode

            self.assertEqual(0, run(cleanup))
            # Force address reuse without relying on the host malloc zone.
            without_clear = cleanup.replace(
                "    if (context)\n        sd_dart_set_intrinsic_tiny_required(context->engine.get(), false);\n",
                "",
            )
            self.assertNotEqual(cleanup, without_clear)
            self.assertEqual(1, run(without_clear))

    @unittest.skipUnless(shutil.which("c++"), "requires C++ compiler")
    def test_old_layout_and_candidate_opaque_api(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            old = subprocess.check_output(["git", "-C", str(UPSTREAM), "show",
                                          f"{OLD_SD}:include/stable-diffusion.h"])
            (work / "old.h").write_bytes(old)
            source = work / "layout.cpp"
            source.write_text(
                '#include "old.h"\n'
                'static_assert(sizeof(sd_ctx_params_t) == 336);\n'
                'static_assert(sizeof(sd_img_gen_params_t) == 552);\n'
                'static_assert(sizeof(sd_vid_gen_params_t) == 592);\n'
            )
            subprocess.run(["c++", "-std=c++17", "-fsyntax-only", str(source)], check=True)
            source.write_text(
                '#include "sd_dart_wrapper.h"\n'
                '#include <type_traits>\n'
                'static_assert(std::is_same_v<sd_ctx_opt_t, sd_opt_t>);\n'
                'static_assert(std::is_same_v<decltype(&sd_ctx_create), '
                'sd_status_t (*)(const sd_ctx_opt_t*, sd_ctx_t**)>);\n'
                'static_assert(std::is_same_v<decltype(&sd_dart_generate_image_v2), '
                'sd_status_t (*)(sd_ctx_t*, const sd_img_gen_opt_t*, sd_result_t**)>);\n'
            )
            subprocess.run(["c++", "-std=c++17", "-fsyntax-only", f"-I{UPSTREAM / 'include'}",
                            f"-I{ROOT / 'src'}", str(source)], check=True)
            source.write_text('#include "stable-diffusion.h"\nstatic_assert(sizeof(sd_ctx_params_t) == 336);\n')
            old_against_candidate = subprocess.run(["c++", "-std=c++17", "-fsyntax-only",
                                                    f"-I{UPSTREAM / 'include'}", str(source)],
                                                   capture_output=True, text=True)
            self.assertNotEqual(0, old_against_candidate.returncode)
            self.assertIn("sd_ctx_params_t", old_against_candidate.stderr)
