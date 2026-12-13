"""Model-free ABI and lifetime controls for the fixed 1236 refresh."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "third_party/stable-diffusion.cpp"
OLD_SD = "be486498eadc29dc3cd234d944c2180ed42b1415"


class UpstreamRefreshTest(unittest.TestCase):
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
