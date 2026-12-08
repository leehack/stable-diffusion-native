"""`patches/ggml_vulkan_fp16_zero.patch` keeps glslang from miscompiling a zero.

With only `GL_EXT_shader_16bit_storage`, glslang before 16.7.0 builds
`float16_t(0)` from the integer constant's bytes without converting it, so
the stored half is whatever followed the integer in memory. The compile
check needs glslc; the source check runs everywhere.
"""
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / 'third_party/stable-diffusion.cpp'
SHADERS = Path('ggml/src/ggml-vulkan/vulkan-shaders')
PATCH = ROOT / 'patches/ggml_vulkan_fp16_zero.patch'
PATCHED = ('tri.comp', 'diag.comp')
INTEGER_CONSTRUCTOR = re.compile(r'\bD_TYPE\(\s*\d+\s*\)')
GLSLC = shutil.which('glslc')


def half_narrowed_constants(data: bytes) -> list[int]:
    """Bit patterns of the float32 constants a module converts to half."""
    words = struct.unpack(f'<{len(data) // 4}I', data)
    floats, constants, found, at = {}, {}, [], 5
    while at < len(words):
        count, op = words[at] >> 16, words[at] & 65535
        args = words[at + 1:at + count]
        if op == 22:
            floats[args[0]] = args[1]
        elif op == 43 and len(args) == 3:
            constants[args[1]] = (args[0], args[2])
        elif op == 115 and floats.get(args[0]) == 16 and args[2] in constants \
                and floats.get(constants[args[2]][0]) == 32:
            found.append(constants[args[2]][1])
        at += count
    return found


class VulkanFp16ZeroTest(unittest.TestCase):
    def setUp(self):
        if not (UPSTREAM / SHADERS / 'tri.comp').is_file():
            reason = 'third_party/stable-diffusion.cpp is not checked out'
            self.fail(reason) if os.environ.get('CI') else self.skipTest(reason)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / 'patched'
        shaders = self.root / SHADERS
        shaders.mkdir(parents=True)
        for source in (UPSTREAM / SHADERS).iterdir():
            if source.suffix == '.glsl' or source.name in PATCHED:
                (shaders / source.name).write_bytes(source.read_bytes().replace(b'\r\n', b'\n'))
        env = {**os.environ, 'GIT_CEILING_DIRECTORIES': str(self.root.parent)}
        subprocess.run(['git', 'apply', str(PATCH)], cwd=self.root, env=env, check=True)

    def test_patched_shaders_construct_the_zero_from_a_float(self):
        for name in PATCHED:
            with self.subTest(shader=name):
                self.assertRegex((UPSTREAM / SHADERS / name).read_text(), INTEGER_CONSTRUCTOR)
                patched = (self.root / SHADERS / name).read_text()
                self.assertNotRegex(patched, INTEGER_CONSTRUCTOR)
                self.assertIn('D_TYPE(0.0)', patched)

    @unittest.skipUnless(GLSLC, 'needs glslc')
    def test_patched_shaders_compile_to_a_positive_zero(self):
        for name in PATCHED:
            with self.subTest(shader=name):
                output = self.root / (name + '.spv')
                subprocess.run([GLSLC, '-fshader-stage=compute', '--target-env=vulkan1.2', '-O',
                                '-DA_TYPE=float16_t', '-DD_TYPE=float16_t',
                                str(self.root / SHADERS / name), '-o', str(output)], check=True)
                self.assertEqual(half_narrowed_constants(output.read_bytes()), [0])


if __name__ == '__main__':
    unittest.main()
