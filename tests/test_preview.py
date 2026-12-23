"""Exercise preview recording and check the RGB allowlist against upstream."""

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import test_progress


ROOT = test_progress.REPO_ROOT
UPSTREAM = ROOT / "third_party/stable-diffusion.cpp"
SOURCES = [ROOT / path for path in (
    "src/sd_dart_preview.cpp", "src/sd_dart_wrapper.cpp",
    "tests/native/preview_test.cpp",
)]


def upstream_reference():
    """Compile the actual projection predicates over the upstream model metadata."""
    preview = (UPSTREAM / "src/dgl/ops/preview.cpp").read_text()
    branches = preview.split("if (channels == 128)", 1)[1].split("uint32_t frames", 1)[0]
    branches = "if (channels == 128)" + branches.replace("return;", "return 0;")
    output_channels = re.search(r"uint32_t img_channels\s*=\s*([^;]+);", preview)[1]
    generation = (UPSTREAM / "src/api/generation.cpp").read_text()
    supports_image = generation.split("bool supports_generation(", 1)[1].split("\n    }", 1)[0]
    constants = (UPSTREAM / "src/runtime/denoiser.hpp").read_text()
    sem_channels = re.search(r"kSemChannels\s*=\s*(\d+)", constants)[1]
    total_channels = re.search(r"kTotalChannels\s*=\s*(\d+)", constants)[1]
    matrices = set(re.findall(r"latent_rgb_proj\s*=\s*(\w+_proj);", branches))
    coefficients = set(re.findall(r"=\s*(\w+_(?:bias|alpha_proj));", branches)) - {
        "latent_rgb_bias", "latent_alpha_bias",
    }
    declarations = "\n".join(f"float {matrix}[1][3] = {{}};" for matrix in sorted(matrices))
    for value in sorted(coefficients):
        suffix = "" if value.endswith("alpha_bias") else "[1]"
        declarations += f"\nfloat {value}{suffix} = {{}};"

    models = []
    for path in sorted((UPSTREAM / "src/model/integrations").glob("*.cpp")):
        family_first = len(models)
        for group in re.split(r"\bModelDefinition definition\b", path.read_text())[1:]:
            initializer, _, body = group.partition(";")
            fields = []
            if initializer.strip() == "= result.front()":
                fields = models[family_first].copy()
            elif initializer.strip():
                raise ValueError(f"Unknown upstream model initializer in {path.name}: {initializer}")
            for changes in re.split(r"result\.push_back\((?:std::move\()?definition\)?\);", body):
                assigned = re.findall(
                    r"definition\.(?:version|name|geometry(?:\.\w+)?|traits\.\w+)\s*=\s*[^;]+;",
                    changes,
                )
                if assigned:
                    fields += assigned
                    models.append(fields.copy())
    definitions = "\n".join(
        "{ ModelDefinition definition; " + " ".join(fields) +
        " assert(definition.name); models[definition.version] = definition; }"
        for fields in models
    )
    return f"""
#include "model_definition.h"
#include <cassert>
#include <cstdio>

ModelDefinition models[VERSION_COUNT];
const ModelTraits* find_model_traits(SDVersion version) {{ return &models[version].traits; }}

#define LOG_WARN(...)
{declarations}
int channels_out(const ModelDefinition& definition) {{
    const auto version = definition.version;
    const int channels = sd_version_is_sefi_image(version) ? {total_channels} - {sem_channels}
                                                           : definition.geometry.latent_channels;
    int patch_sz = 1;
    const float (*latent_rgb_proj)[3] = nullptr;
    float* latent_rgb_bias = nullptr;
    const float* latent_alpha_proj = nullptr;
    float latent_alpha_bias = 1.f;
    {branches}
    return {output_channels};
}}

bool supports_generation({supports_image}
}}

int main() {{
    {definitions}
    for (const auto& model : models) {{
        assert(model.name);
        std::printf("%d %d %d %s\\n", channels_out(model), model.geometry.latent_channels,
                    supports_generation(model, false), model.name);
    }}
}}
"""


@unittest.skipIf(sys.platform == "win32", "uses a GCC or Clang command line")
class PreviewTest(unittest.TestCase):
    require = test_progress.ProgressTest.require
    setUp = test_progress.ProgressTest.setUp
    supports = test_progress.ProgressTest.supports

    def build_and_run(self, *flags):
        with tempfile.TemporaryDirectory(prefix="sd-preview-test-") as directory:
            binary = Path(directory) / "preview_test"
            subprocess.run(test_progress.compile_command(binary, SOURCES, "-DSD_DART_PREVIEW_TEST", *flags), check=True)
            for arguments in ([], *[["exit"]] * 5):
                subprocess.run([str(binary), *arguments], check=True, timeout=30,
                               env={**os.environ, "TSAN_OPTIONS": "halt_on_error=1"})

    def test_recording_and_exit(self):
        self.build_and_run()

    def test_thread_sanitizer(self):
        self.check_sanitizer("-fsanitize=thread")

    def test_address_sanitizer(self):
        self.check_sanitizer("-fsanitize=address")

    def check_sanitizer(self, flag):
        self.require(self.supports(flag), f"{test_progress.COMPILER} cannot build or run {flag} binaries")
        self.build_and_run(flag)

    def test_projection_table(self):
        with tempfile.TemporaryDirectory(prefix="sd-projection-reference-") as directory:
            source = Path(directory) / "reference.cpp"
            reference = Path(directory) / "reference"
            source.write_text(upstream_reference())
            subprocess.run(test_progress.compile_command(
                reference, [source], f"-I{UPSTREAM / 'src'}", f"-I{UPSTREAM / 'ggml/include'}",
            ), check=True)
            rows = [line.split(" ", 3) for line in subprocess.check_output(
                [str(reference)], text=True,
            ).splitlines()]
        self.assertEqual({"Qwen Image 2.1"}, {name for channels, _, _, name in rows if channels == "4"})
        # Image Layered is marked as an image model, but samples rank-5
        # latents with a separate layer axis that preview_image emits as frames.
        generation = (UPSTREAM / "src/api/generation_image.cpp").read_text()
        layered = (UPSTREAM / "src/api/templates/image_layered.dgl").read_text()
        self.assertIn('request.fields["entry"]  = "image_layered"', generation)
        self.assertIn("layers, image_shape[2]", layered)
        expected = {name for channels, latent, image, name in rows
                    if channels == "3" and latent != "3" and image == "1"}
        expected.remove("Qwen Image Layered")
        wrapper = (ROOT / "src/sd_dart_preview.cpp").read_text()
        table = wrapper.split("kRgbModels[] = {", 1)[1].split("};", 1)[0]
        self.assertEqual(expected, set(re.findall(r'"([^"]+)"', table)))
