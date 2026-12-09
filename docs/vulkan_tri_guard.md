# Vulkan triangle and diagonal artifact guard

glslang before 16.7.0 compiles GGML's `D_TYPE(0)` (`float16_t(0)` with only
`GL_EXT_shader_16bit_storage`) from uninitialized bytes. As a result, `tri_f16`
and `diag_f16` can store NaN where they should store zero.
`patches/ggml_vulkan_fp16_zero.patch` writes `D_TYPE(0.0)` in `tri.comp` and
`diag.comp`. The build requires the patch and verifies the actual generated
and embedded bytes. A rejected build is not qualified by a passing retry or
by another target.

The Linux Vulkan releases from `v0.1.1` through `v0.4.0-2` shipped a latent
`0xffffc000` NaN in `diag_f16`. The pinned stable-diffusion.cpp did not call
`ggml_diag`. The shader patch fixed the embedded zero starting in `v0.4.0-3`.

`tools/vulkan_tri.py` admits the reviewed 6352-byte and 6388-byte layouts for
`tri_f16` and 4264-byte and 4268-byte layouts for `diag_f16`. Identification
normalizes only the float32 constant narrowed to half. Validation checks the
original bytes. It requires the four-mode switch for the triangle shader and
the equality branch for the diagonal shader. Both shaders must copy the
accepted input to output binding 1 and convert float32 positive zero to half
before storing it to binding 1 for rejected elements. NaN, finite nonzero,
negative zero, missing or ambiguous modules, changed layouts and a missing
output data path fail closed.

New builds capture the actual generated `tri_f16.spv` and `diag_f16.spv` in
`build-info.json` as `vulkanTriF16` and `vulkanDiagF16`. Each schema-1 record
contains the SHA-256 and hex bytes. Build, runtime validation and packaging
require each capture to match the unique module in the runtime.
Package verification and publication inspect the actual library inside every
Vulkan runtime archive again, independently of accelerator flags supplied by
that archive. Existing source, manifest, archive digest and target-inventory
checks remain in force. Runtime archives reject noncanonical names, normalized
or case-fold aliases, links and nonregular members before any byte selection.
Canonical directory entries remain supported, so ordinary extraction cannot
replace a validated library through another name.

For prepared artifacts missing either field, the verifier identifies and
proves the same unique known module directly in the archive's runtime bytes.
A present null, malformed or unsupported-schema field is rejected. The
legacy path supplies no invented build capture or owner commit. The trusted
prepared-run source and archive hashes remain unchanged.
It has the same module identity and positive-zero proof as new artifacts.

A compiler or upstream update that changes the layout needs a fresh independent
source/module review and negative controls before adding an identity. Do not
refresh fingerprints merely to make a failed candidate pass. A source/compiler
workaround can be carried only under `patches/README.md`, including its required
upstream retirement link.

`tests/test_vulkan_tri.py` covers module, flow, layout and metadata failures.
`tests/test_vulkan_tri_packaging.py` exercises the real build, artifact validator,
package writer and prepared replay entry points using deterministic compiled
fixtures. Heavy device and model qualification remains separate.
