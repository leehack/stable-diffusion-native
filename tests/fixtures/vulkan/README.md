`tri_f16.spv` is the 6352-byte compiled positive-zero module from GGML
`a5915eb0e47adef21c3f25b889a008925ea838c2`, with `tri.comp`'s `D_TYPE(0)`
replaced by `D_TYPE(0.0)`. SHA-256:
`a8691344947943aa581022ecfc95953c02ea3247f85abd0d2f46a23ad49cbe0f`.

`diag_f16.spv` is the 4268-byte compiled positive-zero module from GGML
`eeda9ec48fc84a3df0bb9dcc19ae9053075a2539`, with `diag.comp`'s `D_TYPE(0)`
replaced by `D_TYPE(0.0)`. SHA-256:
`2e680920798acab13530bd294819aed8a090a8170d1a7a4e1e56efc6a5d3b2e0`.

Reproduce with shaderc/glslc using `-fshader-stage=compute
--target-env=vulkan1.2 -O -DA_TYPE=float16_t -DD_TYPE=float16_t`, including
GGML's `vulkan-shaders` directory. `tests/test_vulkan_fp16_zero.py` compiles the patched pinned source when
glslc is available. Deterministic mutations of the compiled fixtures replace
the rejected-branch float32 zero with NaN or nonzero, or remove its use. The
byte validator tests can run without a GPU or SDK.
