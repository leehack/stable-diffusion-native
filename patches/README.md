# Carried upstream patches

Owner-carried changes the pinned stable-diffusion.cpp public C API cannot provide.
`CMakeLists.txt` applies each patch to build-tree copies of the upstream
sources it names and compiles the copies, so the submodule stays pristine.
Configuring fails when a patch no longer applies or changes nothing; then drop
or rebase it. A shader patch gets its own run of ggml's Vulkan shader
generator on the patched copy, which replaces upstream's rule for that shader. Build info and the release manifest list the patches next to the
upstream commit.

Every patch needs a regression test that fails against the unpatched pin.
An upstream bug fix must link an upstream issue or pull request that defines
its retirement. A versioned owner-only context contract may instead link the
canonical consumer requirement when upstream's public C API cannot enforce
it. Keep those patches to the minimum insertion points, exercise causal
controls against real refresh/execution paths, and retire them when upstream
exposes an equivalent contract. Consumer requirements are not upstream bug
reports.

| Patch | Sources | Fixes | Test |
| --- | --- | --- | --- |
| `torch_zip_entry_lookup.patch` | `src/model_io/torch_zip_io.cpp` | Cache archive-order storage lookups so PyTorch ZIP metadata opens at most twice the archive entry count; preserve first-match names, indices and tensor bounds ([owner #24](https://github.com/leehack/stable-diffusion-native/issues/24)). **Patch-specific maintainer exception:** the upstream report is retained locally at the maintainer's request; [owner #24](https://github.com/leehack/stable-diffusion-native/issues/24) tracks retirement until an upstream report is authorized. Retire when upstream provides equivalent bounded lookup behavior. | `tests/test_torch_zip_lookup.py` |
| `pickle_line_span.patch` | `src/model_io/pickle_io.cpp` | A legacy PyTorch checkpoint above 2 GiB is rejected: the pickle scanner narrows the rest of the file to `int` before looking for a newline ([#23](https://github.com/leehack/stable-diffusion-native/issues/23)). | `tests/test_pickle_span.py` |
| `fp8_metal_f16_load.patch` | `src/model_manager.cpp`, `src/core/backend_fit.cpp` | An FP8 (E4M3 or E5M2) checkpoint aborts on Metal because ggml-metal claims FP8 `MUL_MAT` support without an FP8 kernel. Weights a Metal backend computes with load as F16, which holds every FP8 value ([#29](https://github.com/leehack/stable-diffusion-native/issues/29)). Auto-fit plans FP8 lookup tables at their F32 allocation size on every backend and reserves F16 for other FP8 weights when a Metal device is available ([#51](https://github.com/leehack/stable-diffusion-native/issues/51), [#57](https://github.com/leehack/stable-diffusion-native/issues/57)). FP8 LoRA tensors load as F16 on every backend to avoid a ggml-cpu crash ([#31](https://github.com/leehack/stable-diffusion-native/issues/31)). | `tests/test_fp8_runtime.py` |
| `lora_immediate_fallback.patch` | `src/pipeline/diffusion_engine.cpp` | Immediate LoRA merges crash the CPU on FP8 weights and abort on Metal when adding an F32 delta to F16 weights. Convolution weights always load as F16. Unsupported merges fall back to `at_runtime`, with a warning for an explicit `immediately` request ([#31](https://github.com/leehack/stable-diffusion-native/issues/31)). The probe covers the text encoder, diffusion model, and VAE. It checks the first device in a `&` list and every device in a diffusion or text-encoder layer split without a CPU device ([#33](https://github.com/leehack/stable-diffusion-native/issues/33)). CLIP vision, ControlNet, PhotoMaker/PuLID, and audio encoder runners are outside the probe. Their devices are known to be in use only once their runners are built. Probing earlier could initialize unused backends and disable merging in models that never load those runners. | `tests/test_fp8_runtime.py` |

| `intrinsic_tiny_decoder_policy.patch` | `src/stable-diffusion.cpp`, `src/pipeline/diffusion_engine.cpp` | Owner-only `sd_dart_new_sd_ctx_intrinsic_tiny_v1` context contract for [llamadart #1047](https://github.com/leehack/llamadart/issues/1047), not an upstream defect: automatic model refresh is valid upstream behavior. The public C API cannot preserve a decoder invariant, so minimal context creation/free and candidate/execution insertion points reject a full-VAE replacement before runner probes or decode. Real unchanged/refreshed SDXS and unrestricted reload controls exercise the boundary. Retire when upstream exposes an equivalent persistent decoder policy. | `tests/test_decoder_policy_runtime.py` |
| `ggml_apple_vm_allocate.patch`, `ggml_metal_apple_vm_allocate.patch` | `ggml/src/ggml.c`, `ggml/src/ggml-metal/ggml-metal-device.m` | On iOS, ggml's CPU and Metal host buffers come from `posix_memalign`/`free`, and libmalloc keeps the freed pages in the app's memory footprint, so an unloaded model still counts toward the jetsam limit ([llamadart #2004](https://github.com/leehack/llamadart/issues/2004)). Every Apple platform now uses `vm_allocate`/`vm_deallocate`, as macOS already did. A backport of llama.cpp `ea24b952c` ([ggml-org/llama.cpp#31437](https://github.com/ggml-org/llama.cpp/pull/31437)); retire when the pinned ggml includes it. Two patches because the files belong to the `ggml-base` and `ggml-metal` targets. | `tools/validate_artifacts.py` (an iOS library must not import `_posix_memalign`), `tests/test_tools.py` |
| `ggml_metal_embedded_metallib.patch` | `ggml/src/ggml-metal/ggml-metal-device.m` | Load the linked Metal libraries from the dylib, avoiding startup shader compilation. Fall back to the embedded source on older OSes, a rejected library or a missing BF16 kernel ([owner #8](https://github.com/leehack/stable-diffusion-native/issues/8)). Retire when upstream can embed and load precompiled BF16 kernels with the source fallback. | `tests/test_metal_metallib.py` |
| `ggml_vulkan_fp16_zero.patch` | `ggml/src/ggml-vulkan/vulkan-shaders/tri.comp`, `ggml/src/ggml-vulkan/vulkan-shaders/diag.comp` | glslang before 16.7.0 miscompiles `D_TYPE(0)` with `D_TYPE=float16_t`, so the `tri_f16` and `diag_f16` shaders store NaN or garbage instead of zero, depending only on the source path given to glslc ([#61](https://github.com/leehack/stable-diffusion-native/issues/61)). Writes `D_TYPE(0.0)`. A backport of llama.cpp `ecafc67` ([ggml-org/llama.cpp#32379](https://github.com/ggml-org/llama.cpp/pull/32379)); retire when the pinned ggml includes it. | `tests/test_vulkan_fp16_zero.py` |

| `loader_scratch_vm_allocate.patch` | `src/model_loader.cpp` | On iOS 18 the loader's per-thread read, convert and zip scratch vectors and `convert_tensor`'s buffer leave about 240 MiB in libmalloc's cache after an unload, which still counts toward the jetsam limit ([llamadart #2004](https://github.com/leehack/llamadart/issues/2004)). On Apple they come from `vm_allocate`/`vm_deallocate`; other platforms keep `std::vector`. **Patch-specific maintainer exception:** no upstream report is filed; [owner #45](https://github.com/leehack/stable-diffusion-native/issues/45) tracks retirement until one is authorized. Retire when upstream's loader no longer takes tensor-sized scratch from the heap on Apple. | `tests/test_loader_scratch_runtime.py` |

| `lora_required_v1.patch` | `src/model_manager.cpp`, `src/pipeline/diffusion_engine.cpp`, `src/stable-diffusion.cpp` | Owner-only `sd_dart_generate_image_required_loras_v1` contract for [llamadart #1223](https://github.com/leehack/llamadart/issues/1223), not an upstream defect: upstream skips a LoRA it cannot use with a warning, and its public `sd_lora_t` has no `required` field. The caller's LoRAs are marked required (upstream's internal flag, set until now only by conversion and PhotoMaker), a register failure names the path, a runtime LoRA with no tensor for any component fails before sampling, and a generation whose LoRA changed no weight in either apply mode fails after it. Applied immediately, the caller's LoRAs are required only to register: upstream fails a required LoRA that does not load in the middle of a component's compute, where the conditioner then aborts. Immediate counts belong to the LoRA epoch; upstream starts one when a LoRA file changes, and `ModelManager::set_loader()` also starts one when a model file is replaced in place while LoRAs are set, so its LoRAs are merged and counted again. Retire when upstream's C API can require a LoRA. | `tests/test_lora_required_runtime.py` |

Patches touching the same source compose in declaration order. Each next
patch applies to the preceding build-tree copy; the submodule stays pristine.

## Master-1104 candidate selection

The seven non-ggml patches above remain applied. LoRA and tiny-decoder insertion
contexts are rebased without dropping candidate packed-INT4 checks or owner
policy checks. E4M3 Metal rejection in ggml is only partial FP8 overlap:
E5M2, all-backend FP8 LoRA, effective-F16 fit and runtime value/layout controls
remain required. No runtime contract is removed based on the source assertion.

`cmake/AppleAllocatorSelection.cmake` explicitly selects the two ggml
backports for `a5915eb0`, or reviewed upstream sources for exact `eeda9ec4`.
The latter also verifies both source-file SHA256 values and is an unqualified
retirement experiment, not a declaration that either carry is obsolete.
Unknown revisions or changed source bytes fail closed. Both patch files and
old-source application/reversal controls remain; Apple/TSAN and Metal
shared/owned semantics stay intact. No duplicate or no-op patch is applied.

`upstream.patches` in manifests/build info remains the retained inventory;
per-target `patchApplication.applied` and `appleAllocatorSource` in build info
record actual compilation selection. See the
[1104 qualification plan](../docs/upstream_1104_qualification.md) for original
triggers, per-carry decisions and the missing iOS retirement matrix.
