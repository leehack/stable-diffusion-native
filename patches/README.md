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
| `fp8_metal_f16_load.patch` | `src/model_manager.cpp` | Promote FP8 weights used by Metal and FP8 adapter tensors on every backend to F16. This keeps E5M2 and non-BF16 Metal on supported kernels and avoids direct CPU FP8 adapter matmuls. The run plan counts registered tensor bytes. [Owner #29](https://github.com/leehack/stable-diffusion-native/issues/29), [#31](https://github.com/leehack/stable-diffusion-native/issues/31). | `tests/test_fp8_runtime.py` |
| `lora_merge_fp8_refusal.patch` | `src/dgl/models/{lora.cpp,lora.h,model_runtime.cpp}` | Refuse explicit merges where the runtime cannot write back to FP8. Retire when upstream validates explicit FP8 merges. [Owner #31](https://github.com/leehack/stable-diffusion-native/issues/31). | `tests/test_fp8_runtime.py` |
| `intrinsic_tiny_decoder_policy.patch` | `src/api/{api.cpp,generation.cpp}` | Validate the intrinsic SDXS decoder policy before component preparation, including source refresh and option replacement. Retire when the upstream C API exposes a persistent decoder policy. [Consumer #1047](https://github.com/leehack/llamadart/issues/1047). | `tests/test_decoder_policy_runtime.py` |
| `ggml_metal_embedded_metallib.patch` | `ggml/src/ggml-metal/ggml-metal-device.m` | Load the linked Metal libraries from the dylib, avoiding startup shader compilation. Fall back to the embedded source on older OSes, a rejected library or a missing BF16 kernel ([owner #8](https://github.com/leehack/stable-diffusion-native/issues/8)). Retire when upstream can embed and load precompiled BF16 kernels with the source fallback. | `tests/test_metal_metallib.py` |
| `ggml_vulkan_fp16_zero.patch` | `ggml/src/ggml-vulkan/vulkan-shaders/tri.comp`, `ggml/src/ggml-vulkan/vulkan-shaders/diag.comp` | glslang before 16.7.0 miscompiles `D_TYPE(0)` with `D_TYPE=float16_t`, so the `tri_f16` and `diag_f16` shaders store NaN or garbage instead of zero, depending only on the source path given to glslc ([#61](https://github.com/leehack/stable-diffusion-native/issues/61)). Writes `D_TYPE(0.0)`. A backport of llama.cpp `ecafc67` ([ggml-org/llama.cpp#32379](https://github.com/ggml-org/llama.cpp/pull/32379)); retire when the pinned ggml includes it. | `tests/test_vulkan_fp16_zero.py` |
| `ctx_prepare_components_v2.patch` | `src/api/generation_program.cpp` | Prepare components using the same load statements and cache as image generation, before the guarded create returns. On Linux, report the admitted generation’s backend settings and try cancellation without waiting on its mutex. Retire when the upstream C API can prepare a context. [Owner #20](https://github.com/leehack/stable-diffusion-native/issues/20). | `tests/test_context_create_runtime.py` |
| `upscaler_wrapper_hooks_v1.patch` | `src/api/upscaler.cpp` | Give the guarded wrapper cooperative upscaler cancellation and metadata for the model selected by each run. Retire when upstream's C API provides both. [Consumer #1069](https://github.com/leehack/llamadart/issues/1069). On Linux, classify immutable backend settings and try cancellation without waiting on the upscaler mutex. | `tests/test_upscaler_wrapper.py`, `tests/test_exit_teardown_runtime.py` |
| `mosr_layer_validation.patch` | `src/model/upscaler/mosr.hpp` | Reject empty feature or depthwise widths and kernels that cannot preserve tile dimensions with symmetric padding. The weight loader checks the remaining layer extents against the graph. [Owner #96](https://github.com/leehack/stable-diffusion-native/issues/96) tracks retirement when upstream enforces equivalent checks at load and refresh. | `tests/test_upscaler_wrapper.py` |
| `upscaler_detection_bounds.patch` | `src/model/upscaler/{mosr.hpp,esrgan.hpp,scale.cpp}` | Refuse MoSR and ESRGAN files with more than 128 blocks, and MoSR widths or kernels above 4096, before graph construction. A larger value aborts ggml on its parameter pool or on a tensor's element count. [Owner #97](https://github.com/leehack/stable-diffusion-native/issues/97) tracks retirement pending the owner's upstream report. | `tests/test_upscaler_wrapper.py` |
| `ays_model_family.patch` | `src/dgl/bindings/components.cpp` | Return `SD_STATUS_UNSUPPORTED` before sampling when AYS has no reference schedule for the active model, including after checkpoint refresh. [Owner #83](https://github.com/leehack/stable-diffusion-native/issues/83) tracks retirement pending the owner's upstream report. | `tests/test_ays_scheduler_runtime.py` |
| `sdxl_diffusers_text_encoder_names.patch` | `src/name_conversion.cpp` | Normalize `te.1.`, `te.2.` and `text_encoder.2.` for the second SDXL text encoder. The overlapping `text_encoder.` and `text_encoder.2.` fallback prefixes depend on unordered map iteration order, which differs between standard libraries. Backport of Reza Mokhtari's [upstream #2681](https://github.com/leejet/stable-diffusion.cpp/pull/2681) (`a23ce379`); retire when the pin includes that commit. | `tests/test_sdxl_diffusers_names.py` |
| `sdxl_openclip_text_projection.patch` | `src/{model_loader.cpp,model_loader_files.cpp,convert.cpp}` | Transpose OpenCLIP text projection weights for canonical loads and exports. [Owner #90](https://github.com/leehack/stable-diffusion-native/issues/90) tracks retirement pending the owner's upstream report. | `tests/test_sdxl_text_projection_runtime.py` |
| `diffusers_fp16_variant.patch` | `src/model_loader.cpp` | Load unsharded `.fp16.safetensors` weights per Diffusers component when the canonical directory entry is absent. Remove unused FP16 variants from model directories. A leftover variant can change which weights load, and a broken variant can fail a directory that previously loaded. Track the absent canonical path so refresh re-evaluates precedence if it appears. Owner-side support for [llamadart #1219](https://github.com/leehack/llamadart/issues/1219). Retire when upstream provides equivalent selection and refresh behavior. | `tests/test_diffusers_fp16_variant.py` |
| `compvis_timestep_clamp.patch` | `src/runtime/denoiser.hpp` | Clamp the timestep to the sigma table bounds before taking floor and ceiling indices. Backport of crschm's [upstream #2705](https://github.com/leejet/stable-diffusion.cpp/pull/2705) (`d38b39e9`); retire when the pin includes that commit. | `tests/test_compvis_timestep_clamp.py` |
| `one_step_schedulers.patch` | `src/runtime/denoiser.hpp` | Keep one-step Karras and Exponential schedules finite and use the first table sigma for one-step GITS. Backport of [upstream #2723](https://github.com/leejet/stable-diffusion.cpp/pull/2723) (`43fe44146d191a0d114f807792c3ac3733047788`). Retire at the first pin to an upstream release containing that commit. Above 2²⁴ steps, Exponential can differ because it converts the step count to float before subtracting one. | `tests/test_one_step_schedulers.py` |
| `gguf_tensor_info_bounds.patch` | `src/model_io/gguf_reader_ext.h`, `src/model_io/gguf_io.cpp` | Reject a GGUF tensor whose name length or dimension count exceeds the bytes left in the file before allocating for it. Without this a 32-byte file can allocate gigabytes. `gguf_io.cpp` changes only its include: a bare name finds the unpatched header beside it. [Owner #88](https://github.com/leehack/stable-diffusion-native/issues/88) tracks retirement pending the owner's upstream report. | `tests/test_gguf_tensor_info_bounds.py`, `tests/test_context_create_runtime.py` |
| `loader_scratch_vm_allocate.patch` | `src/model_loader.cpp` | On iOS 18 the loader's per-thread read, convert and zip scratch vectors and `convert_tensor`'s buffer leave about 240 MiB in libmalloc's cache after an unload, which still counts toward the jetsam limit ([llamadart #2004](https://github.com/leehack/llamadart/issues/2004)). On Apple they come from `vm_allocate`/`vm_deallocate`; other platforms keep `std::vector`. **Patch-specific maintainer exception:** no upstream report is filed; [owner #45](https://github.com/leehack/stable-diffusion-native/issues/45) tracks retirement until one is authorized. Retire when upstream's loader no longer takes tensor-sized scratch from the heap on Apple. | `tests/test_loader_scratch_runtime.py` |
| `lora_required_v2.patch` | Generation API, DGL model layer and LoRA adapter | Count applied tensors across cached variants and refuse required adapters that changed no compatible weight or were skipped as high-noise. Name refusals with the caller’s spelling. Retire when the upstream C API can require each adapter to apply. [Consumer #1223](https://github.com/leehack/llamadart/issues/1223). | `tests/test_lora_required_runtime.py` |
| `lora_variant_cache_bound.patch` | `src/api/{api.cpp,generation.cpp,generation.h}` | Bound idle image LoRA variants context-wide at request boundaries ([consumer #3427](https://github.com/leehack/llamadart/issues/3427)). Retire when an unpatched pin passes the scale, subset, repeat, model replacement and cancellation controls below on CPU and the Metal and Vulkan memory and parity checks. | `tests/test_lora_variant_cache_runtime.py` |
| `loader_worker_catch.patch` | `src/model_loader.cpp` | `ggml_backend_tensor_set` throws on a lost Vulkan device, and the loader calls it on its own threads, where nothing catches it: the process ends ([owner #105](https://github.com/leehack/stable-diffusion-native/issues/105)). The thread now logs the reason and fails the load. [Owner #105](https://github.com/leehack/stable-diffusion-native/issues/105) tracks retirement pending the owner's upstream report. Retire when upstream's loader threads catch. | `tests/test_loader_worker.py`, `tests/test_device_lost_runtime.py` |
| `vulkan_cleanup_device_lost.patch` (ggml-vulkan) | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | `ggml_backend_free` synchronizes, which throws on a lost device, and backends are freed from destructors: the process ends ([owner #105](https://github.com/leehack/stable-diffusion-native/issues/105)). The wait's device-lost error is logged and the backend is freed. [Owner #105](https://github.com/leehack/stable-diffusion-native/issues/105) tracks retirement pending the owner's upstream report. Retire when upstream's backend free cannot throw. | `tests/test_device_lost_runtime.py` |
| `ggml_ext_cleanup_device_lost.patch` (ggml-base) | `ggml/src/ggml-ext.cpp` | Releasing a graph plan synchronizes, so cleanup after a failed step throws again and `GGML_ASSERT(!session.executing_)` aborts. A device-lost error is logged and the plan is released; other errors still throw. [Owner #105](https://github.com/leehack/stable-diffusion-native/issues/105) tracks retirement pending the owner's upstream report. Retire when upstream's plan release cannot throw. | `tests/test_device_lost_runtime.py` |
| `weight_cleanup_device_lost.patch` | `src/weights/weight_transfer.cpp`, `src/weights/prefetch_job.cpp` | `~WeightTransfer` and `~UploadGroup` wait for uploads, which throws on a lost device and ends the process. The destructors log a device-lost error and finish; waits on result paths still throw. [Owner #105](https://github.com/leehack/stable-diffusion-native/issues/105) tracks retirement pending the owner's upstream report. Retire when upstream's destructors cannot throw. | `tests/test_device_lost_runtime.py` |
| `residency_cleanup_device_lost.patch` | `src/weights/residency.cpp` | Destroying a session evicts its weight copies, which saves merged LoRA weights to RAM and throws on a lost device: the process ends ([owner #105](https://github.com/leehack/stable-diffusion-native/issues/105)). The failed copy is logged, freed and not cached. The wait that drops a failed merge, reached from lease destructors, is contained the same way. [Owner #105](https://github.com/leehack/stable-diffusion-native/issues/105) tracks retirement pending the owner's upstream report. Retire when upstream's session cleanup cannot throw. | `tests/test_device_lost_runtime.py` |
| `auto_fit_disk_fallback.patch` | `src/dgl/run_plan.cpp` | On Apple, move automatic GPU components to disk in reverse priority order when the plan exceeds the combined GPU and RAM budgets. Disable model read-ahead for those plans so prefetched host weights do not overlap their Metal copies. Retire when upstream accounts for the process memory limit in Metal residency or provides equivalent disk placement with bounded read-ahead ([owner #81](https://github.com/leehack/stable-diffusion-native/issues/81)). | [Physical Metal qualification](../docs/apple_auto_fit_qualification.md) |
| `eval_callback_before_alloc.patch` | `src/core/{compute_workspace.cpp,execution_engine.cpp}` | Set the graph evaluation callback before the scheduler reserves or allocates each graph, so that ggml plans it the way it runs. Otherwise ggml fuses extension kernel nodes, gives their intermediate tensors no memory, and running node by node for the callback reads them: FLUX.2 klein crashes ([consumer #3457](https://github.com/leehack/llamadart/issues/3457)). A callback disables fusion for the graph and its memory estimate grows to match. Retire when an unpatched pin passes the test. | `tests/test_graph_eval_callback.py` |
| `flash_attention_split.patch` | `src/core/{compute_workspace.cpp,compute_workspace.h,ggml_extend.cpp,ggml_runner.cpp}` | On Vulkan, attend unmasked flash attention queries in pieces of at most 128 GFLOP and choose the evaluation callback per graph, so that one submission cannot run into the Windows watchdog ([consumer #3457](https://github.com/leehack/llamadart/issues/3457)). Masked attention stays one node and is not counted, so large masked graphs (Chroma with its default DiT mask) are unchanged and can still exceed the watchdog; tiled attention is counted but not split. Applies on top of `eval_callback_before_alloc.patch`. Retire when an unpatched pin bounds its flash attention submissions. | `tests/test_flash_attention_split.py` |

Patches touching the same source compose in declaration order. Each next
patch applies to the preceding build-tree copy; the submodule stays pristine.

Single-file SDXL checkpoints with OpenCLIP projection weights now generate
different images for the same seed. The loader uses the original key to
distinguish OpenCLIP from linear layouts. Older GGUF conversions that stored
OpenCLIP values under the canonical `*.transformer.text_model.text_projection`
name must be regenerated from a source with the original key. The canonical
name alone is ambiguous, so the loader assumes linear layout and logs that
assumption at verbose level.

## Master-1236 candidate selection

The generation API uses opaque options and loads components through DGL.
The preparation patch reuses those load statements. The required-LoRA patch
records applications in both merge and forward modes. Metal F16 merge uses
upstream's implementation. The older immediate fallback and static auto-fit
estimate have been removed. The Apple disk fallback uses the DGL planner's
component sizes and budgets.

Manifests record retained patches in `upstream.patches`. Per-target build
info records `patchApplication.applied`.

## Image LoRA cache (v0.5.0-6 wrapper rebuild)

A completed image request retains only its final LoRA variant for each
component. Repeating a completed request with the same adapter list, scales
and context model options reuses the merged weights. A change evicts older
idle variants before generation, and a plain image request evicts all idle
LoRA variants. Required adapters are verified before the final cleanup.
Failed and cancelled requests can leave variants until the next valid image
request or context disposal. That next request discards variants touched by
the failed or cancelled call, so retrying the same combination can rebuild
its merged weights. This policy covers image generation only.

Under a `max_vram` limit, unmerged base weights moved to RAM to make room for
a LoRA merge can stay there after returning to plain generation. This is
existing upstream behavior, does not grow with further requests, respects
`max_ram`, and is freed on disposal.

Upstream master still retains idle variants as of 2026-12-27. The consumer
issue tracks the required behavior until an upstream report is authorized.
