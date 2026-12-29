# Chroma1-HD on macOS Metal

The published `v0.5.0-6` macOS arm64 runtime generates text-to-image with
Chroma1-HD Q4_K_M. A C++ harness on the guarded wrapper API and a `sd-cli`
built at the same upstream revision produced identical RGB bytes on an Apple
M4 Max with 64 GiB RAM, macOS 27.2.1 (`26B131`), and Metal `MTL0`.
[Consumer qualification](https://github.com/leehack/llamadart/pull/3450).

## Runtime identity

| Input | Identity |
| --- | --- |
| [Published release](https://github.com/leehack/stable-diffusion-native/releases/tag/v0.5.0-6) owner commit | `5f9f33a56790e610eb123e8e83a0b5646dd77cfe` |
| stable-diffusion.cpp | `da52b0f2ccd6310d0466acc3add1402bdde4d3ed` (`master-1236-da52b0f`) |
| `stable-diffusion-native-runtime-macos-arm64-v0.5.0-6.tar.gz` SHA-256 | `c55befaa6a9d686b2b8660c0d59bd102ae230eebbb6dc28cfcb2b2dc96da9b0b` |
| Extracted `libstable-diffusion.dylib` SHA-256 | `d4ce9cd5c19578fb5d59e7c39cf6193af639427244b279f894020bd74fdf6c0e` |
| Extracted dylib Mach-O UUID | `4427D72A-FE4B-384A-AF4F-470083145457` |
| Locally linked arm64 `sd-cli` SHA-256 | `d9b831891173f403306e5e046896bc428198a0c3c57cda80a822be45c613d380` |

`DYLD_PRINT_LIBRARIES=1` showed `sd-cli` loading a byte-identical copy of the
extracted dylib. The CLI only parses arguments and writes PNGs; it is not a
release file.

## Recipe

| Role | File | SHA-256 |
| --- | --- | --- |
| Diffusion model | `Chroma1-HD-Q4_K_M.gguf` | `086f561e371d442b82b2c3689149da75046754c62a35293932cda397fc2bf9d2` |
| T5-XXL | `t5-v1_1-xxl-encoder-Q4_K_M.gguf` | `6be2b0b7e2de7cf2919340c88cb802a103a997ce46c53131cec91958c1db1af4` |
| VAE | FLUX.1 `ae.safetensors` | `afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38` |

Model revisions are in the
[consumer recipe](https://github.com/leehack/llamadart/blob/8383b143ca1a38264685f80304be51adecdd6a9e/doc/image_chroma.md#runtime-and-weights).

Both paths ran 512x512, 20 steps, `txt_cfg` 4.0, seed 42 and two threads with
the default sampler, scheduler and flow shift.

- Prompt: `a red fox sitting in autumn leaves, sunlit forest, sharp photograph`
- Negative prompt: `low quality, blurry, deformed, watermark, text artifacts`

The harness also set `backend=MTL0`, `eager_load=true`, `batched_cfg=false`
and `auto_fit=true`, and called `sd_dart_ctx_create_v2`,
`sd_dart_generate_image_v2`, `sd_dart_cancel_generation` and
`sd_dart_exit_free`.

## Results

The RGB SHA-256 of every completed image, from the harness and `sd-cli`, was
`9a5bfbd482502537614b8e8505b7b8d2b01693e4de3b113b3afa429a70b72b3f`.

| Harness step | Result | Time |
| --- | --- | ---: |
| Load | `Chroma` | 41.534 s |
| First image | matches `sd-cli` | 97.322 s |
| Same-seed repeat | byte-identical | 103.906 s |
| Cancel at sampling step 2 | `SD_STATUS_CANCELLED`, no result | 16.278 s |
| Image after cancellation | byte-identical | 108.738 s |
| Free and exit | no tracked objects, exit 0 | |

Peak memory footprint was 8,974,441,648 bytes (8.36 GiB) and maximum resident
set size 8,791,752,704 bytes (8.19 GiB), from `/usr/bin/time -l` over the
whole harness run. Timings are single observations; a later load in another
process took 29.198 s.

## Incompatible T5 width

With Flan-T5-Small (width 512,
`495fa51e204676f1a857a9fc13c4c89f3f5ba9f480b898cebca02add25e6d749`) as
`t5xxl_path`, the same runtime loads, then aborts during a one-step generation
at `GGML_ASSERT(ggml_can_mul_mat(a, b))` in `ggml.c:3378` (exit 134,
`SIGABRT`). llamadart at `8383b143ca1a38264685f80304be51adecdd6a9e` refuses
the same three files before native load with `LlamaModelException`, naming
width 512 and the required 4096.

This record covers text-to-image on macOS arm64 Metal with the listed weights.
Chroma1-Base, Flash and Radiance, other quantizations and decoders, other
backends and platforms, and image editing are unqualified here.
