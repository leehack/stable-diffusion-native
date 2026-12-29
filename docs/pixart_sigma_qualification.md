# PixArt-Σ on macOS Metal

The published `v0.5.0-6` macOS arm64 runtime generates text-to-image with
PixArt-Σ XL-2 1024-MS on an Apple M4 Max with 64 GiB RAM, macOS 27.2.1, and
Metal `MTL0`. llamadart's `image-pixart` scenario and a direct C API run of the
published dylib produced identical RGB bytes for the same files and request.
[Consumer qualification](https://github.com/leehack/llamadart/pull/3460).

## Runtime identity

| Input | Identity |
| --- | --- |
| [Published release](https://github.com/leehack/stable-diffusion-native/releases/tag/v0.5.0-6) owner commit | `5f9f33a56790e610eb123e8e83a0b5646dd77cfe` |
| stable-diffusion.cpp | `da52b0f2ccd6310d0466acc3add1402bdde4d3ed` |
| `stable-diffusion-native-runtime-macos-arm64-v0.5.0-6.tar.gz` SHA-256 | `c55befaa6a9d686b2b8660c0d59bd102ae230eebbb6dc28cfcb2b2dc96da9b0b` |
| Extracted `libstable-diffusion.dylib` SHA-256 | `d4ce9cd5c19578fb5d59e7c39cf6193af639427244b279f894020bd74fdf6c0e` |

## Recipe

| Role | File | SHA-256 |
| --- | --- | --- |
| Diffusion model | `transformer/diffusion_pytorch_model.safetensors` (F32) | `2fa4dee9229c02b03163f57bdb8e80c7a5ee364b7161796abe9c05e8dd13f239` |
| T5-XXL | `t5-v1_1-xxl-encoder-Q4_K_M.gguf` | `6be2b0b7e2de7cf2919340c88cb802a103a997ce46c53131cec91958c1db1af4` |
| VAE (4 channels) | `vae/diffusion_pytorch_model.safetensors` | `1b909373b28f2137098b0fd9dbc6f97f8410854f31f84ddc9fa04b077b0ace2c` |

Model revisions and licences are in the
[consumer recipe](https://github.com/leehack/llamadart/blob/daccd75e3/doc/image_pixart.md#runtime-and-weights).

The reference request is 1024x1024, 20 steps, guidance 4.5 and seed 42 with
the runtime's Euler sampler and discrete schedule. The runtime reports
`PixArt`.

## Results

The RGB SHA-256 of the seed-42 image, from the scenario and the direct C API
run, was `99f140d7c87e6ae19e4f6f4c6b94a7ec803906d84e14d4ea5b4de942474e35f4`.

| Scenario step | Size / steps | Result | Time |
| --- | --- | --- | ---: |
| Load | | `PixArt` | 6.625 s |
| First image | 1024x1024 / 20 | matches the direct C API run | 39.949 s |
| Same-seed repeat | 1024x1024 / 20 | byte-identical PNG | 39.430 s |
| Second prompt | 1024x1024 / 20 | image; requested sign text not legible | 41.132 s |
| Non-square | 1040x1024 / 10 | exact size | 37.829 s |
| Cancel at step 2 | 1024x1024 / 20 requested | cancelled | 11.221 s |
| Image after cancellation | 1024x1024 / 20 | byte-identical PNG | 72.881 s |
| Reload | | | 17.916 s |
| Image after reload | 1024x1024 / 20 | byte-identical PNG | 72.674 s |

The test process peaked at 5.42 GiB RSS. Timings are single observations on a
machine that was also running other work.

512x512 runs on this checkpoint but gives badly degraded images.

## Refusals

| Input | Result |
| --- | --- |
| 1032x1024 request | llamadart refuses it; the runtime would round a size that is not a multiple of 16 up |
| Flan-T5-Small (width 512) as T5 | llamadart throws `LlamaModelException` before native load, naming 512 and the required 4096. Without that check the process aborts in the first sampling step |
| Missing T5 encoder or VAE | typed llamadart error |
| 32-channel FLUX.2 VAE | the runtime fails to load the files; observed during planning, not run through llamadart |

## Not qualified

This record covers text-to-image on macOS arm64 Metal with the listed weights.

- PixArt-Σ 512-MS, 2K-MS and 256, and PixArt-α XL-2 1024-MS and LCM 1024, were
  not run.
- PixArt-α XL-2 512 does not work through llamadart: it needs
  `pixart_vae_scale_factor=0.18215`, which llamadart cannot pass.
- Quantized transformers, other encoder quantizations, TAESD decoders, CPU,
  Vulkan, CUDA, other operating systems, mobile and Web are unqualified.
- Image editing, reference editing, ControlNet, hires fix, VAE tiling, seamless
  textures, sampling previews and LoRA are unavailable for this recipe.
