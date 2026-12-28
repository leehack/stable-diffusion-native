# FLUX.2 klein 4B on macOS Metal

The published `v0.5.0-6` macOS arm64 runtime generates text-to-image with
both the distilled and Base 4B recipes. Direct `sd-cli` and llamadart
produced identical decoded RGB bytes for each recipe on an Apple M4 Max
with 64 GiB RAM, macOS 27.2.1 (`26B131`), and Metal `MTL0`.
[Consumer qualification](https://github.com/leehack/llamadart/pull/3447).

## Runtime identity

| Input | Identity |
| --- | --- |
| [Published release](https://github.com/leehack/stable-diffusion-native/releases/tag/v0.5.0-6) owner commit | `5f9f33a56790e610eb123e8e83a0b5646dd77cfe` |
| stable-diffusion.cpp | `da52b0f2ccd6310d0466acc3add1402bdde4d3ed` (`master-1236-da52b0f`) |
| `manifest.json` SHA-256 | `0a2f442523e76d6668899643027ae8712ba4b4010e0f221de0e382d29a8182d0` |
| `stable-diffusion-native-runtime-macos-arm64-v0.5.0-6.tar.gz` SHA-256 | `c55befaa6a9d686b2b8660c0d59bd102ae230eebbb6dc28cfcb2b2dc96da9b0b` |
| Extracted `libstable-diffusion.dylib` SHA-256 | `d4ce9cd5c19578fb5d59e7c39cf6193af639427244b279f894020bd74fdf6c0e` |
| Extracted dylib Mach-O UUID | `4427D72A-FE4B-384A-AF4F-470083145457` |
| Locally linked arm64 `sd-cli` harness SHA-256 | `d9b831891173f403306e5e046896bc428198a0c3c57cda80a822be45c613d380` |
| CLI harness Mach-O UUID | `D72DD047-E4D4-31B0-A22A-FB457CA4F55E` |

`DYLD_PRINT_LIBRARIES=1` confirmed that the test CLI resolved its
`@rpath/libstable-diffusion.dylib` to a byte-identical copy of the library
extracted from the release archive. Dart rewrote the library's install name
and signed its staged copy. The Mach-O UUID and all 24 file-backed sections
matched the extracted library. The CLI is a test harness for argument parsing
and PNG output and is not a release file; all model code came from the
published library.

## Recipes and results

Use the Apache-2.0 Q4_0 transformer for the selected variant,
`Qwen3-4B-Q4_K_M.gguf` and the 32-channel `flux2-vae.safetensors`.
The recipe records each model revision and SHA-256.
[Pinned weights](https://github.com/leehack/llamadart/blob/a46a7babc327be0c25b6ae6552905f8e6327617f/doc/image_flux2_klein.md#weights).

Use absolute paths. Set `steps=4` and `cfg=1.0` for the distilled
transformer, or `steps=20` and `cfg=4.0` for Base. Leave the sampler,
scheduler, and flow shift unset to use Euler, the FLUX.2 schedule,
and shift 1.0.

```bash
DYLD_PRINT_LIBRARIES=1 "$sd_cli" \
  --diffusion-model "$transformer" --llm "$llm" --vae "$vae" \
  --diffusion-fa --threads 2 -W 512 -H 512 --seed 42 \
  --steps "$steps" --cfg-scale "$cfg" \
  -p "a red fox sitting in autumn leaves, sunlit forest, sharp photograph" \
  -o "$output"
```

The CLI reports `--diffusion-fa` as deprecated; its current spelling is
`--attn-type off,diffusion=flash`.

| Variant | CLI wall time, including load | Dart load / first image | SHA-256 of decoded RGB on both paths |
| --- | ---: | ---: | --- |
| Distilled 4B | 7.59 s | 11.227 / 4.528 s | `e554ccbdf5cf9041bb6a44a7dcff4641e916b2dd7423ab5d8e28b2ebe71ebfb4` |
| Base 4B | 45.69 s | 5.376 / 37.225 s | `018bf8a77285b4c752042d3ae88dd793506729665d1d8091870e0bd962ccd756` |

The CLI rerun matched the previously recorded CLI output and the Dart
qualification image for each variant. The RGB hashes use 8-bit, row-major
`rgb24` output from FFmpeg with no resize. The times are observations
from separate runs and depend on filesystem cache state. Each Dart variant
also produced identical PNG bytes on same-seed repeat, after cancellation
at sampling step 1, and after reload.

## Incompatible components

With `Qwen3-1.7B-Q4_K_M.gguf` (width 2048) and the distilled transformer
(which expects width 2560), `--steps 1` and the default attention setting,
the direct CLI reached Euler sampling and aborted at `GGML_ASSERT(ggml_can_mul_mat(a, b))` in `ggml.c:3378`.
The process exited 134 (SIGABRT). The macOS crash report recorded the CLI and
dylib UUIDs above. On the same runtime, llamadart refuses a header-proven
width mismatch before native startup with `LlamaModelException`.
Uninspectable widths still reach native loading.
[Native guard follow-up](https://github.com/leehack/llamadart/issues/3445).

This record covers text-to-image on macOS arm64 Metal with the listed
weights. Other backends and platforms, the gated 9B variants, other
transformer quantizations, and image editing are unqualified here.
