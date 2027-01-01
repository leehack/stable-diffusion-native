# Master-1236 qualification

Owner [#20](https://github.com/leehack/stable-diffusion-native/issues/20),
PR [#74](https://github.com/leehack/stable-diffusion-native/pull/74).
Qualification of the proposed **v0.5.0** artifacts, run 2026-12-13. Nothing is
tagged or published.

**iPhone SE 3:** the initial candidate was killed for memory and the disk-only
repair exceeded 1.75 GB from the second generation. With the Apple-only carry
also suppressing model read-ahead, every generation stays under 1.67 GB. See
[iPhone SE 3](#iphone-se-3-memory-regression).

## Final prepared candidate

| Item | Value |
| --- | --- |
| Owner source | `67914a3170915b2547c5588190a759d2c344dc17` |
| Prepare run (`publish=false`) | [49120608361](https://github.com/leehack/stable-diffusion-native/actions/runs/49120608361) |
| `manifest.json` SHA-256 | `4aba8994301dd3eb994df3b3f76036bd37907d6379d3004df5a26435f140f580` |

This run was dispatched from the PR branch, so it cannot be replay-published: a
publish replay accepts only a prepare run from `main`. Publishing needs a new
prepare run there and a comparison of its libraries with this record.

| Runtime archive | SHA-256 |
| --- | --- |
| `linux-x64` | `5bc5ec0f2bd37a13226965191d6b36a333bba94f1184fb42b4a4d7e642de8c21` |
| `linux-x64-vulkan` | `9c66dc7f88c38e5e13da9a5410aa76831952d6c880d9be7bb3c8a647f0b5620b` |
| `windows-x64` | `1820c57b61d042c5312034fc1f965482bd035129b8b7d70492d8488b9642a9dc` |
| `windows-x64-vulkan` | `4a6552dd1a656705919fb8d1d0b7b07b176868ac7f4e6bc53dab16e4a5f7c6e5` |
| `android-arm64` | `c5d31b7e2ca8072f2c744caa6de36fed15aa8afaff5e07e73ae145b4635edef5` |
| `ios-arm64` | `0c099cfc7d6ecf5d92f29dfc82229cd27d1321e9fe9533a0d6a03682588c699f` |

- **iOS:** the Device Run rows below ran on these bytes.
- **Linux L4:** SD-Turbo and SDXS are byte-identical to `v0.4.0-5` in all ten
  CPU and `Vulkan0` combinations.
- **Android:** the library is byte-identical to the one in run
  [49102602244](https://github.com/leehack/stable-diffusion-native/actions/runs/49102602244),
  which passed SDXS and SD-Turbo parity with `v0.4.0-5` on `caiman-35`.
- **Windows:** not rerun. Both Apple hunks are inside `__APPLE__`, so the
  source qualified in the Windows section below applies, although the rebuilt
  libraries are not the bytes that ran there.

## Initial prepared candidate

The hashes here and the results outside the iPhone SE 3 section and the final
candidate section refer to the initial prepare run.

| Item | Value |
| --- | --- |
| Owner source | `d1146790942488299bfc064aa0ae8c6d86deda43` |
| stable-diffusion.cpp | `da52b0f2ccd6310d0466acc3add1402bdde4d3ed` (`master-1236-da52b0f`) |
| ggml | `5db9ef67837ac4595b7d1470ef8070bf6c69b0f3` |
| Prepare run (`publish=false`) | [49065778597](https://github.com/leehack/stable-diffusion-native/actions/runs/49065778597) |
| `manifest.json` SHA-256 | `588b4c89bd01be40d00ea31f3d264cdd4e80fc2523b29687f2c4aefb61788830` |
| Baseline for parity | published `v0.4.0-5` |

| Qualified runtime archive | SHA-256 |
| --- | --- |
| `linux-x64` | `531a334219c3535414ebb459ffd2d306790a201ff332a337188cb387cbba1b7c` |
| `linux-x64-vulkan` | `734788004b7ebfd880fabea52f5c75f726bfa68b81bf6e323a27d0e6f5a0f663` |
| `windows-x64` | `51141e261758d4c595b048544651600f6893cbcba52d7a30a09c2a4e605e0725` |
| `windows-x64-vulkan` | `c946977ac849a76bc7a52217013c4418fa036b998baf688d88faa70cc2c2e9db` |
| `android-arm64` | `018071d376038f88fb57d5c3b51d22ca39969039e5205a7d255a24a040e95a36` |
| `ios-arm64` | `bb13000a1b4afd4d18029df8619b27f11af489800de33cc023490b3201b06f74` |

The prepare run verified the 25 archives, built all 12 targets, passed the
Metal OS-floor jobs (`macos-15`, `macos-26`, oldest iOS 17–18 simulator),
audited Apple privacy imports and linked the XCFramework into a SwiftPM
consumer.

The commit that retires the allocator carries follows this source. An
`ios-arm64` library built locally before and after it, at one path, is
byte-identical (`6d4f05aa…`). The manifest's patch list changes. A publish
replay accepts only a prepare run from `main`, so the published manifest will
differ from the one above; compare its libraries before relying on this record.

## Linux, NVIDIA L4

Ubuntu 24.04, driver 580.196.07, both `linux-x64` targets.

- **Suites:** 204 tests per target with the runtime, model and Dart
  requirements on. The only product-independent failures were a macOS artifact
  test made mandatory on Linux by `SD_REQUIRE_RUNTIME`, and one
  ThreadSanitizer start-up abort from kernel address randomisation. With
  `vm.mmap_rnd_bits=28` the sanitizer tests passed.
- **Parity:** SD-Turbo and SDXS 512×512 images are byte-identical to
  `v0.4.0-5` for CPU and `Vulkan0`, flash attention off, on and auto. Device
  memory reports match.
- **Guarded creation, LoRA, FP8, decoder policy, graph split:** passed on CPU
  and `Vulkan0`.
- **SD 1.5 with LCM LoRA:** the required export applied it in `auto`, `merge`
  and `forward`. MAD of `merge` against `forward` is 0.162 on the CPU and 0.582
  on `Vulkan0`, above the 0.5 gate used for synthetic fixtures. `v0.4.0-5`
  produces the same two `Vulkan0` images byte for byte, so this is not new.
- **SDXL LoRA on SD 1.5:** both exports accept it because some tensors fit;
  incompatible tensors are skipped with a log line. This matches the contract,
  which refuses an adapter only when it changes no weight.
- **Exit teardown:** Release passed on CPU and `Vulkan0`. AddressSanitizer source
  builds passed the cooperative host shutdown scenarios, 3 runs each, on both
  targets. On `Vulkan0`, `join-idle` still fails at exit (SIGSEGV in Release,
  an ASan abort under the sanitizer), the known driver-order case in the README
  ([#49](https://github.com/leehack/stable-diffusion-native/issues/49)).
- **Coexistence:** `libllamadart` from `llamadart-native` v1.1.1-4 and this
  runtime in one process, both load orders and all exit modes: 18/18.

## Windows, NVIDIA L4

Windows Server 2022, driver 621.40, prepared `windows-x64` and
`windows-x64-vulkan` bytes; a probe cross-compiled with Zig 0.15.1.

- `windows_load_smoke.exe` passes for both on a host without
  `vcruntime140.dll` in `System32`.
- SD-Turbo and SDXS are byte-identical to `v0.4.0-5` in all ten CPU and
  `Vulkan0` combinations.
- A model, and an output path, with non-ASCII names work on CPU and `Vulkan0`
  and give the same image.

## iOS, Device Run

A native XCTest host linked the prepared `ios-arm64` library. SD-Turbo
(`d50be765…`) full VAE on `MTL0`, 4 loads and 8 decodes, then SDXS on the CPU,
4 loads. Images are identical across variants on each device, and the graph
split was active (2^26).

On the iPhone SE 3 (A15, iOS 26.3), Metal and CPU each generate with F32, F16,
E4M3 and E5M2 synthetic fixtures. FP8 Metal output matches F32, FP8 and F16
adapters change the image, explicit `merge` on E5M2 is refused, and SDXS runs
on Metal with identical images. The A15 reports BF16 support.

### iPhone SE 3 memory regression

SD-Turbo q8_0, full VAE, 512×512, `MTL0`, eager load, two generations. iOS
allows the process 2098 MiB (about 2200 MB).

| Runtime and option | Result | Peak MB |
| --- | --- | ---: |
| `v0.4.0-5`, defaults (2 runs) | passes | 2174 during load |
| candidate, defaults (2 runs) | killed in the second generation | 1644 after the first |
| candidate, `eager_load=false` | killed after the first generation | 1644 after the first |
| candidate, `disable_prefetch=true` | killed after the first generation | 1644 after the first |
| candidate, `params_backend=disk` | passes, same image | 1665 |

`v0.4.0-5` auto-fit placed all three components' weights on disk. Upstream
[#2470](https://github.com/leejet/stable-diffusion.cpp/pull/2470) removed
that fallback. The initial candidate identified an over-budget single-GPU
plan and kept its automatic weights resident. Metal reported a working-set
budget above the app's memory limit, so iOS killed the process before
device-pressure reclaim could run. Explicit disk placement completed both
generations at a 1665 MB peak with the same image.

The Apple-only carry restores disk placement for automatic GPU components
when the combined GPU and RAM budgets cannot hold the plan. It places the
lowest-priority component first and stops when the remaining plan fits.
Guarded create and subsequent generations use the same planner and cache.

On the M4 Max, the unpatched budget controls kept every component on Metal.
With the carry, the smaller budget moved all three components to disk and
matched the explicit-disk image byte for byte. The intermediate budget
moved only the decoder. The fit and CPU controls kept their original
placement. With SD-Turbo under the constrained Mac budgets, both generations
matched explicit disk (`8dc48ae66fa36c78`). Peak process footprint was
2.39 GB before the carry, 2.10 GB with it, and 2.30 GB with explicit disk on
this Mac. These host measurements do not establish the SE 3 footprint.

The disk-only candidate at `20cb6512` completed all images and emitted
three disk-placement lines at create. Its artifacts came from [prepare run
49102602244](https://github.com/leehack/stable-diffusion-native/actions/runs/49102602244),
with manifest SHA-256
`e949d2ec33cff4cceff4ae5ce2d36205839f4f36e34717971f0046655c248a95`.

| iPhone SE 3, disk-only candidate | Generation 1 peak | Generation 2 peak |
| --- | ---: | ---: |
| First default session | 1.664 GB | 2.010 GB |
| Second default session | 1.664 GB | 1.886 GB |
| Verbose session | 1.664 GB | 2.017 GB |

During the second generation of the verbose session, prompt encoding queued
445.91 MiB of diffusion weights in host memory. Those weights overlapped
their Metal copies. The read-ahead budget is based on system-wide memory,
while iOS enforces a per-process limit. On the same prepared bytes,
`disable_prefetch=1` completed three generations under 1.665 GB and kept the
same image. System memory was low enough to constrain read-ahead in that
session, so the host failing-first test supplies the causal control.

The carry now clears the next-model read-ahead target when any automatic
component is on disk. Segment prefetch and caller-selected disk placement
retain their existing behavior. On the M4 Max, the previous build queued
read-ahead for the automatic disk plan. The new build suppresses it and
produces the same image. A fitting Metal plan with lazy load still reads
ahead. The eagerly loaded 12 MB explicit-disk fixture queued no model
read-ahead even before the fix, so H7 and its M7 mutation were omitted.
The real SD-Turbo explicit-disk control still queued 94.47 MiB after the
fix. Under the constrained automatic plan it queued no model read-ahead,
and the output matched explicit disk.

On the final candidate:

| iPhone SE 3, `gens=3` | Generation 1 | Generation 2 | Generation 3 |
| --- | ---: | ---: | ---: |
| First default session | 1.646 GB | 1.663 GB | 1.665 GB |
| Second default session | 1.646 GB | 1.661 GB | 1.664 GB |
| Verbose session | 1.664 GB | 1.665 GB | 1.665 GB |

Values are the process's peak so far. Every image is `9ee0c03380cfc134`, create
logs three disk-placement lines, the diffusion model is read wholly from the
file at first use (503 tensors in the first generation, 487 later), the verbose
session queues no model read-ahead, and no `JetsamEvent` names `LaneS3`.
Footprint 30 s after disposal is 43 MB. Free memory was mostly under 1 GiB,
where read-ahead has no budget, so these sessions bound the footprint and the
host test shows the suppression.

- **SE 3 FP8 and SDXS:** all 26 output images are byte-identical to the initial
  candidate's. SDXS now places its three components on disk, with the same
  image (`0b7a7ce1cf833780`).
- **iPhone 16 Pro and 17 Pro:** no disk-placement lines, images
  `8dc48ae66fa36c78` and `41d2817ad5f88a2a`, CPU image unchanged. After-dispose
  footprints, one session each, in MB:

| Device | Metal | CPU |
| --- | ---: | ---: |
| iPhone 16 Pro, iOS 18.3 | 61–90 | 175–176 |
| iPhone 17 Pro, iOS 26.5 | 42–100 | 40–162 |

  These are the ranges for the final candidate. Its Metal maxima are 1 and
  10 MB above the initial candidate's in the allocator table below. The 100 MB
  sample (99.8 MB) is transient: it is taken right after disposing the second of
  four loads and reads 42 MB (41.5 MB) 30 s later. The third and fourth loads
  do not exceed 81 MB, so nothing accumulates.

The artifacts report `sd_version() == "unknown"`: CI's shallow submodule clone
fetches the upstream tag only while the pin is upstream's head. Published
`v0.4.0-5` reports the same.

## Android, Device Run

A native probe in an instrumentation APK, CPU only. SDXS (2 loads, 4 images)
and SD-Turbo passed on Pixel 9 Pro (API 35) and Galaxy S24 (API 36). Image
hashes are identical on both and, on the Pixel, to `v0.4.0-5`. Every `LOAD`
segment is aligned to 16 KiB.

## Apple allocator carries: retired

`ggml_apple_vm_allocate.patch` and `ggml_metal_apple_vm_allocate.patch` were
already unused at this ggml revision, which carries the same code. The
comparison below adds a negative control: the candidate rebuilt with both
backports reversed, so iOS host buffers come from `posix_memalign`.

Physical footprint in MB after disposing a context, range over four loads and
the +0, +1, +5 and +30 s samples:

| Device, backend | `v0.4.0-5` | Initial candidate | Reversed |
| --- | ---: | ---: | ---: |
| iPhone 16 Pro, iOS 18.3, Metal | 45–71 | 61–89 | 39–226 |
| iPhone 16 Pro, iOS 18.3, CPU | 157–159 | 175–176 | 317–318 |
| iPhone 17 Pro, iOS 26.5, Metal | 35–66 | 45–90 | 43–2010 |
| iPhone 17 Pro, iOS 26.5, CPU | 140–150 | 153–163 | 443–1417 |

The candidate keeps about 20 MB more than `v0.4.0-5`, flat across loads. The
reversed build retains up to 2 GB, so the measurement detects the allocator,
and `tools/validate_artifacts.py` rejects that library for importing
`_posix_memalign`. Each row is one session. Both patches and the source
selection are removed; the artifact check guards the behavior.

## Mutation checks

Run locally on an M4 Max during implementation. Each was caught unless noted.

| Area | Mutation |
| --- | --- |
| Guarded creation | no prepare step, no VAE load, changed cache key, eager weights overwritten |
| Wrapper errors and progress | no status fallback, detached progress callback, asynchronous log callback |
| Decoder policy | no policy check, no clear on free |
| FP8 | no Metal promotion, no adapter promotion (only the CPU E5M2 merge catches it), no explicit-merge refusal |
| Required LoRA | no final check, no running total, no high-noise refusal |
| Required LoRA, temporary merge count | survives one backend; caught with a BLAS and Metal split |
| Loader scratch | heap ZIP scratch, missing deallocation, retained tagged mapping |
| Apple disk fallback | removed loop, missing GPU budget guard, reversed priority, stale placement accounting. Explicit placement guard is not observable through the guarded budget route. |
| Apple fallback read-ahead | Removed suppression restores read-ahead and fails H5. The eager explicit-disk fixture cannot observe removal of the automatic-placement guard (M7). |
| Vulkan shaders | `D_TYPE(0)` restored in `tri.comp` and `diag.comp` |
| Apple allocators | backports reversed: footprint and artifact check |

## Not run

| Row | Reason |
| --- | --- |
| Physical macOS 13 and 14, iOS 16.4 and 17 | hardware unavailable |
| iPhone SE 3 on iOS 18.4 | `AVAILABILITY_NONE` |
| Physical Metal without BF16 | the A15 on iOS 26.3 reports `has bfloat = true`; no other candidate device |
| Real FP8 checkpoint on L4 and on devices | synthetic fixtures only there; real checkpoints ran on the M4 Max |
| Android device booted with 16 KiB pages | both devices use 4 KiB pages; ELF alignment checked |
| Multi-GPU run plan | single-GPU hosts only |
| Windows L4 parity on the final prepared bytes | both Apple hunks are `__APPLE__`-only; the initial candidate's bytes passed |
| Dart host on physical iOS and Android | native probe only; CI covers Dart on desktop |
| Unit suite and `ExitProcess` log-flag case on the Windows L4 host | prepared-byte probe only; CI runs both on `windows-2022` |
| Integrated-only Vulkan, AMD and Intel GPUs | hardware unavailable; stand-in tests only |
| CUDA | no CUDA target is shipped |
| `linux-arm64`, `linux-arm64-vulkan`, `macos-x64` on hardware | CI build and smoke only |
| ASan with the Dart VM on Linux | the VM cannot load a sanitized runtime |

## Receipts

Logs, images' hashes, device and cloud receipts, harness sources and cost are
kept outside the repository in
`/opt/UnitySrc/personal/llama/llamadart-evidence/sdn-20/wp3/`, with the SE 3
repair and final-candidate receipts in `wp4-r3/` and `wp4-r4/` beside it; the
local Mac proofs are one directory above.

## SD 1.5 IP-Adapter Plus template

At `da52b0f2`, `ip-adapter-plus-sd1-5.dgl` omits `clip_skip`. The
`encode_vision` default is `-2`, and `CLIPEncoder::forward` treats a
nonpositive value as all 32 layers on ViT-H/14. The guide in
`docs/models/ip_adapter.md` explicitly passes `clip_skip = 2`. This ends
at layer index 30, and `pooled = false` returns that layer's output before
the post-layer norm and visual projection, as required by Plus. The
[parity fixture](../tests/fixtures/ip_adapter/README.md) pins the stock
template and adds the explicit argument to both vision calls.

With the pinned SD 1.5, ViT-H/14 and Plus weights, 256×256, Euler/discrete,
four steps and seed 7, the guarded program matched the corrected `sd-cli`
reference byte for byte on Apple M4 Max. Strength zero matched plain
generation on each device.

| Device | Matching RGB SHA-256 | Stock template changed RGB channels | Stock mean absolute channel delta |
| --- | --- | ---: | ---: |
| CPU | `34e1b29c86656021b89d182d1e94181b082bb620037d9c67631f63794f10f273` | 174,963 / 196,608 | 67.3613 |
| Metal | `076e4f2c68419dc537be248affdd1f4faf2dca0b9e01e2664c632ed7cee5a652` | 175,857 / 196,608 | 66.9275 |
