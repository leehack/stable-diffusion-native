# Master-1236 qualification

Owner [#20](https://github.com/leehack/stable-diffusion-native/issues/20),
PR [#74](https://github.com/leehack/stable-diffusion-native/pull/74).
Qualification of the proposed **v0.5.0** artifacts, run 2026-12-13. Nothing is
tagged or published.

**Device re-verification pending:** on iPhone SE 3, the initial candidate
was killed and the disk-only repair exceeded 1.75 GB during the second
generation. The updated carry suppresses model read-ahead when automatic
placement falls back to disk. See [iPhone SE 3](#iphone-se-3-memory-regression).

## Initial prepared candidate

The artifact hashes and hardware results in this record refer to the initial
prepare run unless specified. The read-ahead fix needs a fresh prepare run at
the reviewed owner source. Record its source SHA, run ID, and manifest and
archive hashes with the device receipts.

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

| Re-verification on newly prepared artifacts | Acceptance |
| --- | --- |
| `iphonese3-26-3`, `steps-se3-turbo-log.txt`, `gens=3` | Two default sessions with `log=1` and a third with `verbose=1`. Require `9ee0c03380cfc134` for every image, `ALL_STEPS_DONE`, three disk lines at create, peak at most 1.75 GB after every generation, 503 first-use diffusion tensors read from file in the first generation and 487 in each later generation, no model read-ahead in the verbose session, and no `JetsamEvent` naming `LaneS3`. Keep the +30 s disposal sample. |
| `iphonese3-26-3`, `steps-se3.txt` | Rebuild the probe with the new artifacts. Match the initial FP8 and SDXS Metal results. Record whether SDXS selects disk. |
| `iphone16pro-18-3` and `iphone17pro-26-5`, `steps-footprint.txt` with `log=1` | Rebuild the probe with the new artifacts. Require zero fallback lines, images `8dc48ae66fa36c78` and `41d2817ad5f88a2a`, and footprints inside the ranges in this record. |
| Linux L4, `linux-x64` and `linux-x64-vulkan` | Run the Linux parity probe on both new archives and compare SD-Turbo and SDXS with released references. |
| Android, `caiman-35` | Carry forward parity if the library matches run 49102602244 byte for byte. Repeat parity if it differs. |
| Windows | The coordinator decides whether to repeat parity or carry forward the WP3 result based on the Apple-only source scope. |

The disk-only artifacts also report `sd_version() == "unknown"`. Track that
version metadata separately from memory qualification before release.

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

| Device, backend | `v0.4.0-5` | Candidate | Reversed |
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
| Dart host on physical iOS and Android | native probe only; CI covers Dart on desktop |
| Unit suite and `ExitProcess` log-flag case on the Windows L4 host | prepared-byte probe only; CI runs both on `windows-2022` |
| Integrated-only Vulkan, AMD and Intel GPUs | hardware unavailable; stand-in tests only |
| CUDA | no CUDA target is shipped |
| `linux-arm64`, `linux-arm64-vulkan`, `macos-x64` on hardware | CI build and smoke only |
| ASan with the Dart VM on Linux | the VM cannot load a sanitized runtime |

## Receipts

Logs, images' hashes, device and cloud receipts, harness sources and cost are
kept outside the repository in
`/opt/UnitySrc/personal/llama/llamadart-evidence/sdn-20/wp3/`; the local Mac
proofs are one directory above.
