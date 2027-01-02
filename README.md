# stable-diffusion-native

Native build and release pipeline for
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) runtime
libraries.

## Purpose

This repository owns the platform-specific stable-diffusion.cpp payload
consumed by [llamadart](https://github.com/leehack/llamadart) and other
wrappers. It stays independent from `llamadart` so the artifacts can be reused
elsewhere.

- Pin an upstream stable-diffusion.cpp commit as a submodule, plus the few
  [carried fixes](patches/README.md) the pin lacks.
- Build one shared library per platform with upstream's C API
  (`stable-diffusion.h`) as the FFI boundary.
- Export only that API and the [wrapper API](#wrapper-api) this repository
  adds. stable-diffusion.cpp embeds its own patched ggml; hiding it lets the
  library share a process with another ggml, such as llama.cpp's.
- Publish runtime archives, unstripped symbol archives, an Apple SwiftPM
  XCFramework, `manifest.json` and `SHA256SUMS`.

The Dart API, model presets and download/cache logic stay in downstream
packages such as `llamadart`.

## Targets

| Target | Library | Acceleration | Built on |
| --- | --- | --- | --- |
| `macos-arm64` | `libstable-diffusion.dylib` | Metal, CPU | macOS |
| `macos-x64` | `libstable-diffusion.dylib` | Metal, CPU | macOS |
| `ios-arm64` | `libstable-diffusion.dylib` | Metal, CPU | macOS |
| `ios-arm64-sim` | `libstable-diffusion.dylib` | Metal, CPU | macOS |
| `ios-x64-sim` | `libstable-diffusion.dylib` | Metal, CPU | macOS |
| `android-arm64` | `libstable-diffusion.so` | CPU | any, with the NDK |
| `linux-x64` | `libstable-diffusion.so` | CPU | Linux x64 |
| `linux-x64-vulkan` | `libstable-diffusion.so` | Vulkan, CPU | Linux x64 |
| `linux-arm64` | `libstable-diffusion.so` | CPU | Linux arm64 |
| `linux-arm64-vulkan` | `libstable-diffusion.so` | Vulkan, CPU | Linux arm64 |
| `windows-x64` | `stable-diffusion.dll` | CPU | Windows x64 |
| `windows-x64-vulkan` | `stable-diffusion.dll` | Vulkan, CPU | Windows x64 |

Minimums: macOS 13.3, iOS 16.4, Android API 28. The Android build requires
Armv8.2 dot-product and fp16 support (Cortex-A55/A75 or newer); consumers
should check for `asimddp` before loading it.

Vulkan variants link the Vulkan loader (`libvulkan.so.1`, `vulkan-1.dll`) and
fail to load without it; consumers fall back to the CPU variant. CI checks them
on Mesa lavapipe only, so GPU performance still needs hardware runs.

Windows archives ship the [app-local Visual C++ runtime](docs/windows_vc_runtime.md)
beside `stable-diffusion.dll`. Keep the bundled DLLs together when deploying.
The original v0.4.0 archives still require the x64 Visual C++ Redistributable.

Affected GLSL compilers can turn the integer zero constructor in `tri_f16` and
`diag_f16` into NaN. A carried patch uses a float zero, and Vulkan builds,
artifact validation, packaging and prepared-artifact replay verify that both
embedded shaders have reviewed layouts and store positive zero outside the
triangle or diagonal. See [the shader guard](docs/vulkan_tri_guard.md).

Android GPU backends are not shipped. On tested devices, Vulkan crashed in
the Adreno 750 driver's shader compiler and on a null `vkGetBufferDeviceAddress`
on Mali-G68, and OpenCL on Adreno 750 was slower than the CPU.

## Wrapper API

`src/sd_dart_wrapper.h` declares the exports this repository adds to
upstream's. It is compiled into the same library and ships next to
`stable-diffusion.h` in every archive and XCFramework slice.

```c
typedef struct {
    uint64_t sequence;  // reports are numbered from 1 in the order recorded
    int32_t step;       // the arguments of upstream's progress callback
    int32_t steps;
    float time;
} sd_dart_progress_t;

void sd_dart_progress_enable(void);
size_t sd_dart_progress_read(uint64_t after, sd_dart_progress_t* reports,
                             size_t capacity, uint64_t* latest);
```

| Function | Behavior |
| --- | --- |
| `sd_dart_progress_enable` | Enables native sampling reports on subsequently created guarded contexts. Call before creating a context. |
| `sd_dart_progress_read` | Copies reports with a sequence greater than `after`, oldest first, up to `capacity`. `latest` receives the newest sequence, or 0 before any report. Pass capacity 0 to query it. |

The wrapper records sampling events on upstream's execution threads so a
managed runtime can poll without a callback crossing the shutdown boundary.
The 4095 most recent reports share one process-wide sequence. If a caller
falls behind, the first report it gets has a sequence greater than
`after + 1`. The reader is safe as a Dart leaf call. It takes no lock and
never waits for a reporting thread. Each report carries the sampling step
and its total, including step 0 at the start of a pass.

To follow one call, ask for `latest` before starting it, read from there on a
timer, and read once more when the call has returned:

```c
uint64_t after;
sd_dart_progress_read(0, NULL, 0, &after);
/* start the call on another thread; then, on each tick and once at the end: */
uint64_t latest;
do {
    size_t count = sd_dart_progress_read(after, reports, capacity, &latest);
    for (size_t i = 0; i < count; i++) {
        /* reports[i].sequence == after + 1 unless reports were lost */
        after = reports[i].sequence;
    }
} while (after < latest);
```

`tests/test_progress_stress.py` runs this against a real Dart VM: one that
dies while a native call is reporting progress, and one that polls a batch of
images; see its docstring.

### Sampling previews

| Function | Behavior |
| --- | --- |
| `sd_dart_preview_next_id` | Returns a nonzero token for one request. Use each token once. |
| `sd_dart_ctx_supports_preview_v1` | Checks whether this image model supports single-frame RGB projection. |
| `sd_dart_generate_image_preview_v1` | Generates with the same teardown guard as `sd_dart_generate_image_v2`, recording opt-in sampling previews. |
| `sd_dart_preview_read` | Copies the latest frame newer than the caller's sequence into caller-owned storage. |

Use a wrapper-created context and leave its progress callback under wrapper
ownership. Give the preview generation call exclusive use of that context until
it returns. Cancellation and preview polling may run on other threads.
The wrapper serializes progress registration with cancellation. If a raw
operation interferes with restoration, the request retains its generation
status and result. The wrapper logs the restore failure and reestablishes
the original registration before the next wrapper generation samples.

V1 accepts `SD_DART_PREVIEW_MODE_PROJ` with a positive step interval.
Projection runs on the latent grid without decoding the VAE. The v1 capability check excludes pixel-space
models, whose full-size frames can exceed the cap at normal image sizes.
It also excludes Qwen Image 2.1, which uses alpha projection, Qwen Image
Layered, which emits several frames per step, and video models. A preview is
provisional RGB data. Use the generation result as the final image.

The library copies one frame into a fixed slot before upstream's callback
returns. Each of the four slots holds up to `SD_DART_PREVIEW_MAX_BYTES`
(256 KiB), and a fifth simultaneous request returns `SD_STATUS_BUSY`. Set
`max_bytes` to zero for the default cap or a smaller value to drop larger
frames. Poll from any thread without using the context. A poll returns
`SD_DART_PREVIEW_READ_EMPTY` if there is no newer frame, the slot is busy, or
another request has reused it. For a known request, even `EMPTY` returns the
latest sequence and drop count. `SD_DART_PREVIEW_READ_TOO_SMALL` reports the
required size without consuming the frame. Writers skip busy slots, including
on the last step, so a thread suspended during process exit cannot hold up
generation. The drop count includes skipped, invalid, and unread replaced
frames. Slot reuse prefers unused storage, then the earliest released slot. Image preview polling
can copy up to 256 KiB per call. Bind it as a non-leaf Dart FFI call.

### Image programs

`sd_dart_run_image_program_v1()` runs one of a fixed set of embedded DGL
programs on a loaded context's own components, so a feature the image options
cannot express needs no second copy of the model. The caller picks a program
and names typed inputs; no program text or loader argument crosses the API.
`sd_dart_wrapper.h` lists each program's inputs.

| Program | Model families |
| --- | --- |
| `SD_DART_PROGRAM_PLAIN_TXT2IMG` | `sd1`, `pixart` |
| `SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG` | `sd1` |
| `SD_DART_PROGRAM_IP_ADAPTER_SD1_PLUS_TXT2IMG` | `sd1` |

A run has the progress, cancellation, busy refusal, exit wait, failure state
and result ownership of `sd_dart_generate_image_v2()`. Context LoRA options,
prompt `<image:>` references, tiling, circular axes and previews do not apply.
`sd_dart_program_status_v1()` compiles a program without loading a model;
check it before offering the feature.

The tests compare the plain program with a generation byte for byte on a small
synthetic PixArt model, changing one of prompt, negative prompt, CFG scale,
method, scheduler, steps, seed, width, height or eta at a time, and on the
context's `rng_type` and `prediction`. SD 1.x parity (two samplers) and
everything the IP-Adapter program does with weights need real weights and are
opt-in; CI checks its program text.

A context with `embeddings`, or with a `sampler_rng_type` other than its
`rng_type`, is refused.

The IP-Adapter programs require matching SD 1.x classic or Plus adapters.
Plus uses the penultimate hidden states of ViT-H/14 for both the reference
and a zeroed preprocessed image. Both programs produce the same pixels as a
plain run at strength zero. See the [upstream qualification notes](docs/upstream_1236_qualification.md)
for the Plus template used in parity tests.

Plus accepts floating-point GGUF adapters with `latents` shaped `[768, 16]`
or `[768, 16, 1]` in GGML axis order. Both shapes represent one batch of
16 tokens. Use an unchanged-type or F16 conversion of the SD 1.5 Plus
safetensors adapter. The program refuses quantized adapter weights before
loading them. Consumers can gate this format on the pinned owner release
that includes it and use `sd_dart_program_status_v1()` to check whether the
Plus program is available.

The IP-Adapter and vision encoder file headers are checked before any weight
loads and again on the header each weight load reads. The programs check file
identity to refuse replacements during a run, including with cached weights.
A context keeps the last adapter and encoder and releases the previous pair
when it switches. A file refusal during execution evicts the cached pair.
A reference longer than 4:1 is center-cropped to 4:1.

### Image upscaling

| Function | Behavior |
| --- | --- |
| `sd_dart_upscaler_create_v1` | Validates model metadata and registers an ESRGAN or PixelShuffle MoSR upscaler with exit teardown. |
| `sd_dart_upscale_v1` | Runs RGB upscaling as guarded work. The caller frees the result with `sd_result_free()`. |
| `sd_dart_upscaler_cancel_v1` | Requests cancellation of the current upscale. An idle handle ignores the request. |
| `sd_dart_upscaler_info_v1` | Copies the upscaler's ID, native scale, and architecture (`esrgan` or `mosr`) from the registry. |
| `sd_dart_upscaler_progress_read_v1` | Reads tile progress from a separate process-wide ring without locking. |

Upstream reads weights on first use, so an unreadable payload may be reported by
the first upscale. Read the failure with `sd_dart_last_error()`. Metal backend
failures can invalidate overlapping image work because backend logs have no
context ID. Free a failed handle with `sd_dart_exit_free()` and create a new one.
Free the upscaler after its call returns. Cancellation and metadata queries may
run concurrently with an upscale. Cancel matches the handle by address, so
stop publishing that address to cancellers before freeing it. An untiled CPU
pass has no in-graph cancel point and can outlast the 15 s wait, so keep tiles small.

Metadata reflects the model selected by the latest upscale, even if compute
fails. When no model can be identified, info returns the same ID with scale
zero and an empty architecture. Read it again after each upscale.

Poll tile progress by sequence and filter by the ID from
`sd_dart_upscaler_info_v1`. As with sampling progress, the ring retains 4095
reports and a zero-capacity read returns the newest sequence. The reader is
safe as a Dart leaf call. Each tiled pass reports from zero through its tile
total. An untiled pass emits no tile reports and completes its graph before
observing cancellation. Cancellation also applies between repeated passes.

### GPU device loss

| Function | Behavior |
| --- | --- |
| `sd_dart_gpu_device_lost` | Whether a Vulkan device was lost since the process started. Never returns to false. |

A driver reset loses the device, and ggml cannot create another one in the
same process. A load that hits the loss returns 15 or upstream's status, and a
generation or upscale that hits it fails unless its result was already complete.
The latch covers every GPU, also when only one of several was lost. After
it, the wrapper's create, generate, image program and upscale calls return
`SD_DART_STATUS_DEVICE_LOST` (15, not named by `sd_status_t`) without calling
into the GPU, so restart the process to use the GPU again. A context or
upscaler with `backend` `cpu`, and `params_backend` unset, empty or `cpu`,
still runs, and freeing works. The loss is read from logged messages, which
the guarded calls enable; raw upstream calls and the device memory queries are
not guarded.

### Exit teardown

```c
sd_status_t sd_dart_ctx_create_v2(const sd_ctx_opt_t* options, sd_ctx_t** ctx_out);
sd_status_t sd_dart_ctx_create_intrinsic_tiny_v2(const sd_ctx_opt_t* options, sd_ctx_t** ctx_out);
bool sd_dart_ctx_has_control_net_v2(const sd_ctx_t* ctx);
sd_status_t sd_dart_generate_image_v2(sd_ctx_t* ctx, const sd_img_gen_opt_t* options,
                                     sd_result_t** result_out);
sd_status_t sd_dart_generate_image_required_loras_v2(sd_ctx_t* ctx,
                                                    const sd_img_gen_opt_t* options,
                                                    sd_result_t** result_out);
void sd_dart_cancel_generation(sd_ctx_t* sd_ctx, enum sd_cancel_mode_t mode);
void sd_dart_exit_free(void* object);

bool sd_dart_exit_track(void* object, void (*free_fn)(void*), int32_t stage);
bool sd_dart_exit_untrack(void* object);
int32_t sd_dart_exit_tracked_count(void);
void sd_dart_exit_call_begin(void);
void sd_dart_exit_call_end(void);
void sd_dart_exit_set_wait_ms(int32_t wait_ms, int32_t work_wait_ms);
void sd_dart_exit_teardown(void);
```

`sd_dart_generate_image_v2()` enables the native log recorder and rejects images
when Metal reports a failed command buffer, including INFO-level diagnostics.
On failure it frees any returned result, clears `*result_out` and
exposes the reason through `sd_dart_last_error()`. On success the caller
owns the result and frees it with `sd_result_free()`. A tracked context with a backend failure rejects later
generations until it is freed with `sd_dart_exit_free()` and replaced by a new
context. Do not replace upstream's log callback after enabling the recorder.
Because upstream diagnostics have no context identity, overlapping generations
conservatively fail together when a Metal failure is reported. This reports
failed GPU work; it does not prevent an operating-system GPU watchdog reset.
On iPhone Metal builds the graph split (see "Graph splitting") shortens the
command buffers that trigger one.

ggml-metal aborts in its static destructor
(`GGML_ASSERT([rsets->data count] == 0)`) when a process exits while a Metal
buffer is still allocated. A caller in a managed runtime cannot always free
its contexts first: a Flutter macOS quit calls `exit()` without shutting the
Dart isolates down, a hot restart drops them without running finalizers, and
an isolate that is killed during `sd_ctx_create` never sees the context that
call returns. So the library keeps a registry of live objects and, on Apple
platforms, frees what is left of it during `exit()`, before the first of its
statics is destroyed. On Linux `exit()` frees nothing and keeps the statics
alive; see [Exit on Linux](#exit-on-linux).

| Function | Behavior |
| --- | --- |
| `sd_dart_ctx_create_v2` | Builds and validates diffusion, text encoders, VAE or TAESD, and configured ControlNet before returning a tracked context. With `eager_load`, it reads their weights before returning. Metal builds force unbatched CFG. |
| `sd_dart_ctx_create_intrinsic_tiny_v2` | Creates a tracked context with the [intrinsic tiny-decoder policy](#intrinsic-tiny-decoder-policy). |
| `sd_dart_ctx_has_control_net_v2` | Reports whether creation prepared a ControlNet. It replaces `sd_ctx_has_control_net` and reads only the wrapper registry. |
| `sd_dart_generate_image_v2` | Generates as a call in flight. Teardown cancels it and waits for it. |
| `sd_dart_generate_image_required_loras_v2` | Generates with the [required-LoRA contract](#required-loras). |
| `sd_dart_cancel_generation` | `sd_cancel_generation` for a tracked context, from any thread. Does nothing for a context that is not tracked, including one already freed. Never blocks. |
| `sd_dart_exit_free` | Untracks an object and frees it with the function it was tracked with (`sd_ctx_free` for a context). Does nothing when it is not tracked, so it also works as a Dart `NativeFinalizer`. |
| `sd_dart_exit_track`, `_untrack` | For C and C++ callers: track any other object, such as an `sd_upscaler_t`, with its free function and a stage, or stop tracking it. |
| `sd_dart_exit_tracked_count` | Number of tracked objects. |
| `sd_dart_exit_call_begin`, `_end` | For C and C++ callers: mark a call in flight around an upstream function that has no wrapper. |
| `sd_dart_exit_set_wait_ms` | How long teardown waits for calls in flight: `work_wait_ms` (15000 by default) while a load, a generation or a device query is among them, `wait_ms` (2000) otherwise. |
| `sd_dart_exit_teardown` | Runs teardown now, frees included on every platform, for native hosts. Follow it directly with `exit()`. |

Use `sd_ctx_opt_create()` and `sd_img_gen_opt_create()` with the typed
`sd_opt_set_*` functions. Free options with `sd_opt_free()` after the call.
LoRAs, optional adapters, embeddings, high-noise experts and preview-only
TAESD load on demand. A `run_once` context releases prepared components
after creation and builds them again on use.

Dart callers use the guarded creation, generation, cancellation and disposal
exports. Manual exit teardown is for native hosts that can end the process
immediately after the call.

What is guaranteed:

- **Tracking begins and ends in native code.** A context is tracked before
  the call that creates it returns and untracked inside the call that frees
  it, so an isolate that is killed in between leaves nothing untracked and
  nothing is freed twice.
- **No free under a running call.** Teardown asks every tracked context to
  cancel its generation, repeating the request until the calls in flight
  have ended, and frees only then. If one is still running after the wait,
  it frees nothing at all rather than what happens to be idle.
- **A bounded exit, and no wait without a reason.** With no call in flight
  teardown frees once 250 ms have passed since the last one ended: at once
  when that is long ago, and after 255 ms, as measured, when the quit
  directly follows a call. With nothing tracked and no call creating or
  freeing a tracked object or querying the devices, it returns at once.
  Otherwise the wait ends when the calls do, at the latest after 15 s while
  `sd_dart_ctx_create_v2`, `sd_dart_generate_image_v2`,
  `sd_dart_upscaler_create_v1`, `sd_dart_upscale_v1`, `sd_dart_gpu_device_count`
  or `sd_dart_gpu_device_memory` is in flight and after 2 s for any other
  call, plus the same 250 ms, which a thread that has just left a call gets
  to finish the short calls that follow it.
- **A device query in flight is waited for**, with the 15 s bound, also when
  nothing is tracked, which is the state of a caller that asks for the
  device's memory before its first load. The query reads ggml's device
  registry, a static that `exit()` destroys. Before this wait a process that
  exited during `sd_dart_gpu_device_memory` crashed in 2 of 200 runs with
  four querying threads on an M4 Max, and in 0 of 300 with it.
- **A free in flight is waited for**, with the 2 s bound, also when it is
  freeing the last tracked object and the registry is already empty.
- **Nothing returns into freed memory.** Once teardown has begun, a thread
  that ends its outermost call in flight, or reaches the registry outside
  one, never returns to its caller.
- **Order.** Objects are freed by stage, an object before what it uses, and
  latest first within a stage. On Apple platforms that happens before any
  static of the library is destroyed, whenever the static was created: the
  library defines `__cxa_atexit` for its own image, hidden and not exported,
  and registers every static destructor behind a call to teardown.
  `validate_artifacts.py` and `apple_xcframework.py validate` fail a slice
  that imports the system function instead.
- **Callers that do not use it are unaffected.** A context from `sd_ctx_create`
  is not tracked, and exiting with one alive behaves as before, the Metal
  abort included. A raw `sd_ctx_free` still running on another thread when C
  `exit()` begins can also die with SIGBUS or SIGSEGV, through ggml-metal's
  buffer-type statics that `exit()` has already destroyed; the tracked
  `sd_dart_exit_free` is waited for and does not. Another ggml in the
  process, such as libllamadart's with its own copy of this registry, is not
  touched either.

What is not:

- **Most of a generation cannot be interrupted.** stable-diffusion.cpp reads
  a cancellation only between the phases of a generation, before a sampling
  step and before the decode of each image: a load, the text encoder, one
  sampling step and the VAE decode of one image run to their end. Teardown waits up to 15 s for
  them, so **quitting during a large generation can delay the exit of the
  process by up to 15 s**. A phase that outlasts the bound costs the whole
  wait and still leaves everything allocated: Metal aborts as before, 15 s
  later. Measured with SD-Turbo (q8, 4 steps) on an M4 Max:

  | Size | One step, Metal | VAE decode, Metal | VAE decode, CPU |
  | --- | --- | --- | --- |
  | 512 × 512 | 0.3 s | 1.8 s | 6.7 s |
  | 640 × 640 | 0.5 s | 2.8 s | |
  | 768 × 768 | 0.7 s | 4.1 s | about 12 s |
  | 1024 × 1024 | 1.7 s | 7.4 s | |

  The decode scales with the pixel count, so on that machine the bound holds
  to about 1024 × 1024 with a factor of two to spare, and at 768 × 768 on a
  GPU up to three times slower. It is exceeded by larger images, by slower
  devices at those sizes, by a VAE decode on the CPU a little above
  768 × 768, and by a load that takes longer than 15 s. A host that knows its models
  sets its own bounds with `sd_dart_exit_set_wait_ms`; passing 2000 for both
  restores a 2 s limit for every call.
- **Upstream calls on a tracked context are not waited for.** A raw
  `sd_generate_image`, `generate_video` or `adetail_image` on a context from
  `sd_dart_ctx_create_v2` is a use after free at exit. Native callers bracket
  such a call with `sd_dart_exit_call_begin` and `_end`; Dart callers cannot,
  because a killed isolate never reaches the end.
- **Frees at exit anywhere but on Apple platforms.** The abort is
  ggml-metal's. On Linux `exit()` frees nothing, and on Android and Windows
  nothing runs at exit: there teardown runs only when a native host calls it.
- **Threads that teardown blocked stay blocked.** A static destructor or
  `atexit` handler of another library that joins one hangs the exit.

#### Exit on Linux

On Linux, Android excepted, owned statics stay alive until the process is
gone. Once the GPU driver has been discovered, the wrapper registers an exit
handler ahead of the driver's earlier handlers. It requests cancellation and
waits for guarded GPU generation, model creation, upscaling and frees on other
threads. The wait uses `sd_dart_exit_set_wait_ms` (15 seconds for work by
default). CPU-only generation and upscaling do not hold it up. The handler
frees nothing and leaves exit status, host callbacks and libc stream flushing
to the host. Guarded work started after the handler begins returns
`SD_STATUS_BUSY`.

The first GPU discovery can still race C exit() while the driver opens, and
the process can then crash or hang.
Query devices before starting workers to avoid that window. Raw upstream
calls bypass the wait. If it expires while a worker still uses the driver,
driver teardown may race that worker.

For orderly shutdown, stop new work, join workers and shut down Dart isolates
or the Flutter engine. Await each isolate's exit and native finalizers.
Explicit teardown parks later guarded calls and can deadlock if it runs
before workers join. Direct C exit() with live Dart isolates can still abort
the VM ([#977](https://github.com/leehack/llamadart/issues/977)). The Linux wait
does not govern BLAS or Dart VM teardown. musl remains unqualified.

A context on a hardware GPU must be freed before C exit begins, or from an exit
handler registered after the first load and generation on that device. The
driver registers its own exit handlers while it loads and builds its first
pipelines, and a handler registered earlier runs after them: a free from it calls into a driver that has already torn itself down. On
an NVIDIA L4 (driver 580.196.07, Vulkan) the `join-idle` scenario, which frees
from such a handler, died with SIGSEGV in 3 of 3 runs, in
`ggml_vk_command_pool_cleanup`, calling an address no library maps any more.
`join-idle-late`, the same host with its handler registered after the load and a generation, and
every other Linux scenario exited cleanly there. `SD_REQUIRE_VULKAN_EXIT=1`
makes the exit tests require that on a hardware GPU.

The earlier Linux handler was removed because it skipped host callbacks via
`_exit` and could deadlock by flushing a stream before the host handler
released its lock. The GPU wait returns to libc for the remaining handlers
and normal flushing. The native tests exercise those guarantees, including
the FILE-lock case.

The [L4 investigation](https://github.com/leehack/llamadart/issues/3411)
reproduced driver shutdown racing Vulkan text-to-image in Dart and C++
(3/3 each) and model loading (9/9). Stopping the worker before the driver's
handlers ran avoided those crashes within the wait.

`tests/test_exit_teardown.py` runs the registry against stand-ins for
upstream, also under AddressSanitizer and ThreadSanitizer.
`tests/test_exit_teardown_runtime.py` runs it against a built macOS runtime
and a real `sd_ctx_t`, on Metal and on the CPU: the test writes a 12 MB
PixArt model itself, so CI needs no download. Against a built Linux runtime
(`SD_EXIT_TEARDOWN_TARGET`) its own scenarios, exits during a load, a
generation and an upscale among them, must preserve host callbacks and native
cleanup ordering on the CPU; what a Vulkan
target does on its first Vulkan device, Mesa lavapipe in CI, is reported and
not failed. Where no Metal residency set is
live, as on GitHub's macOS runners, an untracked context exits cleanly and the
Metal abort is not exercised; there the test shows each free through the
allocator instead. Those runners also crash in ggml-metal when their virtual
GPU computes, so on Metal the test only loads models there and runs the
scenarios that need a generation on the CPU. It does the same on any machine
whose default device cannot generate and says so in one line; set
`SD_REQUIRE_METAL_GENERATION=1` on a Mac to make that a failure instead.

### GPU device memory

```c
typedef struct {
    uint64_t total_bytes;
    uint64_t free_bytes;
    int32_t type;           // an sd_dart_gpu_device_type
    char name[64];          // as in sd_list_devices() and the backend context option
    char description[256];
} sd_dart_gpu_device_memory_t;

int32_t sd_dart_gpu_device_count(void);
int32_t sd_dart_gpu_device_memory(int32_t device_index, sd_dart_gpu_device_memory_t* out);
```

A caller that refuses a model which does not fit needs the memory of the GPU
the model would load on, before it loads it. Upstream's API has no such
figure, and host memory is the wrong one for a discrete GPU.

| Function | Behavior |
| --- | --- |
| `sd_dart_gpu_device_count` | Number of GPU devices, discrete and integrated, or `SD_DART_GPU_NO_BACKEND`. They are numbered from 0 in the order `sd_list_devices` lists them, which has other devices, such as the CPU, in between. |
| `sd_dart_gpu_device_memory` | Writes the memory, type, name and description of a device to `out` and returns `SD_DART_GPU_OK`. `SD_DART_GPU_DEFAULT_DEVICE` (-1) is the device a context without a `backend` uses: the first discrete GPU, or else the first integrated one; upstream's `SD_VK_DEVICE` environment variable is not read. Any other status leaves `out` as it was. Each call asks the device again. |

| Status | Value | Meaning |
| --- | --- | --- |
| `SD_DART_GPU_OK` | 0 | |
| `SD_DART_GPU_INVALID_ARGUMENT` | -1 | A null `out`, or a negative index other than the default device. |
| `SD_DART_GPU_NO_BACKEND` | -2 | The library was built without a GPU backend, as the CPU targets are. |
| `SD_DART_GPU_NO_DEVICE` | -3 | The library has a GPU backend, but no such device: none was found, or the index is past the last one. |
| `SD_DART_GPU_UNAVAILABLE` | -4 | The device is there, but the backend reports a total of 0 or failed to answer. |

The figures are ggml's (`ggml_backend_dev_memory`), the ones
stable-diffusion.cpp's own automatic fit works with:

| Device | `total_bytes` | `free_bytes` |
| --- | --- | --- |
| Vulkan, discrete (`SD_DART_GPU_DEVICE_DISCRETE`) | The heaps flagged device-local, added up. | With `VK_EXT_memory_budget`, the budget of those heaps less what this process uses of them: the driver's estimate of what the process can still allocate, which reflects other processes. Without the extension, the heap sizes, so `free_bytes == total_bytes`. |
| Vulkan, integrated (`SD_DART_GPU_DEVICE_INTEGRATED`) | Every heap, added up. | The same, over every heap. |
| Metal (`SD_DART_GPU_DEVICE_DISCRETE`) | `recommendedMaxWorkingSetSize` | That less `currentAllocatedSize`, which counts this process only. |

- **Integrated GPUs share host memory.** Their heaps are system memory, and a
  driver that exposes it as more than one heap counts it more than once, so
  the host's available memory is a second limit there. Apple GPUs report as
  discrete although their memory is unified: the working set is a share of
  physical memory, 51.8 of 64 GiB on an M4 Max.
- **Never more free than total, never a wrapped value.** ggml-vulkan subtracts
  use from budget per heap in unsigned arithmetic. Use above the budget reads
  as 0 free bytes here.
- **`free_bytes` is what is free now, not what is left once the loaded
  contexts are in use.** stable-diffusion.cpp moves a context's weights to the
  device when they are first used, unless `eager_load` is set.
  Measured with SDXS on Metal:

  | `eager_load` | After `sd_dart_ctx_create_v2` | After the first generation | After `sd_dart_exit_free` |
  | --- | --- | --- | --- |
  | `false`, the default | unchanged | -650 MiB | restored |
  | `true` | -652 MiB | -652 MiB | restored |

  What a generation computes in is allocated while it runs. Upstream's API
  reports neither what a context will take nor what it holds, and the wrapper
  adds no such figure: a caller that admits a second model against
  `free_bytes` sets `eager_load`, or keeps count of what it has loaded.
- **No context and no model, but the first call initializes the devices.** It
  registers ggml's backends, as `sd_list_devices` does. On Vulkan that creates
  the instance. Metal loads the embedded precompiled shaders on macOS 14 and
  iOS 17 or later. macOS 13.3 and iOS 16.4 use the embedded shader source,
  as do newer systems if Metal rejects the library or the GPU needs missing
  BF16 kernels. Set `SD_DART_METAL_FORCE_SOURCE=1` before the first call to
  exercise the source path. Keep the first call off the UI thread because
  compiling the fallback can take several seconds. A later call takes about
  a microsecond. GPU capability probes for the Metal tensor API can still
  compile small shaders. The first model load can compile upstream's separate
  INT8 library (59 ms measured on an iPhone 16 Pro).
- **The default device ignores `SD_VK_DEVICE`.** Upstream uses the Vulkan
  device of that number for a context without a `backend`, and falls back
  when the device does not initialize, which a query cannot know without
  initializing it. A caller that sets the variable asks for that device by
  its index.
- **Any thread, any time before teardown.** [Exit teardown](#exit-teardown)
  waits for a query in flight, also when nothing is tracked, with the bound
  of a load (15 s by default), and a query blocks after teardown. Past the
  bound the exit goes on under the query, as it would without the registry.
- **Whether `free_bytes` is a live figure is not reported.** On Vulkan that
  depends on `VK_EXT_memory_budget`, which ggml checks without exposing the
  result. Without it the check a caller makes is against the device's size.

`tests/test_device_memory.py` runs the exports against a stand-in for ggml's
device registry, and `tools/smoke_test.py` compares them with `sd_list_devices`
on each built runtime: CI does that on Mesa lavapipe for Vulkan, on the macOS
runners' virtual GPU for Metal, and on the CPU targets for
`SD_DART_GPU_NO_BACKEND`. No hardware Vulkan device was tried.

### Graph splitting

```c
void sd_dart_graph_split_set_threshold(uint64_t elements);
uint64_t sd_dart_graph_split_threshold(void);
uint64_t sd_dart_graph_split_cuts(void);
```

A GPU that runs one command buffer longer than its watchdog allows resets, and
the generation fails: the iPhone 16 Pro's A18 Pro does this in the full-VAE
decode of SD-Turbo
([llamadart #1047](https://github.com/leehack/llamadart/issues/1047),
[#42](https://github.com/leehack/stable-diffusion-native/issues/42)). The
library installs upstream's `sd_set_backend_eval_callback` so that the backend
call ends after every graph node whose element count, with its inputs', is at
least the threshold. Each heavy node then runs in a command buffer of its own.

| Function | Behavior |
| --- | --- |
| `sd_dart_graph_split_set_threshold` | Sets the threshold in elements. 0 disables the element rule. Callable from any thread. |
| `sd_dart_graph_split_threshold` | The threshold in effect. |
| `sd_dart_graph_split_cuts` | Cuts made since the process started, including the Vulkan attention cuts, so a caller can tell that splitting happened. |

- **Default.** 2^26 elements in a Metal build for iOS, 0 elsewhere, where
  the element rule installs no callback. Vulkan also uses the attention bound below.
- **Installation.** `sd_dart_ctx_create_v2` and `sd_dart_generate_image_v2` install
  the callback once when the threshold is nonzero; it stays registered, and
  a later threshold of 0 disables the element rule for new graphs.
- **Conflicts.** Upstream has one such callback, so installing it replaces
  another, such as importance-matrix collection, and upstream ignores it with
  several devices.
- **Results.** The CPU image is identical. On Metal, ending a buffer can change
  float rounding by a few 8-bit levels.

#### Attention submission bound

Vulkan can batch enough attention work into one submission to trip the Windows
GPU watchdog ([#112](https://github.com/leehack/stable-diffusion-native/issues/112),
[llamadart #3457](https://github.com/leehack/llamadart/issues/3457)). Flash
attention splits query rows into pieces targeting 128 GFLOP or less, with at
least one row per piece. Flash splitting supports per-key broadcast masks like
Chroma's DiT mask and masks with one row per query. Tiled flash attention is
counted as built. Regular attention keeps upstream's query pieces and mask
handling. With flash attention off, a masked score matrix can exceed the
device's buffer limit and run on the CPU. Flash attention avoids materializing
that score matrix.

The runtime installs a graph callback when flash attention totals at least
120 GFLOP, one regular attention piece reaches 120 billion work units, or
regular attention in the graph totals 1 trillion work units. A regular piece's
work is the larger of its FLOP count and 256 times its number of score elements.
The callback charges work as each score matmul, softmax and value matmul is
submitted. It ends the submission when the combined work reaches 120 billion.

Graphs below those thresholds keep their extension kernel fusion. This includes
SDXL denoising at 1024 with unbatched CFG and flash attention off, and FLUX.2
klein 4B denoising at 512 with flash attention off. The klein 9B graph at 512
totals about 1,237 billion units and crosses the regular attention threshold.

When cuts disable extension fusion, compute buffers can grow. With 512 text
tokens, no-weight masked Chroma plans on CPU grew by 54 MiB at 1024 and 114 MiB
at 1536. Lavapipe kept those attention stages on the CPU and planned the same
Vulkan compute allocation at both sizes.

For square untiled SD VAE decodes, the callback activates around 704×704 on
Vulkan. The VAE keeps its upstream attention nodes. One large VAE matmul took
about half a second on the measured T4 and can still exceed the watchdog delay
on a slower integrated GPU. The callback cuts between nodes at their existing
boundaries. A separately registered callback takes precedence over these cuts.

`tests/test_graph_split_runtime.py` generates with the tiny test model at
several thresholds on the CPU and on each GPU. Whether the split clears the
watchdog on an iPhone is decided by device runs in llamadart, not by this
repository's tests.

### Log forwarding

```c
void sd_dart_log_enable(void);
void sd_dart_log_set_level(int32_t level);
uint64_t sd_dart_log_read(uint64_t after, char* text, size_t capacity,
                          int32_t* level, size_t* length);
uint64_t sd_dart_log_dropped(void);
size_t sd_dart_last_error(char* text, size_t capacity);
```

Upstream's `sd_set_log_callback` calls back on whichever thread logs, the
model loader's own threads among them, with a text that is only valid during
the call. A managed runtime cannot take that call, for the reasons given for
progress above. Without a callback the messages go nowhere, and a load that
fails returns `NULL` and nothing else. So the library copies each message into
a buffer of its own, and the caller reads the messages whenever it likes.

| Function | Behavior |
| --- | --- |
| `sd_dart_log_enable` | Records log messages for every later call in the process, ggml's included. Idempotent; when it returns the recorder is registered. |
| `sd_dart_log_set_level` | The lowest `sd_log_level_t` recorded, `SD_LOG_INFO` by default; `SD_LOG_ERROR + 1` records nothing. A message below the level gets no sequence. |
| `sd_dart_log_read` | Copies the oldest message with a sequence greater than `after` into `text`, at most `capacity` - 1 bytes and a NUL, and returns its sequence, or 0 if there is none. `level` and `length`, if not `NULL`, receive its `sd_log_level_t` and the bytes of the whole text. Removes nothing. |
| `sd_dart_log_dropped` | Number of messages that left the buffer newer than every message a read had returned by then. |
| `sd_dart_last_error` | Copies the `SD_LOG_ERROR` messages recorded, by any thread, while the calling thread's most recent `sd_dart_ctx_create_v2` or `sd_dart_generate_image_v2` ran, joined by `\n`, and returns the bytes of the whole text: 0 when that call logged no error. |

A message is the text upstream passes to its callback, without the line break
at its end: `<file>:<line> - <text>` for stable-diffusion.cpp and
`ggml - <text>` for ggml. For a model file that does not exist,
`sd_dart_last_error` returns:

```text
model_loader_files.cpp:25   - cannot inspect model source '/models/missing.gguf': No such file or directory
diffusion_engine.cpp:727  - init model loader from file failed: '/models/missing.gguf'
diffusion_engine.cpp:992  - get sd version from file failed: '/models/missing.gguf'
```

What is guaranteed:

- **Nothing changes for a process that does not enable it.** Messages are
  dropped as before, and ggml prints its own to stderr until the first
  context exists.
- **Every message, in order, with its level.** Messages are numbered from 1 in
  the order they were recorded, by whichever thread, and each is whole. A
  buffer of `SD_DART_LOG_TEXT_SIZE` (4096) bytes holds any of them; upstream's
  longer ones are cut to fit, between two UTF-8 sequences.
- **Bounded memory.** The library keeps the most recent messages that fit in
  256 KiB, about 2500 lines of 100 bytes, and the 32 most recent errors of up
  to 511 bytes: 272 KiB of zero-filled memory, used only once enabled. A load
  of SDXS logs 42 messages at `SD_LOG_INFO` (3.3 KB) and 74 at `SD_LOG_DEBUG`.
- **Overflow is visible.** When the message after `after` is gone, the
  sequence returned is not `after + 1`, which tells a reader how many it
  missed, and `sd_dart_log_dropped` counts them. For a caller that never reads,
  that count is everything that left the buffer.
- **The logging thread allocates nothing and waits for nothing but one copy.**
  The buffer is held for the copy of a single message, by a reader as by a
  writer, and the errors that `sd_dart_last_error` returns are behind a flag
  of their own, so a failed call's reason never waits behind the other
  messages or their reader. A thread waits at most 100 ms for either: longer
  than that only a holder takes that the scheduler keeps off its processor,
  or one that died, as `ExitProcess` ends threads on Windows. A logging
  thread then loses its message, which `sd_dart_log_dropped` counts, and the
  ones after it do not wait.
- **Texts are cut between two UTF-8 sequences**, by the library's limits and
  by the caller's `capacity` alike.
- **Nothing to undo, and valid during exit.** No call is needed when the
  caller goes away. The state is never destroyed, so logging and reading stay
  valid while `exit()` runs, during exit teardown and after it; reading and
  `sd_dart_last_error` never block after teardown.

What is not:

- **A copy on stderr.** Once enabled, nothing recorded is printed, also not
  what ggml used to print before the first context existed, such as the lines
  of Metal's device initialization. A caller that wants the messages on stderr
  prints what it reads. What a ggml backend writes to stderr itself, not
  through ggml's log, still goes there.
- **Which call a message belongs to.** Messages are process-wide, as upstream's
  callback is. `sd_dart_last_error` narrows that down by time only: it includes
  the errors that another thread's call logged while this one ran.
- **A reason for every failure.** It is what upstream logged at `SD_LOG_ERROR`.
  A file in the wrong role, such as a full model given as the only VAE, gets
  one line, `get sd version from file failed: ''`. An empty last error does
  not prove that nothing was logged either: an error whose thread could not
  get the errors' flag within 100 ms is not kept there.
- **A last error on another thread.** It belongs to the thread that made the
  call: read it there, before that thread's next load or generation. A Dart
  isolate stays on its thread between two native calls that no asynchronous
  gap separates.
- **A registration that survives `sd_set_log_callback`.** The first
  `sd_dart_log_enable` call registers the recorder there and with ggml's log.
  Neither is synchronized, so make the call before another thread starts a
  load, a generation or a device query (`sd_list_devices`,
  `sd_dart_gpu_device_count`, `sd_dart_gpu_device_memory`), which logs through
  ggml for as long as it runs. A later `sd_set_log_callback` call replaces the
  recorder, and `sd_dart_log_enable` does not register it again.

To follow the log, read on a timer and once more when a call has returned:

```c
char text[SD_DART_LOG_TEXT_SIZE];
int32_t level;
uint64_t next;
while ((next = sd_dart_log_read(after, text, sizeof(text), &level, NULL)) != 0) {
    /* next - after - 1 messages were lost if next != after + 1 */
    after = next;
}
```

`tests/test_log.py` runs the recorder against stand-ins for upstream and ggml,
also under AddressSanitizer and ThreadSanitizer: messages from several threads
at once, overflow, and logging and reading while `exit()` runs.
`tests/test_exit_teardown.py` and `tests/test_exit_teardown_runtime.py` add a
load that fails for three reasons, a recorder that is read through exit
teardown, and a Dart VM that polls it while worker isolates are killed.
`tools/smoke_test.py` loads a missing model file on each built runtime.

## Build

```bash
git submodule update --init --recursive
python3 tools/build.py list
python3 tools/build.py build --target macos-arm64
python3 tools/validate_artifacts.py
python3 tools/smoke_test.py macos-arm64 --expect-device MTL
python3 tools/package_release.py --tag v0.1.0
```

Apple builds need Xcode's Metal compiler. If `xcrun -sdk macosx metal --version`
reports a missing toolchain, install it with `xcodebuild -downloadComponent MetalToolchain`.

Linux Vulkan builds need `libvulkan-dev`, `glslc` and `spirv-headers`; Windows
Vulkan builds need the LunarG Vulkan SDK. Android builds need the NDK (`ANDROID_NDK_HOME`, or the newest NDK under
`ANDROID_HOME`). `build --target all-host` builds every target the current host
supports.

Outputs:

- `bin/<target>/lib/`: stripped runtime library and, on Windows, the app-local
  Visual C++ DLLs.
- `bin/<target>/symbols/`: unstripped library for crash symbolication.
- `bin/<target>/include/`: `stable-diffusion.h` and `sd_dart_wrapper.h`.
- `bin/<target>/build-info.json`.
- `dist/`: release archives, `manifest.json`, `SHA256SUMS`.

## Apple XCFramework

`package_release.py --apple-xcframework` also wraps the Apple targets in
`stable_diffusion.xcframework` for a Swift Package Manager `binaryTarget`:

| Slice | Targets | Minimum |
| --- | --- | --- |
| `ios-arm64` | `ios-arm64` | iOS 16.4 |
| `ios-arm64_x86_64-simulator` | `ios-arm64-sim`, `ios-x64-sim` | iOS 16.4 |
| `macos-arm64_x86_64` | `macos-arm64`, `macos-x64` | macOS 13.3 |

Each framework exports only the `SD_API` symbols and has a `stable_diffusion`
module map. Its Info.plist minimum OS (`MinimumOSVersion` on iOS,
`LSMinimumSystemVersion` on macOS) is read from the binary's
`LC_BUILD_VERSION`, so App Store validation sees matching values. Each
framework embeds a `PrivacyInfo.xcprivacy` that declares its required-reason
API use; `validate` fails when a slice lacks it or when its categories differ
from the APIs the binary imports (see
[`docs/apple_privacy_manifest.md`](docs/apple_privacy_manifest.md)). The
per-target Apple runtime archives are bare dylibs and carry none. The
frameworks are unsigned; Xcode signs them when it embeds them. The zip is
reproducible from the same slices, and its `sha256` in `manifest.json` is the
SwiftPM checksum (`swift package compute-checksum`).

```bash
python3 tools/apple_xcframework.py build --tag v0.2.0 --dist dist
python3 tools/apple_xcframework.py validate dist/stable-diffusion-native-apple-xcframework-v0.2.0.zip
python3 tools/apple_xcframework.py consumer dist/stable-diffusion-native-apple-xcframework-v0.2.0.zip
```

`consumer` links the zip into `tests/swiftpm_consumer` the way the `llamadart`
Flutter companion does (a dynamic library that re-exports the framework), runs
the macOS probe and builds the iOS device and simulator slices.

## Upstream qualification

The candidate pins `master-1236-da52b0f` and ggml `5db9ef67`.
Upstream's opaque C API replaces the public context, generation and image
structs. Consumers need bindings from this artifact's headers. Use
`sd_result_get_image_count()` and `sd_result_get_image()` to read borrowed
U8 `[C,W,H]` tensors from an owned image result. Generation metadata can
contain prompts and model paths.

The [carry inventory](patches/README.md) records the changes applied to each
target. The Apple host-buffer allocator backports are retired: the pinned ggml
has the same `vm_allocate` code, and
[the physical iOS comparison](docs/upstream_1236_qualification.md) passed.
Metal builds keep the unbatched CFG guard for the
[batch-2 GROUP_NORM defect](https://github.com/leejet/stable-diffusion.cpp/issues/2149).

[FLUX.2 klein 4B](docs/flux2_klein_qualification.md),
[Chroma1-HD Q4_K_M](docs/chroma1_hd_qualification.md) and
[PixArt-Σ XL-2 1024-MS](docs/pixart_sigma_qualification.md) record macOS arm64
Metal text-to-image on the published `v0.5.0-6` runtime.

Earlier qualification records cover
[1104](docs/upstream_1104_qualification.md),
[1017](docs/upstream_1017_qualification.md) and
[982](docs/upstream_982_qualification.md).

### VRAM-budget load safety

A nonempty `max_vram` requires `auto_fit=true` and an empty
`params_backend`. On an integrated-only GPU it also requires an explicit
`backend`. Guarded creation checks these conditions before component
preparation and returns `SD_STATUS_UNSUPPORTED` with a diagnostic when
they are violated. [Owner #34](https://github.com/leehack/stable-diffusion-native/issues/34)

On Apple, auto-fit places eligible GPU components on disk, lowest priority
first, when the GPU and RAM budgets cannot hold the plan. The fallback
keeps model read-ahead off for that plan. A component placed on disk stays
there for the life of the context, even if memory frees up later. Other
platforms never place weights on disk automatically.

## Changes in v0.5.0 since v0.4.0-5

- The context creation and image generation exports are replaced:

  | Removed | Replacement |
  | --- | --- |
  | `sd_dart_new_sd_ctx` | `sd_dart_ctx_create_v2` |
  | `sd_dart_new_sd_ctx_intrinsic_tiny_v1` | `sd_dart_ctx_create_intrinsic_tiny_v2` |
  | `sd_dart_generate_image` | `sd_dart_generate_image_v2` |
  | `sd_dart_generate_image_required_loras_v1` | `sd_dart_generate_image_required_loras_v2` |

- The plain image export refuses an unreadable, target-less or unmatched LoRA
  adapter.
- Both image exports refuse TAESD-only adapters.
- Explicit `merge` into an FP8 layout the runtime cannot write returns an error.
- Auto-fit places weights on disk only on Apple, and reads no model ahead for
  such a plan. v0.4.0-5 also used disk on other GPU platforms.

## Release

Run the `Native Build & Release` workflow with a tag such as `v0.1.0`. Tags are
`vMAJOR.MINOR.PATCH`, with an optional `-N` rebuild counter starting at 1
(`v0.1.0-2`). Each release records the upstream commit in `manifest.json`.

Set `publish=false` to prepare and validate all platform archives and the Apple
XCFramework without creating a tag or GitHub release. The workflow uploads
`stable-diffusion-native-<tag>` as a run artifact retained for 14 days. Build
and packaging jobs have read-only repository permissions; only the separate
publication job has write permission, and it is skipped in preparation mode.
Preparation is the default (`publish=false`). To publish a previously qualified
artifact, dispatch the same workflow **on `main`**, setting `prepared_run_id`,
`expected_source_sha` (the full owner commit), `manifest_sha256` (the SHA256 of
its exact `manifest.json`), the same `tag`, and explicitly `publish=true`.
Replay skips every build and packaging job. It requires a successful
`workflow_dispatch` of this repository's release workflow on `main`, verifies
its source against current main history and the upstream gitlink, and checks
the unexpired named artifact, complete target inventory and every archive's
size/checksum. The publisher verifies the bytes again after the job transfer.
The prepared run's source, rather than the later publisher commit, becomes
the release tag. Future manifests also record that owner source in `source`;
older manifests bind it through the trusted run and upstream gitlink.

A replay with `publish=false` performs the same read-only verification. For
example, after qualification (replace the digest with its recorded value):

```bash
gh workflow run native_release.yml -R leehack/stable-diffusion-native --ref main \
  -f tag=v0.3.0-2 -f prepared_run_id=41540643141 \
  -f expected_source_sha=1c1f03bbb4578c3fbf80a96ad90718ba78a09407 \
  -f manifest_sha256="$QUALIFIED_MANIFEST_SHA256" -f publish=false -f prerelease=true
```

The artifact retention window is 14 days; an expired or missing artifact fails
closed and needs a new preparation and qualification. Existing tags or releases
also fail closed. Same-tag runs are serialized, and publication atomically
creates a new tag before creating the release and uploading assets, with no
overwrite option. A failure after tag creation may leave a partial tag/release;
inspect it before an explicit recovery. A rerun never silently replaces it.
An explicit `publish=true` without a prepared run retains the original
build-and-publish mode.

Archive names:

- `stable-diffusion-native-runtime-<target>-<tag>.tar.gz`
- `stable-diffusion-native-symbols-<target>-<tag>.tar.gz`
- `stable-diffusion-native-apple-xcframework-<tag>.zip`

## License

MIT. Release archives include the stable-diffusion.cpp and ggml licenses.

### Intrinsic tiny-decoder policy

`sd_dart_ctx_create_intrinsic_tiny_v2()` requires intrinsic SDXS (512-DS or
09) decoding and refuses external VAE and TAESD options. It checks the
candidate before component preparation, including when a checkpoint is
replaced on disk. Checked model-option replacement refuses an incompatible
candidate immediately. An unchecked replacement is checked before the next
generation. A refusal returns `SD_STATUS_UNSUPPORTED`; the wrapper records
the reason in `sd_dart_last_error()`.
[Consumer requirement](https://github.com/leehack/llamadart/issues/1047)

### Required LoRAs

Both image generation exports refuse an unreadable, target-less or
unmatched adapter. Each targeted diffusion or text-encoder component must
have a matching weight. TAESD-only adapters are refused in every apply mode.
So are adapters that need a weight stored as an integer, or as another type
ggml cannot compute with; the error names the file, type and tensor. Integer
`alpha` and `scale` values are fine.
Explicit `merge` refuses FP8 layouts the runtime cannot write back into.
Use `auto` for upstream's backend-dependent selection between `merge` and
`forward`.

`sd_dart_generate_image_required_loras_v2()` additionally refuses a
shape-incompatible adapter that applies no tensor, and a high-noise adapter
that image generation would skip. The caller's path appears on a
`required LoRA` line in `sd_dart_last_error()`. A cached compatible merge
can satisfy later calls. The required export needs a reusable context.
[Consumer requirement](https://github.com/leehack/llamadart/issues/1223)
