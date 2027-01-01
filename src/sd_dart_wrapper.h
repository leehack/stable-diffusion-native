#ifndef SD_DART_WRAPPER_H
#define SD_DART_WRAPPER_H

#include "stable-diffusion.h"

#ifdef __cplusplus
extern "C" {
#endif

// Progress for callers that cannot give stable-diffusion.cpp a callback.
//
// Upstream progress callbacks run on the thread that is loading or
// generating, for as long as that call runs. A callback into a managed
// runtime, such as a Dart NativeCallable, cannot be made safe there: the
// runtime may already be shutting down, and waiting for a call in flight can
// deadlock it. Here the library records the reports itself and the caller
// reads them, in order, whenever it likes.

// One progress report: the arguments stable-diffusion.cpp passed to its
// progress callback. Reports are numbered from 1 in the order they were
// recorded; `sequence` is that number.
typedef struct {
    uint64_t sequence;
    int32_t step;
    int32_t steps;
    float time;
} sd_dart_progress_t;

// Enables recording sampling progress for contexts subsequently created by
// sd_dart_ctx_create_v2() and sd_dart_ctx_create_intrinsic_tiny_v2(). Call
// before creating the context. Idempotent.
SD_API void sd_dart_progress_enable(void);

// Copies the reports whose sequence is greater than `after` into `reports`,
// oldest first, at most `capacity` of them, and returns how many. If `latest`
// is not NULL it receives the sequence of the newest report recorded, 0 if
// there is none: a call with a `capacity` of 0 only asks for that.
//
// - The sequences of one call's reports are consecutive.
// - The library keeps the 4095 most recent reports. If more than that were
//   recorded since `after`, the older ones are gone and the first report
//   returned is not `after + 1`: that is how a caller sees that it fell
//   behind.
// - A call may return fewer reports than there are, also fewer than
//   `capacity`. The caller has them all once the last sequence it holds
//   equals `latest`.
//
// Callable from any thread at any time, also before
// sd_dart_progress_enable(). It takes no lock, makes no system call, never
// waits for a reporting thread and copies at most `capacity` + 4 reports, so
// it is safe as a Dart leaf call.
//
// Reports from all registered contexts go into one sequence. A report does not say which
// call made it. To follow one call, ask for `latest` before starting it and
// read from there.
SD_API size_t sd_dart_progress_read(uint64_t after,
                                    sd_dart_progress_t* reports,
                                    size_t capacity,
                                    uint64_t* latest);

// Exit teardown
//
// The library keeps a registry of live native objects and frees what is left
// of it when the process exits without freeing them itself, as a Flutter quit
// or hot restart does. ggml-metal aborts in its static destructor while any
// Metal buffer is still allocated, so teardown has to run before that
// destructor. On Apple platforms it runs during exit(), before the first
// static of this library is destroyed.
//
// On Linux, Android excepted, owned statics stay alive until the process is
// gone. After GPU discovery, a C exit() handler requests cancellation and
// waits up to work_wait_ms (15 s by default) for guarded model creation,
// generation, upscaling and frees on other threads. Work known to use only CPU does
// not hold up exit. Guarded work begun after the handler starts returns
// SD_STATUS_BUSY. The handler frees nothing and preserves normal host exit
// callbacks, stream flushing and exit status.
//
// C exit() during the first GPU driver discovery is outside the wait's
// coverage. Query the devices before starting workers to avoid that window.
// Raw upstream calls bypass the wait. If it expires, driver shutdown proceeds
// even if there is still work in flight. A direct C exit() with live Dart
// isolates can abort the VM independently (llamadart#977).
//
// For orderly shutdown, stop and join workers, then shut down Dart isolates
// or the Flutter engine and await native finalizers. Explicit teardown parks
// later guarded calls and can deadlock worker joins if it runs first.
//
// quick_exit() and _exit() run nothing. Apple automatic teardown and explicit
// sd_dart_exit_teardown() on every platform are unchanged.
//
// Context and upscaler creation through the wrapper track objects before
// returning. Native callers can also use sd_dart_exit_track().
//
// Teardown asks tracked contexts and upscalers to cancel their work, waits a
// bounded time for the calls in flight and then frees the tracked objects in
// sd_dart_exit_stage order, latest tracked first within a stage. If a call is
// still in flight when the wait ends, it frees nothing. With no call in
// flight it waits only until 250 ms have passed since the last one ended, the
// time a thread gets for the short calls that follow a call in flight. It
// does not wait at all when nothing is tracked and no call in flight is
// creating or freeing a tracked object or querying the devices:
// sd_dart_ctx_create_v2(), sd_dart_upscaler_create_v1(), sd_dart_exit_free(),
// sd_dart_gpu_device_count() and sd_dart_gpu_device_memory() are waited for
// whatever the registry holds.
//
// A call in flight is the time a thread spends inside one of those calls,
// sd_dart_generate_image_v2(), sd_dart_run_image_program_v1() or
// sd_dart_upscale_v1(), or between
// sd_dart_exit_call_begin() and sd_dart_exit_call_end().
//
// The wait ends when the calls do, and it has two bounds:
// - 15 s while a load, a generation or a device query is in flight, that is
//   sd_dart_ctx_create_v2(), sd_dart_generate_image_v2(),
//   sd_dart_upscaler_create_v1(), sd_dart_upscale_v1(), sd_dart_gpu_device_count()
//   or sd_dart_gpu_device_memory(). The first device query initializes the
//   device, as a load otherwise does; a later
//   one returns within microseconds. stable-diffusion.cpp
//   reads a cancellation only between the phases of a generation: before a
//   sampling step and before the decode of each image. A load, the text
//   encoder, a sampling step and the VAE decode of an image each run to their
//   end, and the decode alone takes seconds: with SD-Turbo on an M4 Max,
//   4.1 s for 768 x 768 pixels and 7.4 s for 1024 x 1024. So a process that
//   quits during a large generation can take that much longer to exit.
// - 2 s otherwise: for sd_dart_exit_free() and for calls marked with
//   sd_dart_exit_call_begin().
// A phase that outlasts its bound costs the whole wait and still leaves
// everything allocated: the process then exits as it would have without this
// registry, only that much later.
//
// Once teardown has begun, the objects a thread holds may be freed as soon as
// it has no call in flight. From then on, the end of a thread's outermost call
// in flight never returns to its caller. Neither does a function documented
// as "blocks after teardown" when it is called outside a call in flight;
// inside one it works as before, since teardown is waiting for that call. The
// thread that runs teardown is exempt: there, such a function returns without
// tracking, untracking or freeing anything. A thread blocked this way stays
// blocked until the process is gone, so a static destructor or atexit handler
// of another library that joins such a thread hangs the exit.
//
// A native call that is not a call in flight is not waited for. Teardown only
// allows a thread 250 ms after its last call in flight to finish what follows
// it, which covers short calls such as sd_get_model_version_name() after a
// load. A longer call on a tracked context that is not a call in flight, such
// as sd_generate_image() or sd_generate_video(), is a use after free wherever
// teardown frees, also where exiting with the context alive was harmless.
// Contexts created by sd_ctx_create() are not tracked, and exiting with one
// alive behaves as it did before this registry existed, except that on Linux
// exit() no longer destroys the statics of the library under a thread that
// is using one.

// Order in which exit teardown frees tracked objects: every object of a lower
// stage before any object of a higher one, so an object goes before the
// objects it uses.
enum sd_dart_exit_stage {
    // State that uses a context.
    SD_DART_EXIT_STAGE_CONTEXT_USER = 0,
    // sd_ctx_t and the other contexts of stable-diffusion.h.
    SD_DART_EXIT_STAGE_CONTEXT = 1,
    // What a context uses.
    SD_DART_EXIT_STAGE_RESOURCE = 2,
};

// Tracks `object` so that exit teardown frees it with `free_fn`, which
// teardown calls on the thread that runs exit(): pass a native function, never
// a callback into a managed runtime. Tracking an address again replaces its
// entry. Returns false for a null argument or an unknown stage. Blocks after
// teardown.
//
// For C and C++ callers. From Dart an object has to be tracked by the native
// call that creates it: an isolate that is killed during that call never
// reaches a later call that would track it.
SD_API bool sd_dart_exit_track(void* object, void (*free_fn)(void*), int32_t stage);

// Stops tracking `object` without freeing it. Returns whether it was tracked.
// Blocks after teardown.
SD_API bool sd_dart_exit_untrack(void* object);

// Stops tracking `object` and frees it with the function it was tracked with:
// sd_ctx_free() for a context from sd_dart_ctx_create_v2(). Does nothing when
// `object` is not tracked, so each tracked object is freed once, whether by
// this call or by teardown. Usable as a Dart NativeFinalizer callback. Blocks
// after teardown.
SD_API void sd_dart_exit_free(void* object);

// Number of tracked objects.
SD_API int32_t sd_dart_exit_tracked_count(void);

// Mark the start and end of a call in flight on the calling thread, for C and
// C++ callers of native functions that have no sd_dart_ wrapper. They nest.
// Each begin needs one end on the same thread: a thread that never reaches end
// keeps teardown from freeing anything. Do not call them from Dart, where an
// isolate that is killed during the native call in between never reaches end.
// begin blocks after teardown.
SD_API void sd_dart_exit_call_begin(void);
SD_API void sd_dart_exit_call_end(void);

// Sets how long teardown waits for calls in flight: `work_wait_ms` while a
// load, a generation or a device query is among them, `wait_ms` otherwise.
// Negative values are treated as zero. The defaults are 2000 and 15000. A host that would rather
// abort in ggml-metal than exit late passes one value for both.
SD_API void sd_dart_exit_set_wait_ms(int32_t wait_ms, int32_t work_wait_ms);

// Runs exit teardown now, frees included on every platform; later runs do
// nothing. Afterwards tracked objects are unusable and other threads that
// reach the functions above stay blocked, so call it only as the last step
// before the process exits and follow it directly with exit() or _exit() on
// the same thread. It is meant for native hosts. Do not bind it from Dart: a
// Dart program that returns from main after it waits forever for its blocked
// isolates.
SD_API void sd_dart_exit_teardown(void);

// Prepares diffusion, text encoders, decoder and configured ControlNet in a
// tracked call. With eager_load it also reads their weights. LoRAs, optional
// adapters, embeddings, a high-noise expert and preview-only TAESD stay lazy.
// run_once releases the prepared components and builds them again on use.
// A nonempty max_vram requires auto_fit, no params_backend and an explicit
// backend on an integrated-only GPU. Metal builds force unbatched CFG.
// On failure, clears ctx_out and records a diagnostic in sd_dart_last_error().
// Free a returned context with sd_dart_exit_free(). Blocks after teardown.
SD_API sd_status_t sd_dart_ctx_create_v2(const sd_ctx_opt_t* options, sd_ctx_t** ctx_out);

// As above, requiring intrinsic SDXS decoding with no external VAE or TAESD.
// The policy also applies on model refresh and replacement.
SD_API sd_status_t sd_dart_ctx_create_intrinsic_tiny_v2(const sd_ctx_opt_t* options,
                                                       sd_ctx_t** ctx_out);

// Whether create prepared a ControlNet. Returns false for an untracked or
// freed context. Reads only the wrapper registry.
SD_API bool sd_dart_ctx_has_control_net_v2(const sd_ctx_t* ctx);

// Generates inside a tracked call. The caller owns the result and frees it
// with sd_result_free(). The result is independent of the context and options.
// Failure clears result_out. A Metal command-buffer failure also poisons the
// context: free it and create a new one before generating again. Concurrent
// generations overlapping a backend failure are conservatively refused.
SD_API sd_status_t sd_dart_generate_image_v2(sd_ctx_t* ctx,
                                            const sd_img_gen_opt_t* options,
                                            sd_result_t** result_out);

// As above, but fails when any requested LoRA changes no weight, including
// high-noise LoRAs that image generation would skip. The diagnostic names
// the required LoRA. Unsupported with run_once.
SD_API sd_status_t sd_dart_generate_image_required_loras_v2(sd_ctx_t* ctx,
                                                           const sd_img_gen_opt_t* options,
                                                           sd_result_t** result_out);

// Owner programs
//
// A fixed set of embedded DGL programs that run on a loaded context's own
// components. The caller chooses a program and names its inputs; it supplies
// no program text.
enum sd_dart_program_t {
    // Text to image as sd_generate_image() does it for a plain request.
    // Model families sd1 and pixart.
    SD_DART_PROGRAM_PLAIN_TXT2IMG = 0,
    // IP-Adapter image-prompt conditioning, model family sd1.
    SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG = 1,
    // IP-Adapter Plus with penultimate ViT-H/14 states, model family sd1.
    SD_DART_PROGRAM_IP_ADAPTER_SD1_PLUS_TXT2IMG = 2,
};

enum sd_dart_program_input_kind_t {
    SD_DART_PROGRAM_INPUT_STRING = 0,
    SD_DART_PROGRAM_INPUT_INT = 1,
    SD_DART_PROGRAM_INPUT_FLOAT = 2,
    SD_DART_PROGRAM_INPUT_TENSOR = 3,
};

// One named input. Only the field of its kind is read: `string`, `integer`,
// `number`, or `tensors[0]` with a `tensor_count` of 1. The call copies
// strings and retains tensors.
typedef struct {
    const char* name;
    int32_t kind;  // sd_dart_program_input_kind_t
    const char* string;
    int64_t integer;
    double number;
    const sd_tensor_t* const* tensors;
    size_t tensor_count;
} sd_dart_program_input_t;

// Every program requires prompt (string), width and height (int, 64 to 4096,
// multiples of what the model needs), steps (int, 1 to 200), seed (int, 0 or
// more), cfg_scale (float, 0 to 100), method and scheduler (string) and eta
// (float, 0 to 100). negative_prompt (string) is optional. The IP-Adapter
// programs also require ip_vision_path and ip_adapter_path (string),
// ip_reference (U8 RGB tensor [3, width, height], each side at most 4096) and
// ip_strength (float, 0 to 2). A reference more than four times as long as it
// is wide, or the reverse, is cropped to that ratio around its middle.

// SD_STATUS_OK when the program compiles on this runtime,
// SD_STATUS_INVALID_ARGUMENT for an unknown id. Loads no model. Blocks after
// teardown.
SD_API sd_status_t sd_dart_program_status_v1(int32_t program);

// Runs a program inside a tracked call, with the progress, cancellation, busy
// refusal, exit wait, failure state and result ownership of
// sd_dart_generate_image_v2(). Needs a context from sd_dart_ctx_create_v2().
// Returns SD_STATUS_UNSUPPORTED for a model family the program does not take
// and for a context with `embeddings`, which programs do not apply.
// Model files a program names are checked before they load, and again in the
// header each weight load reads. The context keeps the last adapter and vision
// encoder a run used and releases the others when it ends; while switching,
// both are loaded.
// Required-LoRA checks, the LoRA cache bound and previews do not apply.
// Failure clears result_out; see sd_dart_last_error(). Blocks after teardown.
SD_API sd_status_t sd_dart_run_image_program_v1(sd_ctx_t* ctx, int32_t program,
                                               const sd_dart_program_input_t* inputs, size_t input_count,
                                               sd_result_t** result_out);

enum sd_dart_preview_mode_t {
    SD_DART_PREVIEW_MODE_PROJ = 1,
};

enum { SD_DART_PREVIEW_MAX_BYTES = 262144 };

enum sd_dart_preview_read_status_t {
    SD_DART_PREVIEW_READ_EMPTY = 0,
    SD_DART_PREVIEW_READ_OK = 1,
    SD_DART_PREVIEW_READ_INVALID = -1,
    SD_DART_PREVIEW_READ_TOO_SMALL = -2,
};

typedef struct sd_dart_preview_opt_t {
    uint64_t request_id;
    int32_t mode;
    int32_t interval;
    uint32_t max_bytes;
} sd_dart_preview_opt_t;

typedef struct {
    uint64_t sequence;
    uint64_t dropped;
    int32_t step;
    int32_t steps;
    int32_t sample_pass;
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    size_t byte_size;
} sd_dart_preview_t;

// Issue a nonzero token for one generation. A caller uses each token once.
SD_API uint64_t sd_dart_preview_next_id(void);

// Whether this model emits RGB projection previews during image sampling.
SD_API bool sd_dart_ctx_supports_preview_v1(const sd_ctx_t* ctx, int32_t mode);

// As sd_dart_generate_image_v2(), with opt-in previews. Use a context from
// sd_dart_ctx_create_v2() or sd_dart_ctx_create_intrinsic_tiny_v2() and leave
// its progress registration under wrapper ownership. This call uses the
// context exclusively through return, except that cancellation may overlap.
// V1 accepts PROJ with interval >= 1 and records denoised frames only.
// Required LoRA enforcement is available only through
// sd_dart_generate_image_required_loras_v2().
// max_bytes == 0 selects the full cap. Larger values are clamped.
// Up to four requests can hold a slot concurrently. No callback enters Dart.
SD_API sd_status_t sd_dart_generate_image_preview_v1(sd_ctx_t* ctx,
                                                    const sd_img_gen_opt_t* options,
                                                    const sd_dart_preview_opt_t* preview,
                                                    sd_result_t** result_out);

// Copies only the latest frame, with a sequence greater than after_sequence.
// RGB bytes are interleaved in row-major order. Dropped counts unread frames
// replaced and frames rejected or skipped under contention. TOO_SMALL fills
// preview_out without copying pixels or consuming the frame. For a known
// request, EMPTY still reports sequence and dropped, even if a copy is in
// progress. Other fields are unspecified on EMPTY. An expired or unknown
// token returns EMPTY with zero metadata. Polling may continue after return
// until slot reuse. This call never waits or uses the context.
SD_API int32_t sd_dart_preview_read(uint64_t request_id,
                                   uint64_t after_sequence,
                                   sd_dart_preview_t* preview_out,
                                   uint8_t* pixels_out,
                                   size_t pixels_capacity);

// sd_cancel_generation() for a tracked context, callable from any thread while
// another one generates. Does nothing when `sd_ctx` is not tracked: one that
// sd_dart_exit_free() or teardown already freed, or one from sd_ctx_create().
// Never blocks, also after teardown.
SD_API void sd_dart_cancel_generation(sd_ctx_t* sd_ctx, enum sd_cancel_mode_t mode);

typedef struct {
    uint64_t id;
    int32_t scale;
    char architecture[32];
} sd_dart_upscaler_info_t;

typedef struct {
    uint64_t sequence;
    uint64_t upscaler_id;
    int32_t completed;
    int32_t total;
} sd_dart_upscaler_progress_t;

// Validates model metadata and tracks the upscaler before returning. Weights
// are read on first use. Free with sd_dart_exit_free(). Blocks after teardown.
// Clears upscaler_out on failure. See sd_dart_last_error() for diagnostics.
SD_API sd_status_t sd_dart_upscaler_create_v1(const sd_upscaler_opt_t* options,
                                              sd_upscaler_t** upscaler_out);

// Give this call exclusive use of the upscaler through return, except that
// cancellation and info queries may overlap. Blocks after teardown. The
// caller frees a successful result with sd_result_free(). On failure it clears
// result_out. See sd_dart_last_error() for diagnostics. A backend failure
// invalidates the upscaler; free it and create a new one.
SD_API sd_status_t sd_dart_upscale_v1(sd_upscaler_t* upscaler,
                                      const sd_upscale_opt_t* options,
                                      sd_result_t** result_out);

// Requests cancellation at tile or pass boundaries. Drop the handle from
// cancellers before freeing it because cancellation matches by address.
// An untiled CPU pass can outlast the 15 s teardown wait, so keep tiles small.
SD_API void sd_dart_upscaler_cancel_v1(sd_upscaler_t* upscaler);

// Copies cached metadata, including the stable ID for filtering progress.
// Read again after each upscale. If it selected no identifiable model, scale
// is zero and architecture is empty. False if untracked.
SD_API bool sd_dart_upscaler_info_v1(const sd_upscaler_t* upscaler,
                                     sd_dart_upscaler_info_t* out);

// Separate from sampling progress. Poll by sequence and filter by upscaler
// ID. Each tiled pass reports from zero through its total. Untiled passes
// emit no reports. The reader is safe as a Dart leaf call.
SD_API size_t sd_dart_upscaler_progress_read_v1(uint64_t after,
                                                sd_dart_upscaler_progress_t* reports,
                                                size_t capacity, uint64_t* latest);

// GPU device memory
//
// The total and the free memory of the GPU a model would load on, so that a
// caller can refuse a model that does not fit before it loads it. The figures
// are ggml's (ggml_backend_dev_memory), the ones stable-diffusion.cpp's own
// automatic fit works with:
//
// - Vulkan, discrete GPU: the heaps flagged device-local, added up. With
//   VK_EXT_memory_budget, `free_bytes` is the budget of those heaps less what
//   this process uses of them, which is the driver's estimate of what the
//   process can still allocate and so reflects other processes. Without the
//   extension it is the heap sizes: `free_bytes == total_bytes`.
// - Vulkan, integrated GPU: every heap, added up, in the same way. The heaps
//   are host memory that the device shares with the system, and a driver that
//   exposes that memory as more than one heap counts it more than once, so the
//   host's available memory is a second limit there.
// - Metal: `total_bytes` is the device's recommendedMaxWorkingSetSize, and
//   `free_bytes` is that less the device's currentAllocatedSize, which counts
//   the allocations of this process only. Apple GPUs report as
//   SD_DART_GPU_DEVICE_DISCRETE although their memory is unified.
//
// A budget that the driver reports below the current use reads as 0 free
// bytes, and `free_bytes` never exceeds `total_bytes`.
//
// `free_bytes` is what the device has free now, not what is left once the
// loaded contexts are in use. stable-diffusion.cpp moves a context's weights
// to the device when they are first used, unless the eager_load context option
// is set: without it `free_bytes` is the same after sd_dart_ctx_create_v2() as
// before and drops with the first generation, with it at the load (SDXS on
// Metal: by 650 MiB either way). What a generation computes in is allocated
// while it runs. Upstream's API reports neither what a context will take nor
// what it holds, so a caller that admits a second model against `free_bytes`
// sets eager_load, or keeps count of what it has loaded itself.
//
// The functions create no context and load no model. The first call registers
// ggml's backends, as sd_list_devices() does, and with that initializes the
// devices: on Vulkan it creates the instance, and on Metal it compiles the
// shader libraries, which takes about 50 ms when the system has them cached
// and took 16 s on an M4 Max and tens of seconds on GitHub's macOS runners
// when it had not. Make the first call on a thread that may wait that long,
// never on a UI thread. A later call returns within microseconds. They are callable
// from any thread, also while another one loads or generates.
//
// A query reads ggml's device registry, which exit() destroys, so exit
// teardown waits for one that is in flight, also when nothing is tracked,
// and a query blocks after teardown. The wait has the bound of a load, 15 s
// unless sd_dart_exit_set_wait_ms() changed it. Past that bound teardown
// frees nothing and the exit goes on under the query, as it would without
// the registry: the registry may then be destroyed while the query reads it.
// A first query on Metal that compiles its libraries can outlast the bound.

enum sd_dart_gpu_status {
    SD_DART_GPU_OK = 0,
    // A null `out`, or a negative `device_index` other than
    // SD_DART_GPU_DEFAULT_DEVICE.
    SD_DART_GPU_INVALID_ARGUMENT = -1,
    // The library was built without a GPU backend, as the CPU targets are.
    SD_DART_GPU_NO_BACKEND = -2,
    // The library has a GPU backend, but no such device: none was found, or
    // `device_index` is past the last one.
    SD_DART_GPU_NO_DEVICE = -3,
    // The device is there but its memory is not known: the backend reports a
    // total of 0, or it failed to answer.
    SD_DART_GPU_UNAVAILABLE = -4,
};

enum sd_dart_gpu_device_type {
    // A GPU with memory of its own.
    SD_DART_GPU_DEVICE_DISCRETE = 1,
    // A GPU that uses host memory.
    SD_DART_GPU_DEVICE_INTEGRATED = 2,
};

enum {
    // The device stable-diffusion.cpp uses when the backend context option names
    // none: the first discrete GPU, or else the first integrated one. The
    // SD_VK_DEVICE environment variable, with which upstream uses the Vulkan
    // device of that number for such a context if it initializes, is not
    // read: a caller that sets it asks for that device by its index.
    SD_DART_GPU_DEFAULT_DEVICE = -1,
};

typedef struct {
    uint64_t total_bytes;
    uint64_t free_bytes;
    // An sd_dart_gpu_device_type.
    int32_t type;
    // The device name of sd_list_devices(), which the backend context option
    // accepts, such as "Vulkan0" or "MTL0", and its description. Both are
    // NUL-terminated and cut to fit.
    char name[64];
    char description[256];
} sd_dart_gpu_device_memory_t;

// The number of GPU devices, discrete and integrated, or
// SD_DART_GPU_NO_BACKEND. They are numbered from 0 in the order
// sd_list_devices() lists them, which has other devices, such as the CPU, in
// between.
SD_API int32_t sd_dart_gpu_device_count(void);

// Writes the memory of GPU device `device_index`, or of the default device
// for SD_DART_GPU_DEFAULT_DEVICE, to `out` and returns SD_DART_GPU_OK.
// Otherwise returns another sd_dart_gpu_status and leaves `out` as it was.
// Each call asks the device again.
SD_API int32_t sd_dart_gpu_device_memory(int32_t device_index, sd_dart_gpu_device_memory_t* out);

// Graph splitting
//
// A GPU that runs one command buffer for longer than its watchdog allows
// resets, and the generation fails: the iPhone 16 Pro's A18 Pro does so in
// the SD-Turbo VAE decode (llamadart#1047). The library installs an upstream
// backend evaluation callback that ends the backend call after every graph
// node whose element count, with its inputs', is at least the threshold, so
// each such node runs in a command buffer of its own. Results do not change
// on the CPU; on Metal, ending a buffer can change float rounding by a few
// 8-bit levels of an image.
//
// The threshold is 2^26 elements in a library built with Metal for iOS and 0,
// which installs nothing, elsewhere. It is read on every node, so a change
// takes effect at once, but the callback is installed by the next
// sd_dart_ctx_create_v2() or sd_dart_generate_image_v2() that finds a nonzero
// threshold and stays installed: a threshold of 0 afterwards cuts nothing.
// The callback is upstream's only one and replaces another, such as importance
// matrix collection. Upstream does not use it with several devices.

// Sets the threshold in elements; 0 disables splitting. Callable from any
// thread.
SD_API void sd_dart_graph_split_set_threshold(uint64_t elements);

// The threshold now in effect.
SD_API uint64_t sd_dart_graph_split_threshold(void);

// How many cuts the callback has made since the process started, so that a
// caller can tell that splitting happened. Process-wide.
SD_API uint64_t sd_dart_graph_split_cuts(void);

// GPU device loss
//
// A driver reset loses the Vulkan device, and ggml cannot create another one
// in the same process: restart it to use the GPU again. A load that hits the
// loss returns SD_DART_STATUS_DEVICE_LOST or stable-diffusion.cpp's own
// failure status. A generation or upscale that hits it fails, unless its result
// was already complete. Freeing contexts and upscalers stays safe. The latch
// covers every GPU: after one of several is lost, the others are refused too.
// After the loss, sd_dart_ctx_create_v2(),
// sd_dart_ctx_create_intrinsic_tiny_v2(), sd_dart_generate_image_v2(), its
// required-LoRA and preview forms, sd_dart_run_image_program_v1(),
// sd_dart_upscaler_create_v1() and sd_dart_upscale_v1() return SD_DART_STATUS_DEVICE_LOST without calling into
// the GPU. Work placed on the CPU alone still runs: a context or upscaler
// whose `backend` option is "cpu" and whose `params_backend` option is unset,
// empty or "cpu".
//
// The loss is read from the messages ggml and stable-diffusion.cpp log, so
// only one that happens after sd_dart_log_enable(), which those wrappers call,
// is seen. The raw stable-diffusion.h functions and the GPU device memory
// queries are not guarded.

// The status, which sd_status_t does not name, of a call refused after a loss.
enum { SD_DART_STATUS_DEVICE_LOST = 15 };

// Whether a GPU device was lost since the process started. Never returns to
// false. Callable from any thread at any time; it only reads a flag.
SD_API bool sd_dart_gpu_device_lost(void);

// Log forwarding
//
// sd_set_log_callback() calls back on whichever thread logs, the model
// loader's own threads among them, with a text that is only valid during the
// call. A managed runtime cannot take that call, for the reasons given for
// progress above, and without a callback stable-diffusion.cpp's messages go
// nowhere: a load that fails returns NULL and nothing else. Here the library
// copies each message into a buffer of its own, and the caller reads the
// messages, in order, whenever it likes.
//
// A message is the text upstream passes to its callback, "<file>:<line> -
// <text>" for stable-diffusion.cpp and "ggml - <text>" for ggml, without the
// line break at its end. Messages are numbered from 1 in the order they were
// recorded.

enum {
    // A buffer of this size holds any message and its terminating NUL.
    // Upstream's longer messages are cut to fit, between two UTF-8 sequences.
    SD_DART_LOG_TEXT_SIZE = 4096,
};

// Records log messages instead of dropping them, for every later call in the
// process. Idempotent, and when it returns the recorder is registered
// whichever thread registered it.
//
// Nothing changes for a process that does not call it. Once it is called,
// ggml's messages are recorded as well, which until the first context exists
// ggml would print to stderr, such as the lines of a device's
// initialization. Nothing recorded is printed: a caller that wants the
// messages on stderr prints what it reads. What ggml's backends write to
// stderr themselves, not through ggml's log, still goes there.
//
// The first call registers the recorder with sd_set_log_callback() and
// ggml's log, neither of which is synchronized: make it before another thread
// starts a load, a generation or a device query, that is sd_list_devices(),
// sd_dart_gpu_device_count() or sd_dart_gpu_device_memory(), which logs
// through ggml for as long as it runs. Do not call sd_set_log_callback()
// afterwards; it replaces the recorder, and this function does not register
// it again.
SD_API void sd_dart_log_enable(void);

// Sets the lowest sd_log_level_t that is recorded, SD_LOG_INFO by default.
// SD_LOG_ERROR + 1 records nothing. A message below the level gets no
// sequence, and sd_dart_last_error() does not depend on the level.
SD_API void sd_dart_log_set_level(int32_t level);

// Reads the oldest message whose sequence is greater than `after` and returns
// its sequence, or returns 0 when there is none. Copies the text to `text`,
// at most `capacity` - 1 bytes of it, ending between two UTF-8 sequences,
// and terminates it. `level` receives the
// message's sd_log_level_t and `length` the bytes of the whole text, also
// when fewer were copied; either may be NULL, and so may `text` with a
// `capacity` of 0. Reading removes nothing: read on with the sequence
// returned.
//
// - The library keeps the most recent messages that fit in 256 KiB, about
//   2500 lines of 100 bytes. If the message after `after` is gone, the
//   sequence returned is not `after + 1`: that is how a caller sees that it
//   fell behind, and by how many messages.
// - Callable from any thread at any time, also before sd_dart_log_enable(),
//   during exit teardown and after it. It allocates nothing, and waits only
//   for the copy of one message by another thread. Should that thread not
//   finish the copy within 100 ms, because it died during it, which only the
//   end of the process can cause, or because the scheduler kept it off its
//   processor that long, the call returns 0.
//
// Messages are process-wide, as upstream's callback is: every context's go
// into the one sequence, and a message does not say which call made it.
SD_API uint64_t sd_dart_log_read(uint64_t after, char* text, size_t capacity, int32_t* level, size_t* length);

// The number of messages that left the buffer newer than every message a
// read had returned by then: what was lost to a caller that reads in order,
// and everything that left for a caller that never reads. It also counts a
// message that could not be recorded because the thread holding the buffer
// did not release it within 100 ms.
SD_API uint64_t sd_dart_log_dropped(void);

// Copies the SD_LOG_ERROR messages that were recorded, by any thread, while
// the calling thread's most recent sd_dart_ctx_create_v2() or
// sd_dart_generate_image_v2() ran: the reason stable-diffusion.cpp gave for a
// call that failed. They are joined by '\n', oldest first, and terminated; at
// most `capacity` - 1 bytes are copied, ending between two UTF-8 sequences.
// Returns the bytes of the whole text, 0 when that call logged no error, when
// the thread has made no such call or when sd_dart_log_enable() was not
// called before it.
//
// - An empty result does not prove that the call logged no error. The errors
//   are kept behind a flag of their own, which only another error or a read
//   of this function holds, for one copy. An error whose thread cannot get
//   that flag within 100 ms is not kept here; with a level that records it,
//   it is still in the log, or counted by sd_dart_log_dropped().
// - Read it on the thread that made the call, before that thread makes
//   another one. A Dart isolate stays on its thread between two native calls
//   that no asynchronous gap separates.
// - Of one call, the 32 most recent error messages are kept, each cut to 511
//   bytes, and only until 32 later ones have replaced them.
// - Errors are process-wide: those that another thread's call logs in the
//   meantime are included.
// - Never blocks after teardown, allocates nothing, and waits only for the
//   copy of one error by another thread, at most 100 ms.
SD_API size_t sd_dart_last_error(char* text, size_t capacity);

#ifdef __cplusplus
}
#endif

#endif  // SD_DART_WRAPPER_H
