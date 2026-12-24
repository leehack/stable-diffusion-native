#include "sd_dart_internal.h"
#include "sd_dart_wrapper.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <dlfcn.h>
#endif

// Set by the top-level CMakeLists.txt: whether Metal is compiled in.
#ifndef SD_DART_METAL
#define SD_DART_METAL 0
#endif

namespace {

struct Entry {
    void (*free_fn)(void*) = nullptr;
    // Asks the object to end the call in flight on it early. May be null.
    void (*cancel_fn)(void*) = nullptr;
    int32_t stage            = 0;
    uint64_t order           = 0;
    bool backend_failed      = false;
    bool control_net         = false;
    bool record_progress     = false;
    bool preview_registered = false;
    sd_dart_upscaler_info_t upscaler_info{};
};

// A thread that just left a call in flight usually still makes short calls on
// the same objects, such as reading the model version after a load. Teardown
// gives it this long to finish them.
constexpr std::chrono::milliseconds kSettleTime{250};
// How often teardown repeats its cancellation while it waits.
constexpr std::chrono::milliseconds kCancelInterval{20};

struct Registry {
    std::mutex mutex;
    std::condition_variable idle;
    std::unordered_map<void*, Entry> objects;
    std::chrono::steady_clock::time_point last_call_end{};
    uint64_t next_order = 0;
    int32_t calls       = 0;
    // The calls in flight that teardown waits for with nothing tracked. One
    // that creates or frees a tracked object has its object in the registry
    // only before or after the call, never during it; one that queries the
    // devices uses the library's statics without any object.
    int32_t object_calls = 0;
    // The loads and generations in flight.
    int32_t work_calls   = 0;
    int32_t wait_ms      = 2000;
    int32_t work_wait_ms = 15000;
    std::atomic<bool> armed{false};
    std::atomic<bool> torn_down{false};
};

Registry& state() {
    // Never destroyed: other threads still reach it after static destructors.
    static auto* registry = new Registry();
    return *registry;
}

thread_local bool teardown_thread = false;

// Calls in flight on this thread. The registry counts the outermost one.
thread_local int32_t call_depth = 0;

// Loads and generations in flight on this thread.
thread_local int32_t work_depth = 0;

// What a call in flight is to teardown, beyond something to wait for.
enum CallKind : int {
    kPlainCall = 0,
    // Creates or frees a tracked object, or uses the library's statics
    // without one: waited for with nothing tracked.
    kObjectCall = 1,
    // A load or a generation: waited for with the longer bound.
    kWorkCall = 2,
};

// Called with the registry locked. Returns whether the calling thread may go
// on to use tracked objects. Once teardown has begun, teardown waits for a
// thread that is in a call in flight, and the teardown thread gets false. Any
// other thread may hold objects that teardown frees, so it never returns to
// its caller.
bool admit(Registry& registry, std::unique_lock<std::mutex>& lock) {
    if (!registry.torn_down) {
        return true;
    }
    if (teardown_thread) {
        return false;
    }
    if (call_depth > 0) {
        return true;
    }
    lock.unlock();
    for (;;) {
        std::this_thread::sleep_for(std::chrono::hours(1));
    }
}

#if defined(__APPLE__)
struct StaticDestructor {
    void (*destroy)(void*);
    void* object;
};

void destroy_static(void* argument) {
    const StaticDestructor destructor = *static_cast<StaticDestructor*>(argument);
    free(argument);
    sd_dart_exit_teardown();
    destructor.destroy(destructor.object);
}
#endif

#if defined(__APPLE__)
using RegisterDestructor = int (*)(void (*)(void*), void*, void*);

std::atomic<RegisterDestructor> system_cxa_atexit{nullptr};
#endif


// Registers teardown to run at exit once something is tracked, so that it
// does not wait for the first static of this library to be destroyed. atexit
// handlers run in reverse order of registration, so this one runs after the
// destructors of statics created later; __cxa_atexit below covers those.
void arm() {
#if defined(__APPLE__)
    if (!state().armed.exchange(true)) {
        atexit(sd_dart_exit_teardown);
    }
#endif
}

bool insert(void* object, void (*free_fn)(void*), void (*cancel_fn)(void*), int32_t stage,
            bool control_net = false, bool record_progress = false,
            const sd_dart_upscaler_info_t& upscaler_info = {}) {
    if (object == nullptr || free_fn == nullptr ||
        stage < SD_DART_EXIT_STAGE_CONTEXT_USER || stage > SD_DART_EXIT_STAGE_RESOURCE) {
        return false;
    }
    Registry& registry = state();
    {
        std::unique_lock<std::mutex> lock(registry.mutex);
        if (!admit(registry, lock)) {
            return false;
        }
        registry.objects[object] = {free_fn, cancel_fn, stage, registry.next_order++,
                                    false, control_net, record_progress, false, upscaler_info};
    }
    arm();
    return true;
}

// Begins a call in flight. Called with the registry locked, by a thread that
// admit() let through, so that teardown sees the call and what it is for in
// the same moment as whatever else the caller changes under that lock.
void enter_call(Registry& registry, int kind) {
    if (call_depth++ == 0) {
        ++registry.calls;
    }
    if (kind & kObjectCall) {
        ++registry.object_calls;
    }
    if (kind & kWorkCall) {
        ++registry.work_calls;
        ++work_depth;
    }
}

// Ends a call in flight. Called with the registry locked. Once teardown has
// begun, it does not return from the outermost call of a thread.
void leave_call(Registry& registry, std::unique_lock<std::mutex>& lock, int kind) {
    if (kind & kObjectCall) {
        --registry.object_calls;
    }
    if (kind & kWorkCall) {
        --registry.work_calls;
        --work_depth;
    }
    if (--call_depth > 0) {
        return;
    }
    --registry.calls;
    registry.idle.notify_all();
    if (admit(registry, lock)) {
        registry.last_call_end = std::chrono::steady_clock::now();
    }
}

// A call in flight of the given kind, from one critical section to another:
// teardown never sees the call without what it is for.
struct Call {
    explicit Call(int kind)
        : kind(kind) {
        Registry& registry = state();
        std::unique_lock<std::mutex> lock(registry.mutex);
        counted = admit(registry, lock);
        if (counted) {
            enter_call(registry, kind);
        }
    }
    ~Call() {
        if (counted) {
            Registry& registry = state();
            std::unique_lock<std::mutex> lock(registry.mutex);
            leave_call(registry, lock, kind);
        }
    }
    Call(const Call&)            = delete;
    Call& operator=(const Call&) = delete;

    int kind;
    // False on the teardown thread once teardown has begun.
    bool counted;
};

// The errors logged between its construction and its destruction are what
// sd_dart_last_error() reports to this thread.
struct ErrorWindow {
    ErrorWindow() { sd_dart_log_call_begin(); }
    ~ErrorWindow() { sd_dart_log_call_end(); }
    ErrorWindow(const ErrorWindow&)            = delete;
    ErrorWindow& operator=(const ErrorWindow&) = delete;
};

void free_context(void* object) {
    sd_ctx_free(static_cast<sd_ctx_t*>(object));
}

void free_upscaler(void* object) {
    sd_upscaler_free(static_cast<sd_upscaler_t*>(object));
}

void cancel_upscaler(void* object) {
    sd_dart_upscaler_cancel_impl(static_cast<sd_upscaler_t*>(object));
}

void cancel_context(void* object) {
    sd_cancel_generation(static_cast<sd_ctx_t*>(object), SD_CANCEL_ALL);
}

}  // namespace

#if defined(__APPLE__) || SD_DART_EXIT_ON_LINUX
extern "C" {
// Keep the definition hidden and owned by this image. Linux drops owned
// static destructors without registering an exit callback. Host callbacks
// and dependency destructors retain their normal libc ordering.
__attribute__((visibility("hidden"))) int __cxa_atexit(void (*destroy)(void*), void* object, void* dso_handle) {
#if SD_DART_EXIT_ON_LINUX
    (void)destroy;
    (void)object;
    (void)dso_handle;
    return 0;
#else
    RegisterDestructor system_register = system_cxa_atexit.load();
    if (system_register == nullptr) {
        system_register = reinterpret_cast<RegisterDestructor>(dlsym(RTLD_NEXT, "__cxa_atexit"));
        if (system_register == nullptr) return -1;
        system_cxa_atexit.store(system_register);
    }
    auto* destructor = static_cast<StaticDestructor*>(malloc(sizeof(StaticDestructor)));
    if (destructor == nullptr) return -1;
    *destructor = {destroy, object};
    const int status = system_register(destroy_static, destructor, dso_handle);
    if (status != 0) free(destructor);
    return status;
#endif
}
}
#endif

bool sd_dart_exit_track(void* object, void (*free_fn)(void*), int32_t stage) {
    return insert(object, free_fn, nullptr, stage);
}

bool sd_dart_exit_untrack(void* object) {
    Registry& registry = state();
    std::unique_lock<std::mutex> lock(registry.mutex);
    if (!admit(registry, lock)) {
        return false;
    }
    return registry.objects.erase(object) != 0;
}

void sd_dart_exit_free(void* object) {
    if (object == nullptr) {
        return;
    }
    Registry& registry      = state();
    void (*free_fn)(void*) = nullptr;
    {
        std::unique_lock<std::mutex> lock(registry.mutex);
        if (!admit(registry, lock)) {
            return;
        }
        const auto found = registry.objects.find(object);
        if (found == registry.objects.end()) {
            return;
        }
        free_fn = found->second.free_fn;
        registry.objects.erase(found);
        // In the same critical section as the erase: from here on only this
        // call tells teardown that the object still needs the library.
        enter_call(registry, kObjectCall);
    }
    free_fn(object);
    std::unique_lock<std::mutex> lock(registry.mutex);
    leave_call(registry, lock, kObjectCall);
}

int32_t sd_dart_exit_tracked_count(void) {
    Registry& registry = state();
    std::lock_guard<std::mutex> lock(registry.mutex);
    return static_cast<int32_t>(registry.objects.size());
}

void sd_dart_exit_call_begin(void) {
    if (call_depth > 0) {
        ++call_depth;
        return;
    }
    Registry& registry = state();
    std::unique_lock<std::mutex> lock(registry.mutex);
    if (admit(registry, lock)) {
        enter_call(registry, kPlainCall);
    }
}

void sd_dart_exit_call_end(void) {
    if (call_depth == 0) {
        return;
    }
    if (call_depth > 1) {
        --call_depth;
        return;
    }
    Registry& registry = state();
    std::unique_lock<std::mutex> lock(registry.mutex);
    leave_call(registry, lock, kPlainCall);
}

void sd_dart_exit_set_wait_ms(int32_t wait_ms, int32_t work_wait_ms) {
    Registry& registry = state();
    std::lock_guard<std::mutex> lock(registry.mutex);
    registry.wait_ms      = std::max(wait_ms, 0);
    registry.work_wait_ms = std::max(work_wait_ms, 0);
}

#ifdef SD_DART_EXIT_TEST
bool sd_dart_exit_teardown_started_for_test() {
    return state().torn_down.load();
}
#endif

void sd_dart_exit_teardown(void) {
    Registry& registry = state();
    std::vector<std::pair<void*, Entry>> objects;
    {
        std::unique_lock<std::mutex> lock(registry.mutex);
        if (registry.torn_down.exchange(true)) {
            return;
        }
        teardown_thread = true;
        // With nothing to free, a call in flight that neither creates or
        // frees an object nor uses the library's statics is no reason to hold
        // up the exit.
        if (registry.object_calls == 0 && registry.objects.empty()) {
            return;
        }
        // A call in flight on this thread cannot end while teardown runs.
        const int32_t own_calls = call_depth > 0 ? 1 : 0;
        const auto began        = std::chrono::steady_clock::now();
        while (registry.calls != own_calls) {
            // generate_image() clears a cancellation that was requested before
            // it started, so the request is repeated until the calls end.
            for (const auto& [object, entry] : registry.objects) {
                if (entry.cancel_fn != nullptr) {
                    entry.cancel_fn(object);
                }
            }
            // A load cannot be cancelled, and a generation only between two
            // sampling steps, so those get the longer bound for as long as
            // one is in flight.
            const bool working  = registry.work_calls > work_depth;
            const auto deadline = began + std::chrono::milliseconds(working ? registry.work_wait_ms : registry.wait_ms);
            const auto now      = std::chrono::steady_clock::now();
            if (now >= deadline) {
                return;
            }
            registry.idle.wait_until(lock, std::min(deadline, now + kCancelInterval));
        }
        registry.idle.wait_until(lock, registry.last_call_end + kSettleTime, [] { return false; });
        objects.assign(registry.objects.begin(), registry.objects.end());
    }
    std::sort(objects.begin(), objects.end(), [](const auto& a, const auto& b) {
        return a.second.stage != b.second.stage ? a.second.stage < b.second.stage : a.second.order > b.second.order;
    });
    for (const auto& [object, entry] : objects) {
        {
            std::lock_guard<std::mutex> lock(registry.mutex);
            registry.objects.erase(object);
        }
        entry.free_fn(object);
    }
}

// The first query initializes the device, which a load would otherwise do,
// so it gets the bound of a load.
SdDartStaticsCall::SdDartStaticsCall() {
    Registry& registry = state();
    std::unique_lock<std::mutex> lock(registry.mutex);
    counted_ = admit(registry, lock);
    if (counted_) {
        enter_call(registry, kObjectCall | kWorkCall);
    }
}

SdDartStaticsCall::~SdDartStaticsCall() {
    if (counted_) {
        Registry& registry = state();
        std::unique_lock<std::mutex> lock(registry.mutex);
        leave_call(registry, lock, kObjectCall | kWorkCall);
    }
}

static sd_status_t record_upstream_failure(sd_status_t status) {
    const char* message = sd_get_last_error();
    if (message && *message) {
        sd_dart_log_load_rejected(message);
    }
    return status;
}

static sd_status_t create_context(const sd_ctx_opt_t* options, sd_ctx_t** out, bool intrinsic_tiny) {
    Call call(kObjectCall | kWorkCall);
    if (out) *out = nullptr;
    if (!call.counted) return SD_STATUS_BUSY;
    sd_dart_log_enable();
    ErrorWindow errors;
    if (!out) {
        sd_dart_log_load_rejected("ctx_out is required");
        return SD_STATUS_INVALID_ARGUMENT;
    }
    sd_ctx_t* context = nullptr;
    const auto created = sd_ctx_create(options, &context);
    if (created != SD_STATUS_OK) {
        return record_upstream_failure(created);
    }
    std::unique_ptr<sd_ctx_t, decltype(&sd_ctx_free)> owned(context, sd_ctx_free);
    bool max_vram, auto_fit, params_backend, backend;
    sd_dart_ctx_settings_impl(context, &max_vram, &auto_fit, &params_backend, &backend);
    if (max_vram) {
        if (!auto_fit || params_backend) {
            sd_dart_log_load_rejected("max_vram requires auto_fit=true and an empty params_backend; the pinned runtime disables auto-fit with an explicit params_backend and may abort without planning.");
            return SD_STATUS_UNSUPPORTED;
        }
        if (!backend) {
            try {
                if (sd_dart_default_gpu_is_integrated()) {
                    sd_dart_log_load_rejected("max_vram on an integrated-only GPU requires an explicit backend so auto-fit can plan it.");
                    return SD_STATUS_UNSUPPORTED;
                }
            } catch (...) {
                sd_dart_log_load_rejected("Cannot inspect the default GPU safely for max_vram; select an explicit backend.");
                return SD_STATUS_UNSUPPORTED;
            }
        }
    }
#if SD_DART_METAL
    // Keep unbatched CFG pending physical Metal qualification of #2149.
    if (!sd_dgl_ctx_set(sd_ctx_get_dgl_ctx(context), "batched_cfg", "false")) {
        return record_upstream_failure(SD_STATUS_LOAD_FAILED);
    }
#endif
    if (intrinsic_tiny) {
        sd_dart_ctx_require_intrinsic_tiny_impl(context);
    }
    sd_dart_graph_split_install();
    const bool record_progress = sd_dart_progress_enabled();
    if (record_progress) {
        const auto progress = sd_dart_progress_restore(context, true);
        if (progress != SD_STATUS_OK) {
            return record_upstream_failure(progress);
        }
    }
    bool control_net = false;
    const auto prepared = sd_dart_ctx_prepare_components_impl(context, &control_net);
    if (prepared != SD_STATUS_OK) {
        return record_upstream_failure(prepared);
    }
    if (!insert(context, free_context, cancel_context, SD_DART_EXIT_STAGE_CONTEXT, control_net, record_progress)) {
        return SD_STATUS_BUSY;
    }
    *out = owned.release();
    return SD_STATUS_OK;
}

sd_status_t sd_dart_ctx_create_v2(const sd_ctx_opt_t* options, sd_ctx_t** out) {
    return create_context(options, out, false);
}

sd_status_t sd_dart_ctx_create_intrinsic_tiny_v2(const sd_ctx_opt_t* options, sd_ctx_t** out) {
    return create_context(options, out, true);
}

bool sd_dart_ctx_has_control_net_v2(const sd_ctx_t* context) {
    Registry& registry = state();
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.objects.find(const_cast<sd_ctx_t*>(context));
    return found != registry.objects.end() && found->second.control_net;
}

namespace {

// Upstream's required-LoRA carry observes this only during the calling
// thread's generation.
thread_local bool required_loras = false;

struct RequiredLorasScope {
    const bool previous = required_loras;
    explicit RequiredLorasScope(bool required) { required_loras = required; }
    ~RequiredLorasScope() { required_loras = previous; }
    RequiredLorasScope(const RequiredLorasScope&) = delete;
    RequiredLorasScope& operator=(const RequiredLorasScope&) = delete;
};

sd_status_t guarded_generate(sd_ctx_t* context, const sd_img_gen_opt_t* options,
                             sd_result_t** out, bool loras_required,
                             const sd_dart_preview_opt_t* preview = nullptr, bool with_preview = false) {
    Call call(kWorkCall);
    if (out) *out = nullptr;
    if (!call.counted) return SD_STATUS_BUSY;
    sd_dart_log_enable();
    sd_dart_graph_split_install();
    ErrorWindow errors;
    if (!out) {
        sd_dart_log_load_rejected("result_out is required");
        return SD_STATUS_INVALID_ARGUMENT;
    }
    Registry& registry = state();
    Entry entry;
    sd_status_t registration = SD_STATUS_OK;
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        const auto found = registry.objects.find(context);
        if (found != registry.objects.end()) {
            entry = found->second;
            if (entry.preview_registered && !entry.backend_failed) {
                registration = sd_dart_progress_restore(context, entry.record_progress);
                if (registration == SD_STATUS_OK) found->second.preview_registered = false;
            }
        }
    }
    if (registration != SD_STATUS_OK) return record_upstream_failure(registration);
    if (entry.backend_failed) {
        sd_dart_log_generation_failed();
        return SD_STATUS_GENERATION_FAILED;
    }

    if (with_preview && entry.cancel_fn != cancel_context) {
        sd_dart_log_load_rejected("Preview generation requires a context created by the native wrapper.");
        return SD_STATUS_INVALID_ARGUMENT;
    }
    const uint64_t before = sd_dart_log_backend_failures();
    RequiredLorasScope scope(loras_required);
    sd_result_t* result = nullptr;
    const auto status = with_preview
        ? sd_dart_preview_run(context, options, preview, &result, entry.record_progress)
        : sd_generate_image(context, options, &result);
    if (sd_dart_log_backend_failures() != before) {
        {
            std::lock_guard<std::mutex> lock(registry.mutex);
            const auto found = registry.objects.find(context);
            if (found != registry.objects.end()) found->second.backend_failed = true;
        }
        sd_dart_log_generation_failed();
        sd_result_free(result);
        return SD_STATUS_GENERATION_FAILED;
    }
    if (status != SD_STATUS_OK) {
        sd_result_free(result);
        return with_preview ? status : record_upstream_failure(status);
    }
    *out = result;
    return SD_STATUS_OK;
}

}  // namespace

bool sd_dart_required_loras_active() {
    return required_loras;
}

sd_status_t sd_dart_generate_image_v2(sd_ctx_t* context, const sd_img_gen_opt_t* options, sd_result_t** out) {
    return guarded_generate(context, options, out, false);
}

sd_status_t sd_dart_generate_image_required_loras_v2(sd_ctx_t* context, const sd_img_gen_opt_t* options, sd_result_t** out) {
    return guarded_generate(context, options, out, true);
}

sd_status_t sd_dart_generate_image_preview_v1(sd_ctx_t* context, const sd_img_gen_opt_t* options,
                                             const sd_dart_preview_opt_t* preview, sd_result_t** out) {
    return guarded_generate(context, options, out, false, preview, true);
}

sd_status_t sd_dart_preview_register(sd_ctx_t* context, sd_generation_progress_cb_t callback,
                                     void* data, const sd_progress_options_t* options) {
    Registry& registry = state();
    // Both cancellation paths take the registry lock before the engine lock.
    // Upstream invokes the recorder without either lock held by the wrapper.
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.objects.find(context);
    if (found == registry.objects.end() || found->second.cancel_fn != cancel_context) {
        return SD_STATUS_INVALID_ARGUMENT;
    }
    const auto status = callback
        ? sd_ctx_set_progress_callback(context, callback, data, options)
        : sd_dart_progress_restore(context, found->second.record_progress);
    if (status == SD_STATUS_OK) found->second.preview_registered = callback != nullptr;
    return status;
}

void sd_dart_cancel_generation(sd_ctx_t* sd_ctx, enum sd_cancel_mode_t mode) {
    Registry& registry = state();
    // Teardown and sd_dart_exit_free() untrack a context under this lock
    // before they free it, so a tracked context is alive while it is held.
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.objects.find(sd_ctx);
    if (found != registry.objects.end() && found->second.cancel_fn == cancel_context) {
        sd_cancel_generation(sd_ctx, mode);
    }
}

sd_status_t sd_dart_upscaler_create_v1(const sd_upscaler_opt_t* options, sd_upscaler_t** out) {
    Call call(kObjectCall | kWorkCall);
    if (out) *out = nullptr;
    if (!call.counted) return SD_STATUS_BUSY;
    sd_dart_log_enable();
    ErrorWindow errors;
    if (!out) {
        sd_dart_log_load_rejected("upscaler_out is required");
        return SD_STATUS_INVALID_ARGUMENT;
    }
    sd_dart_graph_split_install();
    sd_upscaler_t* upscaler = nullptr;
    const auto created = sd_upscaler_create(options, &upscaler);
    if (created != SD_STATUS_OK) return record_upstream_failure(created);
    std::unique_ptr<sd_upscaler_t, decltype(&sd_upscaler_free)> owned(upscaler, sd_upscaler_free);
    try {
        sd_dart_upscaler_info_t info{};
        info.scale = sd_upscaler_get_scale(upscaler);
        if (info.scale <= 0 ||
            !sd_dart_upscaler_architecture_impl(upscaler, info.architecture, sizeof(info.architecture))) {
            sd_dart_log_load_rejected("Cannot read upscaler architecture or scale.");
            return SD_STATUS_LOAD_FAILED;
        }
        // Pass the ID by value so the recorder never has to follow a context
        // pointer or acquire the registry lock.
        static_assert(sizeof(uintptr_t) == sizeof(info.id), "upscaler IDs require 64-bit pointers");
        static std::atomic<uintptr_t> next_id{1};
        info.id = next_id.fetch_add(1, std::memory_order_relaxed);
        const sd_progress_options_t progress{};
        const auto registration = sd_upscaler_set_progress_callback(
            upscaler, sd_dart_upscaler_progress_record, reinterpret_cast<void*>(info.id), &progress);
        if (registration != SD_STATUS_OK) return record_upstream_failure(registration);
        if (!insert(upscaler, free_upscaler, cancel_upscaler, SD_DART_EXIT_STAGE_CONTEXT,
                    false, false, info)) {
            return SD_STATUS_BUSY;
        }
    } catch (const std::bad_alloc&) {
        sd_dart_log_load_rejected("Cannot allocate upscaler metadata.");
        return SD_STATUS_OUT_OF_MEMORY;
    }
    *out = owned.release();
    return SD_STATUS_OK;
}

sd_status_t sd_dart_upscale_v1(sd_upscaler_t* upscaler, const sd_upscale_opt_t* options, sd_result_t** out) {
    Call call(kWorkCall);
    if (out) *out = nullptr;
    if (!call.counted) return SD_STATUS_BUSY;
    sd_dart_log_enable();
    sd_dart_graph_split_install();
    ErrorWindow errors;

    Registry& registry = state();
    sd_dart_upscaler_info_t info{};
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        const auto found = registry.objects.find(upscaler);
        if (found == registry.objects.end() || found->second.upscaler_info.id == 0) {
            sd_dart_log_load_rejected("Upscale requires an upscaler created by the native wrapper.");
            return SD_STATUS_INVALID_ARGUMENT;
        }
        info.id = found->second.upscaler_info.id;
        if (!out || found->second.backend_failed) {
            found->second.upscaler_info = info;
            if (!out) {
                sd_dart_log_load_rejected("result_out is required");
                return SD_STATUS_INVALID_ARGUMENT;
            }
            sd_dart_log_generation_failed();
            return SD_STATUS_GENERATION_FAILED;
        }
    }

    const uint64_t before = sd_dart_log_backend_failures();
    sd_result_t* result = nullptr;
    const auto status = sd_dart_upscale_impl(upscaler, options, &result,
                                             &info.scale, info.architecture, sizeof(info.architecture));
    const bool backend_failed = sd_dart_log_backend_failures() != before;
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        const auto found = registry.objects.find(upscaler);
        if (found != registry.objects.end() && found->second.upscaler_info.id == info.id) {
            found->second.upscaler_info = info;
            if (backend_failed) found->second.backend_failed = true;
        }
    }
    if (backend_failed) {
        sd_dart_log_generation_failed();
        sd_result_free(result);
        return SD_STATUS_GENERATION_FAILED;
    }
    if (status != SD_STATUS_OK) {
        sd_result_free(result);
        return record_upstream_failure(status);
    }
    *out = result;
    return SD_STATUS_OK;
}

void sd_dart_upscaler_cancel_v1(sd_upscaler_t* upscaler) {
    Registry& registry = state();
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.objects.find(upscaler);
    if (found != registry.objects.end() && found->second.upscaler_info.id != 0) {
        cancel_upscaler(upscaler);
    }
}

bool sd_dart_upscaler_info_v1(const sd_upscaler_t* upscaler, sd_dart_upscaler_info_t* out) {
    if (!out) return false;
    Registry& registry = state();
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.objects.find(const_cast<sd_upscaler_t*>(upscaler));
    if (found == registry.objects.end() || found->second.upscaler_info.id == 0) return false;
    *out = found->second.upscaler_info;
    return true;
}
