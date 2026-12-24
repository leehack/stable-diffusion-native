// Native side of the tests/dart harnesses, linked with
// src/sd_dart_wrapper.cpp: a stand-in for upstream's progress reporting, and
// the two designs the wrapper replaces, kept as controls.

#include "sd_dart_internal.h"
#include "sd_dart_wrapper.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>

struct sd_tensor_t {
    uint8_t pixel[3] = {1, 2, 3};
};

#define STRESS_API extern "C" __attribute__((visibility("default")))

namespace {

using ControlProgress = void (*)(int, int, float, void*);
sd_generation_progress_cb_t upstream_callback = nullptr;
void* upstream_data = nullptr;
ControlProgress raw_callback = nullptr;
void* raw_data = nullptr;
std::atomic<uint64_t> preview_request{0};
thread_local int preview_ms = 0;
thread_local int preview_gap = 0;

struct LockedRoute {
    std::recursive_mutex mutex;
    ControlProgress callback = nullptr;
    void* data                = nullptr;
};

LockedRoute& locked_route() {
    static LockedRoute* route = new LockedRoute;
    return *route;
}

void report(int step, int steps, float time, const char* stage = "sampling") {
    if (upstream_callback) {
        sd_sampling_progress_t sampling{};
        sampling.step_seconds = time;
        const sd_tensor_t frame;
        const sd_tensor_t* frames[] = {&frame};
        if (preview_ms > 0) sampling.denoised = {1, frames};
        const sd_generation_progress_t progress{stage, nullptr, nullptr, step, steps, &sampling};
        upstream_callback(&progress, upstream_data);
    }
    if (raw_callback)
        raw_callback(step, steps, time, raw_data);
}

void sleep_microseconds(int microseconds) {
    if (microseconds > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(microseconds));
    }
}

void forward_locked(int step, int steps, float time, void*) {
    LockedRoute& route = locked_route();
    std::lock_guard<std::recursive_mutex> lock(route.mutex);
    if (route.callback != nullptr) {
        route.callback(step, steps, time, route.data);
    }
}

}  // namespace

sd_status_t sd_ctx_set_progress_callback(sd_ctx_t*, sd_generation_progress_cb_t callback, void* data,
                                         const sd_progress_options_t*) {
    upstream_callback = callback;
    upstream_data = data;
    return SD_STATUS_OK;
}

STRESS_API void stress_enable_progress(void) {
    sd_dart_progress_enable();
    if (sd_dart_progress_restore(nullptr, true) != SD_STATUS_OK)
        std::abort();
}

STRESS_API void control_raw_set_progress_callback(ControlProgress callback, void* data) {
    raw_callback = callback;
    raw_data = data;
}

// Control: a forwarder that holds a lock while it calls the callback, so that
// a one-argument clear can wait for a call in flight. Used with a Dart
// callback and the clear as a NativeFinalizer, it can deadlock VM shutdown.
STRESS_API void control_locked_set_progress_callback(ControlProgress callback, void* data) {
    LockedRoute& route = locked_route();
    std::lock_guard<std::recursive_mutex> lock(route.mutex);
    route.callback = callback;
    route.data     = data;
    control_raw_set_progress_callback(forward_locked, nullptr);
}

STRESS_API void control_locked_clear_progress_callback(void* callback) {
    LockedRoute& route = locked_route();
    std::lock_guard<std::recursive_mutex> lock(route.mutex);
    if (callback == nullptr || callback == reinterpret_cast<void*>(route.callback)) {
        route.callback = nullptr;
        route.data     = nullptr;
    }
}

// Simulates a native generation that blocks for `milliseconds`, reporting
// progress as upstream does with `gap_microseconds` between reports. Report n
// is (n, n + 1, n % 1024), so a reader can tell a whole report from a mix.
STRESS_API long stress_report_progress(int milliseconds, int gap_microseconds) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(milliseconds);
    long reports   = 0;
    while (std::chrono::steady_clock::now() < end) {
        const int step = static_cast<int>(reports & 0x3fffffff);
        report(step, step + 1, static_cast<float>(step % 1024));
        reports++;
        sleep_microseconds(gap_microseconds);
    }
    return reports;
}

STRESS_API long stress_report_upscales(int milliseconds, int gap_microseconds) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(milliseconds);
    const auto report_tiles = [=](uintptr_t id) {
        int completed = 0;
        while (std::chrono::steady_clock::now() < end) {
            const sd_generation_progress_t other{"preparing", "", "", -1, -1, nullptr};
            sd_dart_upscaler_progress_record(&other, nullptr);
            const sd_generation_progress_t tiles{"tiling", "", "tiles", completed,
                                                  completed + static_cast<int>(id), nullptr};
            sd_dart_upscaler_progress_record(&tiles, reinterpret_cast<void*>(id));
            completed = (completed + 1) & 0x3fffffff;
            sleep_microseconds(gap_microseconds);
        }
    };
    std::thread other(report_tiles, 2);
    report_tiles(1);
    other.join();
    return 0;
}

sd_tensor_type_t sd_tensor_type(const sd_tensor_t*) { return SD_TENSOR_U8; }
size_t sd_tensor_rank(const sd_tensor_t*) { return 3; }
int64_t sd_tensor_dim(const sd_tensor_t*, size_t axis) { return axis == 0 ? 3 : 1; }
size_t sd_tensor_byte_size(const sd_tensor_t*) { return 3; }
const void* sd_tensor_data(const sd_tensor_t* t) { return t->pixel; }
bool sd_ctx_supports_image_generation(const sd_ctx_t*) { return true; }
const char* sd_get_model_version_name(const sd_ctx_t*) { return "SD 2.x"; }
const char* sd_get_last_error() { return ""; }
void sd_dart_log_load_rejected(const char*) { std::abort(); }

sd_status_t sd_generate_image(sd_ctx_t*, const sd_img_gen_opt_t*, sd_result_t**) {
    stress_report_progress(preview_ms, preview_gap);
    return SD_STATUS_OK;
}

sd_status_t sd_dart_preview_register(sd_ctx_t* ctx, sd_generation_progress_cb_t callback,
                                     void* data, const sd_progress_options_t* options) {
    return callback ? sd_ctx_set_progress_callback(ctx, callback, data, options)
                    : sd_dart_progress_restore(ctx, true);
}

STRESS_API long stress_report_previews(int milliseconds, int gap_microseconds) {
    const uint64_t id = sd_dart_preview_next_id();
    preview_request.store(id);
    preview_ms = milliseconds;
    preview_gap = gap_microseconds;
    const sd_dart_preview_opt_t preview{id, SD_DART_PREVIEW_MODE_PROJ, 1, 0};
    // The upstream stand-in does not dereference the context.
    auto* context = reinterpret_cast<sd_ctx_t*>(&preview_request);
    sd_result_t* out = nullptr;
    if (sd_dart_preview_run(context, nullptr, &preview, &out, true) != SD_STATUS_OK)
        std::abort();
    return 0;
}

STRESS_API uint64_t stress_read_preview(uint64_t after) {
    sd_dart_preview_t frame{};
    uint8_t pixels[3]{};
    const auto status = sd_dart_preview_read(preview_request.load(), after, &frame, pixels, sizeof(pixels));
    if (status == SD_DART_PREVIEW_READ_EMPTY) return 0;
    if (status != SD_DART_PREVIEW_READ_OK || frame.byte_size != 3 ||
        pixels[0] != 1 || pixels[1] != 2 || pixels[2] != 3)
        std::abort();
    return frame.sequence;
}

// Plays generate_image() for a batch, reporting what upstream reports: every
// image is sampled before any is decoded, each as 0/steps then k/steps after
// step k, so one image's last report is followed at once by the next image's
// first. A tiled decode then reports 0/tiles, k/tiles after tile k, and
// tiles/tiles once more.
STRESS_API void stress_generate_images(int images, int steps, int step_microseconds, int tiles,
                                       int tile_microseconds) {
    for (int image = 0; image < images; image++) {
        report(0, steps, 0.0f);
        for (int step = 1; step <= steps; step++) {
            sleep_microseconds(step_microseconds);
            report(step, steps, step_microseconds / 1e6f);
        }
    }
    for (int image = 0; tiles > 0 && image < images; image++) {
        report(0, tiles, 0.0f, "decoding");
        for (int tile = 1; tile <= tiles; tile++) {
            sleep_microseconds(tile_microseconds);
            report(tile, tiles, tile_microseconds / 1e6f, "decoding");
        }
        report(tiles, tiles, tile_microseconds / 1e6f, "decoding");
    }
    sleep_microseconds(step_microseconds);
}
