// Native side of the tests/dart harnesses, linked with
// src/sd_dart_wrapper.cpp: a stand-in for upstream's progress reporting, and
// the two designs the wrapper replaces, kept as controls.

#include "sd_dart_internal.h"
#include "sd_dart_wrapper.h"

#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>

#define STRESS_API extern "C" __attribute__((visibility("default")))

namespace {

using ControlProgress = void (*)(int, int, float, void*);
sd_generation_progress_cb_t upstream_callback = nullptr;
void* upstream_data = nullptr;
ControlProgress raw_callback = nullptr;
void* raw_data = nullptr;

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
    if (sd_dart_progress_attach(nullptr) != SD_STATUS_OK)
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
