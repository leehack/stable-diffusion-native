#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
// Native side of tests/dart/exit_teardown.dart, linked against a built
// runtime: it initializes opaque options for the harness.

#include "image_runtime_options.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#define PROBE_API extern "C" __attribute__((visibility("default")))

namespace {

// Whether the model holds its TAESD decoder itself, as the one
// exit_teardown_runtime_test writes does.
bool holds_taesd(const char* model) {
    std::string header(1 << 16, '\0');
    FILE* file = std::fopen(model, "rb");
    if (file == nullptr) {
        return false;
    }
    header.resize(std::fread(&header[0], 1, header.size(), file));
    std::fclose(file);
    return header.find("\"tae.decoder.") != std::string::npos;
}

}  // namespace

// Keeps the runtime off stdout and stderr without a Dart callback: the
// library records its messages and its progress, and the harness reads the
// messages. Gives teardown time for a call in flight on a busy machine.
PROBE_API void probe_quiet(void) {
    sd_dart_log_enable();
    sd_dart_log_set_level(SD_LOG_DEBUG);
    sd_dart_progress_enable();
    sd_dart_exit_set_wait_ms(120000, 120000);
}

PROBE_API sd_ctx_opt_t* probe_context_options(const char* model, const char* backend) {
    auto options = image_test::context_options(model, backend, holds_taesd(model));
    image_test::require(sd_opt_set_bool(options.get(), "eager_load", true));
    return options.release();
}

PROBE_API sd_img_gen_opt_t* probe_generation_options(int steps, int size) {
    return image_test::image_options(size, steps).release();
}

// Registered by the host harness before creating any context. This callback
// must complete, then normal libc exit must flush its buffered payload.
extern "C" void probe_register_host_exit() {
    atexit([] {
        fprintf(stderr, "HOST_HANDLER_STARTED\n");
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        fprintf(stderr, "HOST_HANDLER_COMPLETED\n");
        fputs("C_BUFFERED_PAYLOAD\n", stdout);
    });
}
