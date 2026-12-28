// Loses the Vulkan device, through tests/native/device_lost_layer.cpp, in a
// load, a generation or an upscale, then frees everything and exits.
// Usage: device_lost_runtime_test <load|generate|upscale> <model> <submit|fence>

#include "image_runtime_options.h"

#include <string>

#define CHECK(condition)                                                                       \
    do {                                                                                       \
        if (!(condition)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed: %s\n", __FILE__, __LINE__,          \
                         #condition, last_error().c_str());                                    \
            std::_Exit(1);                                                                     \
        }                                                                                      \
    } while (0)

namespace {

constexpr auto kLost = static_cast<sd_status_t>(SD_DART_STATUS_DEVICE_LOST);

std::string last_error() {
    char text[4096] = {};
    sd_dart_last_error(text, sizeof(text));
    return text;
}

void generate(sd_ctx_t* context, sd_status_t expected) {
    const auto request = image_test::image_options(64, 1);
    sd_result_t* result = nullptr;
    CHECK(sd_dart_generate_image_v2(context, request.get(), &result) == expected);
    CHECK((result != nullptr) == (expected == SD_STATUS_OK));
    sd_result_free(result);
}

// After a loss the GPU is refused and the CPU is not.
void check_after_loss(const char* model) {
    CHECK(sd_dart_gpu_device_lost());
    const auto gpu = image_test::context_options(model, "default", true);
    sd_ctx_t* context = nullptr;
    CHECK(sd_dart_ctx_create_v2(gpu.get(), &context) == kLost);
    const auto cpu = image_test::context_options(model, "cpu", true);
    CHECK(sd_dart_ctx_create_v2(cpu.get(), &context) == SD_STATUS_OK);
    generate(context, SD_STATUS_OK);
    sd_dart_exit_free(context);
}

void lose(const char* mode) {
    CHECK(!sd_dart_gpu_device_lost());
    CHECK(setenv("SD_TEST_DEVICE_LOST", mode, 1) == 0);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <load|generate|upscale> <model> <submit|fence>\n", argv[0]);
        return 2;
    }
    const std::string scenario = argv[1];
    const char* model          = argv[2];
    const char* mode           = argv[3];
    sd_dart_log_enable();

    if (scenario == "upscale") {
        const auto options = image_test::upscaler_options(model, "default", 32);
        sd_upscaler_t* upscaler = nullptr;
        CHECK(sd_dart_upscaler_create_v1(options.get(), &upscaler) == SD_STATUS_OK);
        const auto request = image_test::upscale_options(32, 32);
        sd_result_t* result = nullptr;
        lose(mode);
        const auto status = sd_dart_upscale_v1(upscaler, request.get(), &result);
        CHECK(status != SD_STATUS_OK && status != kLost && result == nullptr);
        CHECK(sd_dart_upscale_v1(upscaler, request.get(), &result) == kLost);
        sd_dart_exit_free(upscaler);
        CHECK(sd_dart_upscaler_create_v1(options.get(), &upscaler) == kLost);
        CHECK(sd_dart_gpu_device_lost());
    } else {
        auto options = image_test::context_options(model, "default", true);
        sd_ctx_t* context = nullptr;
        if (scenario == "load") {
            image_test::require(sd_opt_set_bool(options.get(), "eager_load", true));
            lose(mode);
            const auto status = sd_dart_ctx_create_v2(options.get(), &context);
            // Uploads into host-visible memory, all that lavapipe has, submit
            // nothing, so the load can succeed with only upstream's probes lost.
            CHECK(status != kLost && (status == SD_STATUS_OK) == (context != nullptr));
            if (context != nullptr) {
                generate(context, kLost);
                sd_dart_exit_free(context);
            }
        } else {
            CHECK(sd_dart_ctx_create_v2(options.get(), &context) == SD_STATUS_OK);
            // Without eager_load the loader uploads during this generation.
            lose(mode);
            const auto request = image_test::image_options(64, 1);
            sd_result_t* result = nullptr;
            const auto status = sd_dart_generate_image_v2(context, request.get(), &result);
            CHECK(status != SD_STATUS_OK && status != kLost && result == nullptr);
            generate(context, kLost);
            sd_dart_exit_free(context);
        }
        check_after_loss(model);
    }
    CHECK(sd_dart_exit_tracked_count() == 0);
    std::puts("survived");
    return 0;
}
