// Loses the Vulkan device, through tests/native/device_lost_layer.cpp, at one
// call of a scenario, then goes on to free everything and exit.
// Usage: device_lost_runtime_test <scenario> <model> <submit|fence>:<N> [<lora>]
//
// Prints "hit=0" when the scenario makes fewer than N such calls.

#include "image_runtime_options.h"

#include <atomic>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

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

std::string mode;
std::string scenario;

std::string last_error() {
    char text[4096] = {};
    sd_dart_last_error(text, sizeof(text));
    return text;
}

void arm() {
    CHECK(!sd_dart_gpu_device_lost());
    CHECK(setenv("SD_TEST_DEVICE_LOST", mode.c_str(), 1) == 0);
}

bool hit() {
    return std::getenv("SD_TEST_DEVICE_LOST_HIT") != nullptr;
}

using Pixels = std::vector<uint8_t>;

Pixels pixels_of(const sd_result_t* result) {
    Pixels pixels;
    if (!result) return pixels;
    CHECK(sd_result_get_image_count(result) == 1);
    const sd_tensor_t* image = sd_result_get_image(result, 0);
    const auto* data         = static_cast<const uint8_t*>(sd_tensor_data(image));
    pixels.assign(data, data + sd_tensor_dim(image, 0) * sd_tensor_dim(image, 1) * sd_tensor_dim(image, 2));
    return pixels;
}

sd_status_t generate(sd_ctx_t* context, const sd_opt_t* request, Pixels* pixels = nullptr) {
    sd_result_t* result = nullptr;
    sd_status_t status;
    if (scenario.rfind("program", 0) == 0) {
        const auto inputs = image_test::program_inputs(64, 2);
        status            = sd_dart_run_image_program_v1(context, SD_DART_PROGRAM_PLAIN_TXT2IMG, inputs.data(),
                                                         inputs.size(), &result);
    } else {
        status = sd_dart_generate_image_v2(context, request, &result);
    }
    CHECK((result != nullptr) == (status == SD_STATUS_OK));
    if (pixels) *pixels = pixels_of(result);
    sd_result_free(result);
    return status;
}

// After a loss the GPU is refused and the CPU is not.
void check_after_loss(const char* model) {
    CHECK(sd_dart_gpu_device_lost());
    const auto gpu    = image_test::context_options(model, "default", true);
    sd_ctx_t* context = nullptr;
    CHECK(sd_dart_ctx_create_v2(gpu.get(), &context) == kLost);
    const auto cpu = image_test::context_options(model, "cpu", true);
    CHECK(sd_dart_ctx_create_v2(cpu.get(), &context) == SD_STATUS_OK);
    CHECK(generate(context, image_test::image_options(64, 1).get()) == SD_STATUS_OK);
    sd_dart_exit_free(context);
}

uint64_t newest_log() {
    char text[SD_DART_LOG_TEXT_SIZE];
    uint64_t newest = 0;
    for (uint64_t next = 0; (next = sd_dart_log_read(newest, text, sizeof(text), nullptr, nullptr)) != 0;) {
        newest = next;
    }
    return newest;
}

// A copy of merged weights that the loss stopped must not be kept as cached.
void check_nothing_cached_after_loss(uint64_t after) {
    char text[SD_DART_LOG_TEXT_SIZE];
    bool lost = false;
    while ((after = sd_dart_log_read(after, text, sizeof(text), nullptr, nullptr)) != 0) {
        lost = lost || std::strstr(text, "device lost") || std::strstr(text, "ErrorDeviceLost");
        if (lost) CHECK(!std::strstr(text, "of merged LoRA weights in RAM"));
    }
    CHECK(lost);
}

int finish() {
    CHECK(sd_dart_exit_tracked_count() == 0);
    std::printf("survived hit=%d\n", hit());
    return 0;
}

// What "wide:<lora>:<weights>:<budget>:<state>" combines.
struct Combination {
    std::string lora, weights, budget, state;
};

Combination combination() {
    // A cold first generation that merges a LoRA into weights kept in RAM.
    if (scenario == "lora-ram") return {"merge", "ram", "full", "cold"};
    if (scenario.rfind("wide:", 0) != 0) return {};
    std::vector<std::string> parts;
    for (size_t start = 5, end = 0; end != std::string::npos; start = end + 1) {
        end = scenario.find(':', start);
        parts.push_back(scenario.substr(start, end - start));
    }
    CHECK(parts.size() == 4);
    return {parts[0], parts[1], parts[2], parts[3]};
}

int run_context(const char* model, const char* lora) {
    auto options       = image_test::context_options(model, "default", true);
    auto request       = image_test::image_options(64, 2);
    const auto combine = combination();
    if (combine.lora == "merge" || combine.lora == "runtime") {
        image_test::require(sd_opt_set_string(options.get(), "lora_apply_mode",
                                              combine.lora == "merge" ? "merge" : "at_runtime"));
        const sd_lora_t adapter{false, 1.0f, lora};
        image_test::require(sd_opt_set_loras(request.get(), "loras", &adapter, 1));
        sd_dart_log_set_level(SD_LOG_DEBUG);
    }
    if (combine.weights == "ram" || combine.weights == "disk") {
        image_test::require(sd_opt_set_string(options.get(), "params_backend",
                                              combine.weights == "ram" ? "cpu" : "disk"));
    }
    if (combine.budget == "streaming") {
        image_test::require(sd_opt_set_string(options.get(), "max_vram", "0.008"));
    }
    const bool eager = scenario == "load-eager" || scenario == "eager";
    if (eager) image_test::require(sd_opt_set_bool(options.get(), "eager_load", true));
    // A budget below the model's size streams its weights. Weights kept in RAM
    // reach the GPU through staging buffers.
    if (scenario == "streaming") {
        image_test::require(sd_opt_set_string(options.get(), "max_vram", "0.008"));
    }
    if (scenario == "streaming-ram") {
        image_test::require(sd_opt_set_string(options.get(), "params_backend", "cpu"));
        image_test::require(sd_opt_set_bool(options.get(), "enable_mmap", true));
    }
    if (scenario == "cuts") sd_dart_graph_split_set_threshold(1 << 20);
    if (scenario == "features") {
        image_test::require(sd_opt_set_string(options.get(), "lora_apply_mode", "merge"));
        const sd_lora_t adapter{false, 1.0f, lora};
        image_test::require(sd_opt_set_loras(request.get(), "loras", &adapter, 1));
        image_test::require(sd_opt_set_bool(request.get(), "vae_tiling.enabled", true));
        image_test::require(sd_opt_set_int(request.get(), "vae_tiling.tile_size_w", 32));
        image_test::require(sd_opt_set_int(request.get(), "vae_tiling.tile_size_h", 32));
    }
    const bool load = scenario == "load" || scenario == "load-eager";

    if (load) arm();
    sd_ctx_t* context  = nullptr;
    sd_status_t status = sd_dart_ctx_create_v2(options.get(), &context);
    if (load && hit()) {
        // A load whose only lost calls are upstream's probes is refused too.
        CHECK(status != SD_STATUS_OK && context == nullptr);
        check_after_loss(model);
        return finish();
    }
    CHECK(status == SD_STATUS_OK);
    const bool warm = !load && scenario != "cold" && scenario != "eager" && scenario != "program-cold" &&
                      combine.state != "cold";
    Pixels expected;
    if (warm) CHECK(generate(context, request.get(), &expected) == SD_STATUS_OK);
    if (scenario == "cuts") CHECK(sd_dart_graph_split_cuts() > 0);
    if (combine.state == "cancelled") {
        uint64_t before = 0;
        sd_dart_progress_read(0, nullptr, 0, &before);
        std::thread cancel([context, before] {
            for (uint64_t latest = before; latest == before; std::this_thread::yield()) {
                sd_dart_progress_read(0, nullptr, 0, &latest);
            }
            sd_dart_cancel_generation(context, SD_CANCEL_ALL);
        });
        sd_result_t* result = nullptr;
        sd_dart_generate_image_v2(context, request.get(), &result);
        sd_result_free(result);
        cancel.join();
    }
    const uint64_t logged = newest_log();

    if (!load) arm();
    std::atomic<bool> generated{false};
    std::thread cancel;
    if (scenario == "cancel") {
        // Cancels while the failed step is being cleaned up.
        cancel = std::thread([context, &generated] {
            while (!generated && !sd_dart_gpu_device_lost()) std::this_thread::yield();
            sd_dart_cancel_generation(context, SD_CANCEL_ALL);
        });
    }
    Pixels actual;
    status    = generate(context, request.get(), &actual);
    generated = true;
    if (cancel.joinable()) cancel.join();
    CHECK(status != kLost);
    if (!hit()) {
        CHECK(status == SD_STATUS_OK || scenario == "cancel");
    } else {
        // Only a loss that did not spoil the result leaves it OK.
        CHECK(sd_dart_gpu_device_lost());
        if (status == SD_STATUS_OK && warm && scenario != "cancel") CHECK(actual == expected);
        CHECK(generate(context, request.get()) == kLost);
    }
    if (scenario == "teardown") {
        // What a native host's last step does with a context the loss left behind.
        sd_dart_exit_teardown();
        std::printf("survived hit=%d\n", hit());
        return 0;
    }
    sd_dart_exit_free(context);
    if (hit()) {
        check_nothing_cached_after_loss(logged);
        check_after_loss(model);
    }
    return finish();
}

int run_upscaler(const char* model) {
    const auto options = image_test::upscaler_options(model, "default", 32);
    const auto request = image_test::upscale_options(48, 48);
    sd_upscaler_t* upscaler = nullptr;
    CHECK(sd_dart_upscaler_create_v1(options.get(), &upscaler) == SD_STATUS_OK);
    Pixels actual;
    const auto upscale = [&] {
        sd_result_t* result = nullptr;
        const auto status   = sd_dart_upscale_v1(upscaler, request.get(), &result);
        CHECK((result != nullptr) == (status == SD_STATUS_OK));
        actual = pixels_of(result);
        sd_result_free(result);
        return status;
    };
    if (scenario != "upscale-cold") CHECK(upscale() == SD_STATUS_OK);
    const Pixels expected = actual;
    arm();
    const auto status = upscale();
    CHECK(status != kLost);
    if (hit()) {
        CHECK(sd_dart_gpu_device_lost());
        if (status == SD_STATUS_OK && !expected.empty()) CHECK(actual == expected);
        CHECK(upscale() == kLost);
    } else {
        CHECK(status == SD_STATUS_OK);
    }
    sd_dart_exit_free(upscaler);
    if (hit()) {
        CHECK(sd_dart_upscaler_create_v1(options.get(), &upscaler) == kLost);
    }
    return finish();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        std::fprintf(stderr, "usage: %s <scenario> <model> <submit|fence>:<N> [<lora>]\n", argv[0]);
        return 2;
    }
    scenario = argv[1];
    mode     = argv[3];
    sd_dart_log_enable();
    sd_dart_progress_enable();
    if (scenario.rfind("upscale", 0) == 0) return run_upscaler(argv[2]);
    return run_context(argv[2], argc == 5 ? argv[4] : nullptr);
}
