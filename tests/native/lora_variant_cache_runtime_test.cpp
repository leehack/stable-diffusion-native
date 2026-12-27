#include "image_runtime_options.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

namespace {

constexpr int kImageSize = 64;

enum class CancelAt { None, Merge, Sampling };

struct LogState {
    sd_ctx_t* context = nullptr;
    std::atomic<CancelAt> cancel_at{CancelAt::None};
};

void report_log(sd_log_level_t level, const char* text, void* userdata) {
    auto& state = *static_cast<LogState*>(userdata);
    if (level >= SD_LOG_VERBOSE)
        std::fputs(text, stdout);
    const auto cancel_at = state.cancel_at.load();
    const bool merge = cancel_at == CancelAt::Merge && std::strstr(text, "LoRA tensors have been applied");
    const bool sampling = cancel_at == CancelAt::Sampling && std::strstr(text, "sampling started:");
    if ((merge || sampling) && state.cancel_at.exchange(CancelAt::None) != CancelAt::None) {
        std::puts(merge ? "cancel during merge" : "cancel at sampling");
        sd_dart_cancel_generation(state.context, SD_CANCEL_ALL);
    }
}

image_test::Options context_options(const char* model, const char* backend) {
    auto options = image_test::context_options(model, backend, true);
    image_test::require(sd_opt_set_string(options.get(), "lora_apply_mode", "merge"));
    if (const char* max_vram = std::getenv("SD_LORA_VARIANT_MAX_VRAM"))
        image_test::require(sd_opt_set_string(options.get(), "max_vram", max_vram));
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 8) {
        std::fprintf(stderr, "usage: %s <model> <replacement> <backend> <out> <a> <b> <call>...\n", argv[0]);
        return 2;
    }

    sd_dart_log_enable();
    static LogState state;
    sd_set_log_callback(report_log, &state, false);
    auto load = context_options(argv[1], argv[3]);
    image_test::require(sd_dart_ctx_create_v2(load.get(), &state.context));
    std::unique_ptr<sd_ctx_t, decltype(&sd_dart_exit_free)> context(state.context, sd_dart_exit_free);

    auto options = image_test::image_options(kImageSize, 2);
    for (int i = 7; i < argc; ++i) {
        const int call = i - 7;
        std::printf("begin %d\n", call);
        if (std::strcmp(argv[i], "replace") == 0) {
            auto replacement = context_options(argv[2], argv[3]);
            image_test::require(sd_ctx_set_model_options(context.get(), replacement.get()));
            std::printf("end %d replaced\n", call);
            continue;
        }

        int batch = 1;
        const char* selection = argv[i];
        if (*selection == '!' || *selection == '~') {
            state.cancel_at.store(*selection == '!' ? CancelAt::Merge : CancelAt::Sampling);
            ++selection;
        }
        if (*selection == '*') {
            batch = 2;
            ++selection;
        }
        image_test::require(sd_opt_set_int(options.get(), "batch_count", batch));
        const bool plain = std::strcmp(selection, "plain") == 0;
        if (plain) {
            image_test::require(sd_opt_unset(options.get(), "loras"));
        } else {
            char* end = nullptr;
            sd_lora_t loras[2]{{false, std::strtof(selection, &end), argv[5]}, {false, 0.0f, argv[6]}};
            const bool pair = *end == '+';
            if (pair)
                loras[1].multiplier = std::strtof(end + 1, &end);
            if (*end != '\0')
                return 2;
            image_test::require(sd_opt_set_loras(options.get(), "loras", loras, pair ? 2 : 1));
        }

        sd_result_t* raw = nullptr;
        const auto generate = plain ? sd_dart_generate_image_v2 : sd_dart_generate_image_required_loras_v2;
        const auto status = generate(context.get(), options.get(), &raw);
        image_test::Result result(raw, sd_result_free);
        if (status == SD_STATUS_CANCELLED && !result) {
            std::printf("end %d cancelled\n", call);
            continue;
        }
        if (status != SD_STATUS_OK || !result || sd_result_get_image_count(result.get()) != batch) {
            char error[4096]{};
            sd_dart_last_error(error, sizeof(error));
            std::fprintf(stderr, "generation %d returned %d: %s\n", call, status, error);
            return 3;
        }
        for (int j = 0; j < batch; ++j) {
            const auto path = std::string(argv[4]) + "." + std::to_string(call) + "." + std::to_string(j);
            if (!image_test::write_rgb(sd_result_get_image(result.get(), j), path.c_str(), kImageSize))
                return 4;
        }
        std::printf("end %d ok\n", call);
    }

    image_test::require(sd_dgl_ctx_unload_models(sd_ctx_get_dgl_ctx(context.get())));
}
