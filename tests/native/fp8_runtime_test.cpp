// Loads a model and generates one image through the guarded wrapper exports,
// as llamadart does, and writes its RGB bytes.
//
// Usage: fp8_runtime_test devices
//        fp8_runtime_test generate <model> <backend> <out.rgb> [<lora> <mode> [<rules> [<max_vram>]]]
//        fp8_runtime_test plan <model> <backend> [<mode>]
//
// The model is one that `exit_teardown_runtime_test make-model` wrote, or an
// FP8 copy of it: it holds its TAESD decoder, so it needs no VAE. <mode> is a
// LoRA apply mode name: auto, merge or forward, and <rules> are
// tensor type rules. Both commands print the log, which holds upstream's
// auto-fit plan and LoRA apply mode warnings; `plan` only loads the model.

#include "image_runtime_options.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

const int kImageSize = 64;

int list_devices() {
    std::vector<char> devices(sd_list_devices(nullptr, 0) + 1);
    sd_list_devices(devices.data(), devices.size());
    std::printf("%s", devices.data());
    return 0;
}

void print_log() {
    std::vector<char> text(4096);
    for (uint64_t sequence = 0;
         (sequence = sd_dart_log_read(sequence, text.data(), text.size(), nullptr, nullptr)) != 0;) {
        std::puts(text.data());
    }
}

int plan(const char* model, const char* backend, const char* mode) {
    sd_dart_log_enable();
    sd_dart_log_set_level(SD_LOG_VERBOSE);
    auto options = image_test::context_options(model, backend, true);
    if (mode)
        image_test::require(sd_opt_set_string(options.get(), "lora_apply_mode", mode));
    sd_ctx_t* context = nullptr;
    const auto status = sd_dart_ctx_create_v2(options.get(), &context);
    sd_dart_exit_free(context);
    return status == SD_STATUS_OK ? 0 : 3;
}

int generate(const char* model, const char* backend, const char* output, const char* lora,
             const char* mode, const char* rules, const char* max_vram) {
    sd_dart_log_enable();
    auto context_options = image_test::context_options(model, backend, true);
    if (rules && *rules)
        image_test::require(sd_opt_set_string(context_options.get(), "tensor_type_rules", rules));
    if (max_vram)
        image_test::require(sd_opt_set_string(context_options.get(), "max_vram", max_vram));
    if (lora)
        image_test::require(sd_opt_set_string(context_options.get(), "lora_apply_mode", mode));
    sd_ctx_t* context = nullptr;
    if (sd_dart_ctx_create_v2(context_options.get(), &context) != SD_STATUS_OK) {
        char error[4096];
        sd_dart_last_error(error, sizeof(error));
        std::fprintf(stderr, "load failed: %s\n", error);
        return 3;
    }

    auto options = image_test::image_options(kImageSize, 2);
    if (lora) {
        const sd_lora_t adapter{false, 1.0f, lora};
        image_test::require(sd_opt_set_loras(options.get(), "loras", &adapter, 1));
    }
    sd_result_t* raw_result = nullptr;
    const auto status = sd_dart_generate_image_v2(context, options.get(), &raw_result);
    image_test::Result result(raw_result, sd_result_free);
    sd_dart_exit_free(context);
    if (status != SD_STATUS_OK) {
        char error[4096];
        sd_dart_last_error(error, sizeof(error));
        std::fprintf(stderr, "generation failed: %s\n", error);
        return 4;
    }
    return sd_result_get_image_count(result.get()) == 1 &&
                   image_test::write_rgb(sd_result_get_image(result.get(), 0), output, kImageSize)
               ? 0 : 5;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "devices") == 0) {
        return list_devices();
    }
    int status = 2;
    if ((argc == 4 || argc == 5) && std::strcmp(argv[1], "plan") == 0) {
        status = plan(argv[2], argv[3], argc == 5 ? argv[4] : nullptr);
    } else if ((argc == 5 || (argc >= 7 && argc <= 9)) && std::strcmp(argv[1], "generate") == 0) {
        status = generate(argv[2], argv[3], argv[4], argc >= 7 ? argv[5] : nullptr,
                          argc >= 7 ? argv[6] : nullptr, argc >= 8 ? argv[7] : nullptr,
                          argc == 9 ? argv[8] : nullptr);
    } else {
        std::fprintf(stderr,
                     "usage: %s devices | generate <model> <backend> <out.rgb> "
                     "[<lora> <mode> [<rules> [<max_vram>]]] | plan <model> <backend> [<mode>]\n",
                     argv[0]);
        return status;
    }
    print_log();
    return status;
}
