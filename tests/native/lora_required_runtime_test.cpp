// Generates with LoRAs through sd_dart_generate_image() or
// sd_dart_generate_image_required_loras_v1() and reports each generation.
//
// Usage: lora_required_runtime_test <model> <backend> <mode> <calls> <out> <lora>...
//
// The model is one that `exit_teardown_runtime_test make-model` wrote. <mode>
// is a LoRA apply mode name: auto, immediately or at_runtime. <calls> holds
// one letter per step, all on one context: `p` generates with
// sd_dart_generate_image(), `r` with the required-LoRA export, and `x` replaces
// the first <lora> with the file named by SD_LORA_REPLACEMENT, `m` the model
// with the file named by SD_MODEL_REPLACEMENT. Generation n writes its RGB bytes to
// <out>.<n> and prints `call <n> ok` or `call <n> failed: <sd_dart_last_error()>`,
// its messages joined by '|'.
// Each <lora> is a path, applied with multiplier 1. Exits 0 when every call
// ran, whatever it returned; the log follows the calls.

#include "sd_dart_wrapper.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

const int kImageSize = 64;

void print_log() {
    std::vector<char> text(4096);
    for (uint64_t sequence = 0;
         (sequence = sd_dart_log_read(sequence, text.data(), text.size(), nullptr, nullptr)) != 0;) {
        std::printf("%s", text.data());
    }
}

bool replace_file(const char* variable, const char* path) {
    const char* replacement = std::getenv(variable);
    std::ifstream in(replacement != nullptr ? replacement : "", std::ios::binary);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << in.rdbuf();
    return in && out;
}

bool write_image(const sd_image_t& image, const std::string& path) {
    if (image.width != kImageSize || image.height != kImageSize || image.channel != 3) {
        return false;
    }
    const size_t bytes = static_cast<size_t>(kImageSize) * kImageSize * 3;
    FILE* file         = std::fopen(path.c_str(), "wb");
    if (file == nullptr) {
        return false;
    }
    const bool written = std::fwrite(image.data, 1, bytes, file) == bytes;
    return std::fclose(file) == 0 && written;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 7) {
        std::fprintf(stderr, "usage: %s <model> <backend> <mode> <calls> <out> <lora>...\n", argv[0]);
        return 2;
    }
    sd_dart_log_enable();
    sd_ctx_params_t context_params;
    sd_ctx_params_init(&context_params);
    context_params.model_path      = argv[1];
    context_params.taesd_path      = argv[1];
    context_params.backend         = argv[2];
    context_params.lora_apply_mode = str_to_lora_apply_mode(argv[3]);
    if (context_params.lora_apply_mode == LORA_APPLY_MODE_COUNT) {
        std::fprintf(stderr, "unknown LoRA apply mode %s\n", argv[3]);
        return 2;
    }
    sd_ctx_t* context = sd_dart_new_sd_ctx(&context_params);
    if (context == nullptr) {
        std::vector<char> error(4096);
        sd_dart_last_error(error.data(), error.size());
        std::fprintf(stderr, "load failed: %s\n", error.data());
        return 3;
    }

    std::vector<sd_lora_t> loras;
    for (int i = 6; i < argc; ++i) {
        loras.push_back({false, 1.0f, argv[i]});
    }
    sd_img_gen_params_t params;
    sd_img_gen_params_init(&params);
    params.prompt                         = "a lighthouse";
    params.negative_prompt                = "";
    params.width                          = kImageSize;
    params.height                         = kImageSize;
    params.seed                           = 7;
    params.sample_params.sample_steps     = 2;
    params.sample_params.guidance.txt_cfg = 1.0f;
    params.loras                          = loras.data();
    params.lora_count                     = static_cast<uint32_t>(loras.size());

    int status = 0;
    const std::string calls = argv[4];
    for (size_t n = 0; n < calls.size(); ++n) {
        if (calls[n] == 'x' || calls[n] == 'm') {
            const bool model = calls[n] == 'm';
            const char* path = model ? argv[1] : argv[6];
            if (!replace_file(model ? "SD_MODEL_REPLACEMENT" : "SD_LORA_REPLACEMENT", path)) {
                std::fprintf(stderr, "cannot replace %s\n", path);
                status = 2;
                break;
            }
            std::printf("call %zu replaced\n", n);
            continue;
        }
        if (calls[n] != 'p' && calls[n] != 'r') {
            std::fprintf(stderr, "unknown call %c\n", calls[n]);
            status = 2;
            break;
        }
        sd_image_t* images = nullptr;
        int count          = 0;
        const bool ok      = calls[n] == 'r'
                                 ? sd_dart_generate_image_required_loras_v1(context, &params, &images, &count)
                                 : sd_dart_generate_image(context, &params, &images, &count);
        if (!ok) {
            std::vector<char> error(4096);
            sd_dart_last_error(error.data(), error.size());
            for (char& c : error) {
                if (c == '\n') c = '|';
            }
            std::printf("call %zu failed: %s\n", n, error.data());
            if (images != nullptr || count != 0) {
                std::fprintf(stderr, "a failed call %zu returned images\n", n);
                status = 5;
            }
            continue;
        }
        if (images == nullptr || count != 1 || !write_image(images[0], std::string(argv[5]) + "." + std::to_string(n))) {
            std::fprintf(stderr, "call %zu returned unexpected images\n", n);
            status = 5;
        } else {
            std::printf("call %zu ok\n", n);
        }
        free_sd_images(images, count);
    }
    std::fflush(stdout);
    sd_dart_exit_free(context);
    print_log();
    return status;
}
