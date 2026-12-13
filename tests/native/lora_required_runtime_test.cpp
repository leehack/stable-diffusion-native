// Generates with LoRAs through sd_dart_generate_image_v2() or
// sd_dart_generate_image_required_loras_v2() and reports each generation.
//
// Usage: lora_required_runtime_test <model> <backend> <mode> <calls> <out> <lora>...
//
// The model is one that `exit_teardown_runtime_test make-model` wrote. <mode>
// is a LoRA apply mode name: auto, merge or forward. <calls> holds
// one letter per step, all on one context: `p` generates with
// sd_dart_generate_image_v2(), `r` with the required-LoRA export, `n` generates with no LoRAs, `u` unloads
// the cached variants, and `x` replaces
// the first <lora> with the file named by SD_LORA_REPLACEMENT, `m` the model
// with the file named by SD_MODEL_REPLACEMENT. Generation n writes its RGB bytes to
// <out>.<n> and prints `call <n> ok` or `call <n> failed: <sd_dart_last_error()>`,
// its messages joined by '|'.
// Each <lora> is a path, applied with multiplier 1. Exits 0 when every call
// ran, whatever it returned; the log follows the calls.

#include "image_runtime_options.h"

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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 7) {
        std::fprintf(stderr, "usage: %s <model> <backend> <mode> <calls> <out> <lora>...\n", argv[0]);
        return 2;
    }
    sd_dart_log_enable();
    auto context_options = image_test::context_options(argv[1], argv[2], true);
    image_test::require(sd_opt_set_string(context_options.get(), "lora_apply_mode", argv[3]));
    sd_ctx_t* context = nullptr;
    if (sd_dart_ctx_create_v2(context_options.get(), &context) != SD_STATUS_OK) {
        std::vector<char> error(4096);
        sd_dart_last_error(error.data(), error.size());
        std::fprintf(stderr, "load failed: %s\n", error.data());
        return 3;
    }

    std::vector<sd_lora_t> loras;
    for (int i = 6; i < argc; ++i) {
        const bool high_noise = std::strncmp(argv[i], "high:", 5) == 0;
        loras.push_back({high_noise, 1.0f, argv[i] + (high_noise ? 5 : 0)});
    }
    auto options = image_test::image_options(kImageSize, 2);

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
        if (calls[n] == 'u') {
            image_test::require(sd_dgl_ctx_unload_models(sd_ctx_get_dgl_ctx(context)));
            std::printf("call %zu unloaded\n", n);
            continue;
        }
        if (calls[n] != 'p' && calls[n] != 'r' && calls[n] != 'n') {
            std::fprintf(stderr, "unknown call %c\n", calls[n]);
            status = 2;
            break;
        }
        image_test::require(calls[n] == 'n' ? sd_opt_unset(options.get(), "loras")
                                            : sd_opt_set_loras(options.get(), "loras", loras.data(), loras.size()));
        sd_result_t* raw_result = nullptr;
        const auto generate = calls[n] == 'r' ? sd_dart_generate_image_required_loras_v2 : sd_dart_generate_image_v2;
        const bool ok = generate(context, options.get(), &raw_result) == SD_STATUS_OK;
        image_test::Result result(raw_result, sd_result_free);
        if (!ok) {
            std::vector<char> error(4096);
            sd_dart_last_error(error.data(), error.size());
            for (char& c : error) {
                if (c == '\n') c = '|';
            }
            std::printf("call %zu failed: %s\n", n, error.data());
            if (result) {
                std::fprintf(stderr, "a failed call %zu returned images\n", n);
                status = 5;
            }
            continue;
        }
        const auto path = std::string(argv[5]) + "." + std::to_string(n);
        if (sd_result_get_image_count(result.get()) != 1 ||
            !image_test::write_rgb(sd_result_get_image(result.get(), 0), path.c_str(), kImageSize)) {
            std::fprintf(stderr, "call %zu returned unexpected images\n", n);
            status = 5;
        } else {
            std::printf("call %zu ok\n", n);
        }
    }
    std::fflush(stdout);
    sd_dart_exit_free(context);
    print_log();
    return status;
}
