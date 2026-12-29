// Loads into a buffer that is not host memory and whose set_tensor throws, as
// ggml-vulkan's does on a lost device. The loader calls it on its own threads.

#include "ggml-backend-impl.h"
#include "ggml.h"
#include "model_loader.h"
#include "sd_dart_internal.h"
#include "sd_dart_wrapper.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

namespace {

std::string mode;
std::atomic<int> uploads{0};

void set_tensor(ggml_backend_buffer_t, ggml_tensor*, const void*, size_t, size_t) {
    ++uploads;
    if (mode == "throw") {
        throw std::runtime_error("vk::Queue::submit: ErrorDeviceLost");
    }
    if (mode == "throw-unknown") {
        throw 1;
    }
}

bool log_contains(const char* wanted) {
    char text[SD_DART_LOG_TEXT_SIZE];
    for (uint64_t after = 0; (after = sd_dart_log_read(after, text, sizeof(text), nullptr, nullptr)) != 0;) {
        if (std::strstr(text, wanted) != nullptr) {
            return true;
        }
    }
    return false;
}

int fail(const char* reason) {
    std::fprintf(stderr, "%s\n", reason);
    return 1;
}

// The option check the wrapper makes before a load after a lost device.
int check_cpu_only_options() {
    const struct {
        const char* backend;
        const char* params_backend;
        bool cpu_only;
    } cases[] = {
        {"cpu", nullptr, true}, {"CPU", "", true}, {"cpu", "cpu", true},
        {nullptr, nullptr, false}, {nullptr, "cpu", false}, {"cpu", "disk", false},
        {"vulkan0", nullptr, false}, {"diffusion=cpu", nullptr, false},
    };
    for (bool upscaler : {false, true}) {
        for (const auto& options : cases) {
            sd_opt_t* params = upscaler ? sd_upscaler_opt_create() : sd_ctx_opt_create();
            if (upscaler) sd_opt_set_string(params, "model_path", "model");
            if (options.backend) sd_opt_set_string(params, "backend", options.backend);
            if (options.params_backend) sd_opt_set_string(params, "params_backend", options.params_backend);
            const bool cpu_only = sd_dart_options_are_cpu_only(params, upscaler);
            sd_opt_free(params);
            if (cpu_only != options.cpu_only) {
                std::fprintf(stderr, "backend=%s params_backend=%s\n", options.backend ? options.backend : "-",
                             options.params_backend ? options.params_backend : "-");
                return fail("wrong CPU-only answer");
            }
        }
    }
    return sd_dart_options_are_cpu_only(nullptr, false) ? fail("no options are not CPU-only") : 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "options") == 0) {
        return check_cpu_only_options();
    }
    if (argc != 3) {
        return fail("usage: loader_worker_test options | <model> ok|throw|throw-unknown");
    }
    mode = argv[2];
    sd_dart_log_enable();

    ModelLoader loader;
    if (!loader.init_from_file(argv[1])) {
        return fail("cannot read the model");
    }
    loader.set_n_threads(4);

    ggml_backend_buffer_type buft{};
    ggml_backend_buffer_i iface{};
    iface.set_tensor            = set_tensor;
    ggml_backend_buffer_t buffer = ggml_backend_buffer_init(&buft, iface, nullptr, 1 << 20);

    ggml_context* ggml = ggml_init({1 << 20, nullptr, true});
    static char device_memory[1 << 20];
    std::map<std::string, ggml_tensor*> tensors;
    for (const auto& [name, storage] : loader.get_tensor_storage_map()) {
        ggml_tensor* tensor = ggml_new_tensor_1d(ggml, storage.type, storage.nelements());
        tensor->buffer      = buffer;
        tensor->data        = device_memory;
        tensors[name]       = tensor;
    }

    const bool loaded = loader.load_tensors(tensors);
    std::printf("loaded=%d uploads=%d lost=%d\n", loaded, uploads.load(), sd_dart_gpu_device_lost());
    ggml_free(ggml);
    ggml_backend_buffer_free(buffer);

    if (mode == "ok") {
        return loaded && uploads == static_cast<int>(tensors.size()) && !sd_dart_gpu_device_lost()
                   ? 0
                   : fail("a working load failed");
    }
    if (loaded || uploads == 0) {
        return fail("a failed upload did not fail the load");
    }
    if (!log_contains(mode == "throw" ? "vk::Queue::submit: ErrorDeviceLost" : "unknown exception")) {
        return fail("the reason was not logged");
    }
    return sd_dart_gpu_device_lost() == (mode == "throw") ? 0 : fail("wrong device-lost latch");
}
