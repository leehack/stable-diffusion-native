// Loads a model, generates once and reports the largest `operator new` request
// a thread other than the caller's made meanwhile.
//
// Usage: loader_scratch_runtime_test devices
//        loader_scratch_runtime_test run <model> <backend> <output.rgb>
//
// upstream's loader reads and converts tensors on its own threads. This
// program replaces the process's `operator new`, which the library's vectors
// use too, so a loader that takes its tensor-sized scratch from the heap shows
// up as `WORKER_NEW <bytes>`.

#include "image_runtime_options.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <new>
#include <pthread.h>
#include <vector>

static std::atomic<size_t> largest_worker_new{0};

// Metal's own threads allocate too; only the library's requests count.
static bool from_library(void* caller) {
    Dl_info info;
    return dladdr(caller, &info) != 0 && info.dli_fname != nullptr &&
           std::strstr(info.dli_fname, "libstable-diffusion") != nullptr;
}

extern "C" void sd_test_vm_report();

void* operator new(size_t size) {
    size_t seen = largest_worker_new.load();
    if (size > seen && pthread_main_np() == 0 && from_library(__builtin_return_address(0))) {
        while (size > seen && !largest_worker_new.compare_exchange_weak(seen, size)) {
        }
    }
    void* memory = std::malloc(size == 0 ? 1 : size);
    if (memory == nullptr) {
        throw std::bad_alloc();
    }
    return memory;
}

void operator delete(void* memory) noexcept {
    std::free(memory);
}

namespace {

int list_devices() {
    std::vector<char> devices(sd_list_devices(nullptr, 0) + 1);
    sd_list_devices(devices.data(), devices.size());
    std::printf("%s", devices.data());
    return 0;
}

int fail(const char* what) {
    std::vector<char> error(4096);
    sd_dart_last_error(error.data(), error.size());
    std::fprintf(stderr, "%s: %s\n", what, error.data());
    return 3;
}

int run(const char* model, const char* backend, const char* output) {
    sd_dart_log_enable();
    auto context_options = image_test::context_options(model, backend, true);
    image_test::require(sd_opt_set_int(context_options.get(), "n_threads", 1));
    sd_ctx_t* context = nullptr;
    if (sd_dart_ctx_create_v2(context_options.get(), &context) != SD_STATUS_OK)
        return fail("load failed");
    auto options = image_test::image_options(64, 1);
    sd_result_t* raw_result = nullptr;
    const auto status = sd_dart_generate_image_v2(context, options.get(), &raw_result);
    image_test::Result result(raw_result, sd_result_free);
    sd_dart_exit_free(context);
    if (status != SD_STATUS_OK)
        return fail("generation failed");
    if (sd_result_get_image_count(result.get()) != 1 ||
        !image_test::write_rgb(sd_result_get_image(result.get(), 0), output, 64))
        return fail("cannot write image");
    std::printf("WORKER_NEW %zu\n", largest_worker_new.load());
    sd_test_vm_report();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "devices") == 0) {
        return list_devices();
    }
    if (argc == 5 && std::strcmp(argv[1], "run") == 0) {
        return run(argv[2], argv[3], argv[4]);
    }
    std::fprintf(stderr, "usage: %s devices | run <model> <backend> <output.rgb>\n", argv[0]);
    return 2;
}
