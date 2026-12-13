// Generates with the graph split at each given threshold, in one context, and
// reports the cuts the library made.
//
// Usage: graph_split_runtime_test devices
//        graph_split_runtime_test run <model> <backend> <out-prefix> <threshold>...
//
// The model is one that `exit_teardown_runtime_test make-model` wrote: it
// holds its TAESD decoder, so it needs no VAE. Prints `DEFAULT <threshold>`
// before anything else, then per threshold `RUN <i> <threshold> <getter>
// <cuts>` with the process-wide cut count after that generation, and writes
// image i's RGB bytes to <out-prefix>.<i>.rgb.

#include "image_runtime_options.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <atomic>
#include <thread>

namespace {

const int kImageSize = 64;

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

int run(const char* model, const char* backend, const std::string& prefix, int count, char** thresholds) {
    sd_dart_log_enable();
    sd_dart_progress_enable();
    std::printf("DEFAULT %llu\n", static_cast<unsigned long long>(sd_dart_graph_split_threshold()));
    auto context_options = image_test::context_options(model, backend, true);
    sd_ctx_t* context = nullptr;
    if (sd_dart_ctx_create_v2(context_options.get(), &context) != SD_STATUS_OK)
        return fail("load failed");
    auto options = image_test::image_options(kImageSize, 2);
    int status = 0;
    for (int i = 0; i < count && status == 0; ++i) {
        sd_dart_graph_split_set_threshold(std::strtoull(thresholds[i], nullptr, 10));
        sd_result_t* result = nullptr;
        if (sd_dart_generate_image_v2(context, options.get(), &result) != SD_STATUS_OK) {
            status = fail("generation failed");
            break;
        }
        const auto path = prefix + "." + std::to_string(i) + ".rgb";
        if (sd_result_get_image_count(result) != 1 ||
            !image_test::write_rgb(sd_result_get_image(result, 0), path.c_str(), kImageSize))
            status = 5;
        sd_result_free(result);
        std::printf("RUN %d %s %llu %llu\n", i, thresholds[i],
                    static_cast<unsigned long long>(sd_dart_graph_split_threshold()),
                    static_cast<unsigned long long>(sd_dart_graph_split_cuts()));
    }
    if (status == 0) {
        sd_dart_graph_split_set_threshold(4096);
        uint64_t latest = 0;
        sd_dart_progress_read(0, nullptr, 0, &latest);
        std::atomic<bool> done{false}, cancelled{false};
        std::thread canceller([&] {
            while (!done.load()) {
                sd_dart_progress_t reports[32];
                const size_t n = sd_dart_progress_read(latest, reports, 32, nullptr);
                for (size_t i = 0; i < n; ++i) {
                    latest = reports[i].sequence;
                    if (reports[i].steps == 30 && reports[i].step > 0) cancelled.store(true);
                }
                if (cancelled.load()) sd_dart_cancel_generation(context, SD_CANCEL_ALL);
                std::this_thread::yield();
            }
        });
        image_test::require(sd_opt_set_int(options.get(), "sample.steps", 30));
        sd_result_t* result = reinterpret_cast<sd_result_t*>(1);
        const auto cancelled_status = sd_dart_generate_image_v2(context, options.get(), &result);
        done.store(true);
        canceller.join();
        if (!cancelled.load() || cancelled_status != SD_STATUS_CANCELLED || result != nullptr) {
            status = fail("split generation did not cancel with cleared output");
            sd_result_free(result);
        } else {
            image_test::require(sd_opt_set_int(options.get(), "sample.steps", 2));
            if (sd_dart_generate_image_v2(context, options.get(), &result) != SD_STATUS_OK ||
                sd_result_get_image_count(result) != 1) {
                status = fail("split context did not recover after cancellation");
                sd_result_free(result);
            } else {
                const auto path = prefix + ".recovered.rgb";
                status = image_test::write_rgb(sd_result_get_image(result, 0), path.c_str(), kImageSize) ? 0 : 5;
                sd_result_free(result);
                std::puts("CANCELLED_AND_RECOVERED");
            }
        }
    }
    sd_dart_exit_free(context);
    return status;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "devices") == 0) {
        return list_devices();
    }
    if (argc >= 6 && std::strcmp(argv[1], "run") == 0) {
        return run(argv[2], argv[3], argv[4], argc - 5, argv + 5);
    }
    std::fprintf(stderr, "usage: %s devices | run <model> <backend> <out-prefix> <threshold>...\n", argv[0]);
    return 2;
}
