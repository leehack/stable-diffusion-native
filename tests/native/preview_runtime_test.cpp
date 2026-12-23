#include "image_runtime_options.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <vector>
#include <string>
#include <thread>

#include <sys/resource.h>

namespace {

using Clock = std::chrono::steady_clock;

struct Run {
    std::vector<uint8_t> final;
    std::vector<uint8_t> first_frame;
    std::vector<uint8_t> last_frame;
};

Run generate(sd_ctx_t* context, const sd_img_gen_opt_t* options, int interval) {
    const sd_dart_preview_opt_t preview{
        interval == 0 ? 0 : sd_dart_preview_next_id(),
        SD_DART_PREVIEW_MODE_PROJ, interval, 0};
    const auto start = Clock::now();
    sd_result_t* result = nullptr;
    std::atomic<bool> done{false};
    sd_status_t status = SD_STATUS_BUSY;
    char error[4096]{};
    std::thread worker([&] {
        status = interval == 0
            ? sd_dart_generate_image_v2(context, options, &result)
            : sd_dart_generate_image_preview_v1(context, options, &preview, &result);
        if (status != SD_STATUS_OK) sd_dart_last_error(error, sizeof(error));
        done.store(true);
    });

    Run run;
    std::vector<uint8_t> pixels(interval == 0 ? 0 : SD_DART_PREVIEW_MAX_BYTES);
    sd_dart_preview_t frame{};
    uint64_t sequence = 0;
    double first_ms = 0.0;
    auto read = [&] {
        const auto got = sd_dart_preview_read(preview.request_id, sequence, &frame, pixels.data(), pixels.size());
        if (got == SD_DART_PREVIEW_READ_EMPTY) return;
        assert(interval > 0 && got == SD_DART_PREVIEW_READ_OK);
        assert(frame.width == 64 && frame.height == 64 && frame.channels == 3 && frame.byte_size == 12288);
        assert(frame.sample_pass == 1 && frame.step > 0 && frame.step <= 4 &&
               frame.step % interval == 0 && frame.steps == 4);
        sequence = frame.sequence;
        auto end = pixels.begin() + frame.byte_size;
        const auto [min, max] = std::minmax_element(pixels.begin(), end);
        assert(*max > *min);
        run.last_frame.assign(pixels.begin(), end);
        if (run.first_frame.empty()) {
            run.first_frame = run.last_frame;
            first_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }
    };
    while (!done.load()) {
        if (interval != 0) read();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    worker.join();
    const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    if (interval != 0) read();
    if (status != SD_STATUS_OK) {
        std::fprintf(stderr, "generation status %d: %s\n", status, error);
        std::exit(2);
    }
    assert(sd_result_get_image_count(result) == 1);
    const auto* final = sd_result_get_image(result, 0);
    const auto* bytes = static_cast<const uint8_t*>(sd_tensor_data(final));
    run.final.assign(bytes, bytes + sd_tensor_byte_size(final));
    sd_result_free(result);
    if (interval != 0) {
        assert(frame.step == 4 && sequence + frame.dropped >= static_cast<uint64_t>(4 / interval));
        assert(!run.first_frame.empty() && run.first_frame != run.last_frame);
    }
    rusage usage{};
    assert(getrusage(RUSAGE_SELF, &usage) == 0);
#ifdef __APPLE__
    const long rss_bytes = usage.ru_maxrss;
#else
    const long rss_bytes = usage.ru_maxrss * 1024;
#endif
    std::printf("interval=%d elapsed_ms=%.2f first_preview_ms=%.2f sequence=%llu dropped=%llu peak_rss_bytes=%ld\n",
                interval, elapsed, first_ms, static_cast<unsigned long long>(sequence),
                static_cast<unsigned long long>(frame.dropped), rss_bytes);
    return run;
}

}  // namespace

int main(int argc, char** argv) {
    assert(argc == 4);
    const std::string mode = argv[3];
    const bool sdxs = std::strstr(argv[1], "sdxs-") != nullptr;
    auto opts = image_test::context_options(argv[1], argv[2]);
    image_test::require(sd_opt_set_bool(opts.get(), "eager_load", true));
    sd_ctx_t* context = nullptr;
    const auto create = sdxs ? sd_dart_ctx_create_intrinsic_tiny_v2 : sd_dart_ctx_create_v2;
    if (const auto status = create(opts.get(), &context); status != SD_STATUS_OK) {
        char error[4096]{};
        sd_dart_last_error(error, sizeof(error));
        std::fprintf(stderr, "context status %d: %s\n", status, error);
        return 2;
    }
    std::printf("model=%s backend=%s mode=%s\n", sd_get_model_version_name(context), argv[2], argv[3]);
    assert(sd_dart_ctx_supports_preview_v1(context, SD_DART_PREVIEW_MODE_PROJ));
    auto options = image_test::image_options(512, 4);
    if (mode == "compare") {
        const auto before = generate(context, options.get(), 0);
        const bool cpu = std::strcmp(argv[2], "cpu") == 0;
        const auto repeat = cpu ? Run{} : generate(context, options.get(), 0);
        const auto every_step = generate(context, options.get(), 1);
        const auto every_other = generate(context, options.get(), 2);
        const auto after = generate(context, options.get(), 0);
        const bool stable = (cpu || before.final == repeat.final) && before.final == after.final;
        const bool equal = before.final == every_step.final && before.final == every_other.final;
        std::printf("ordinary_repeat=%d final_parity=%d bytes=%zu\n", stable, equal, before.final.size());
        if (cpu || stable) assert(stable && equal);
    } else {
        generate(context, options.get(), std::stoi(mode));
    }
    sd_dart_exit_free(context);
}
