#include "image_runtime_options.h"

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "CHECK(%s) failed at %d\n", #condition, __LINE__); return 1; } } while (0)

int main(int argc, char** argv) {
    CHECK(argc == 4 || argc == 5);
    const bool refresh = std::strcmp(argv[2], "-") != 0;
    const bool custom = argc == 5;
    const bool reject = refresh && std::strcmp(argv[3], "ays") == 0 && !custom;
    sd_dart_log_enable();
    sd_dart_log_set_level(SD_LOG_INFO);
    sd_dart_progress_enable();

    auto options = image_test::context_options(argv[1], "cpu");
    image_test::require(sd_opt_set_string(options.get(), "flash_attn_mode", "off"));
    image_test::require(sd_opt_set_string(options.get(), "conv_direct_mode", "off"));
    sd_ctx_t* raw_context = nullptr;
    image_test::require(sd_dart_ctx_create_v2(options.get(), &raw_context));
    std::unique_ptr<sd_ctx_t, decltype(&sd_dart_exit_free)> context(raw_context, sd_dart_exit_free);
    CHECK(std::strcmp(sd_get_model_version_name(context.get()), "SDXS (512-DS)") == 0);

    if (refresh) {
        CHECK(std::rename(argv[2], argv[1]) == 0);
    }
    auto image = image_test::image_options(256, 2);
    image_test::require(sd_opt_set_string(image.get(), "sample.scheduler", argv[3]));
    if (custom) {
        const float sigmas[] = {14.6f, 1.0f, 0.0f};
        image_test::require(sd_opt_set_floats(image.get(), "sample.sigmas", sigmas, 3));
    }
    auto* raw_result = reinterpret_cast<sd_result_t*>(1);
    const auto status = sd_dart_generate_image_v2(context.get(), image.get(), &raw_result);
    CHECK(raw_result != reinterpret_cast<sd_result_t*>(1));
    image_test::Result result(raw_result, sd_result_free);

    char error[1024] = {};
    sd_dart_last_error(error, sizeof(error));
    std::fprintf(stderr, "generation status %d: %s\n", status, error);
    if (refresh) {
        CHECK(std::strcmp(sd_get_model_version_name(context.get()), "SD 2.x") == 0);
    }
    sd_dart_progress_t reports[16];
    const auto count = sd_dart_progress_read(0, reports, 16, nullptr);
    if (reject) {
        CHECK(status == SD_STATUS_UNSUPPORTED && !result);
        CHECK(std::strstr(error, "ays") && std::strstr(error, "SD 2.x"));
        CHECK(count == 0);
    } else {
        CHECK(status == SD_STATUS_OK && result && sd_result_get_image_count(result.get()) == 1);
        CHECK(count > 0);
    }
    context.reset();
    CHECK(sd_dart_exit_tracked_count() == 0);
    return 0;
}
