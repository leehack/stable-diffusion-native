#include "image_runtime_options.h"

#include <cstdio>
#include <string>

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "CHECK(%s) failed at %d\n%s\n", #condition, __LINE__, logs().c_str()); return 1; } } while (0)

std::string logs(uint64_t* sequence = nullptr) {
    std::string result;
    char text[8192];
    int32_t level;
    size_t length;
    for (uint64_t next = sequence ? *sequence : 0;
         (next = sd_dart_log_read(next, text, sizeof(text), &level, &length)) != 0;) {
        if (sequence) *sequence = next;
        result.append(text, length);
        result += '\n';
    }
    return result;
}

int main(int argc, char** argv) {
    CHECK(argc == 5);
    const std::string mode = argv[1];
    const bool guarded = mode != "unrestricted-reload";
    const bool external = mode == "refuse-external-tae" || mode == "refuse-external-vae";
    const bool refuse_load = mode == "refuse-full-load" || external;
    sd_dart_log_enable();
    sd_dart_log_set_level(SD_LOG_INFO);
    auto options = image_test::context_options(argv[3], argv[2]);
    image_test::require(sd_opt_set_string(options.get(), "flash_attn_mode", "off"));
    image_test::require(sd_opt_set_string(options.get(), "conv_direct_mode", "off"));
    if (external)
        image_test::require(sd_opt_set_string(options.get(), mode == "refuse-external-tae" ? "taesd_path" : "vae_path", argv[4]));

    sd_ctx_t* context = nullptr;
    const auto create = guarded ? sd_dart_ctx_create_intrinsic_tiny_v2 : sd_dart_ctx_create_v2;
    const auto created = create(options.get(), &context);
    if (refuse_load) {
        CHECK(created == SD_STATUS_UNSUPPORTED && context == nullptr);
        CHECK(sd_dart_exit_tracked_count() == 0);
        const auto recorded = logs();
        CHECK(recorded.find("intrinsic tiny decoder policy rejects") != std::string::npos);
        CHECK(recorded.find(" weights:") == std::string::npos);
        std::puts("POLICY_LOAD_REFUSED_BEFORE_RUNNERS");
        return 0;
    }

    CHECK(created == SD_STATUS_OK && context);
    CHECK(sd_dart_exit_tracked_count() == 1);
    CHECK(std::string(sd_get_model_version_name(context)).find("SDXS") == 0);
    if (mode == "reuse-after-free") {
        // The registry is keyed by the engine allocation inside the context.
        const void* previous_engine = *reinterpret_cast<const void* const*>(context);
        sd_dart_exit_free(context);
        CHECK(sd_dart_exit_tracked_count() == 0);
        auto full = image_test::context_options(argv[4], argv[2]);
        for (int attempt = 0; attempt < 128; ++attempt) {
            sd_ctx_t* raw = nullptr;
            CHECK(sd_ctx_create(full.get(), &raw) == SD_STATUS_OK && raw != nullptr);
            const bool reused = *reinterpret_cast<const void* const*>(raw) == previous_engine;
            const std::string family = reused ? sd_get_model_version_name(raw) : "";
            sd_ctx_free(raw);
            if (reused) {
                CHECK(family != "Unknown" && family.find("SDXS") != 0);
                std::puts("UNRESTRICTED_ENGINE_REUSE");
                return 0;
            }
        }
        CHECK(false);
    }
    uint64_t sequence = 0;
    logs(&sequence);

    if (mode == "refuse-option-swap" || mode == "refuse-checked-option-swap") {
        auto replacement = image_test::context_options(argv[4], argv[2]);
        if (mode == "refuse-option-swap") {
            CHECK(sd_ctx_set_model_options(context, replacement.get()) == SD_STATUS_OK);
        } else {
            CHECK(sd_ctx_set_model_options_for_generation(context, replacement.get(), SD_RESULT_IMAGE) == SD_STATUS_UNSUPPORTED);
            CHECK(std::string(sd_get_model_version_name(context)).find("SDXS") == 0);
        }
    } else if (mode != "unchanged") {
        CHECK(std::rename(argv[4], argv[3]) == 0);
    }
    auto image = image_test::image_options(256, 1);
    image_test::require(sd_opt_set_string(image.get(), "prompt", "a red fox"));
    image_test::require(sd_opt_set_int(image.get(), "seed", 42));
    sd_result_t* raw = nullptr;
    const auto status = sd_dart_generate_image_v2(context, image.get(), &raw);
    image_test::Result result(raw, sd_result_free);
    const auto recorded = logs(&sequence);
    if (mode == "refuse-reload" || mode == "refuse-option-swap") {
        CHECK(status == SD_STATUS_UNSUPPORTED && !result);
        CHECK(recorded.find("intrinsic tiny decoder policy rejects") != std::string::npos);
        CHECK(recorded.find(" weights:") == std::string::npos);
        if (mode == "refuse-reload") {
            CHECK(std::string(sd_get_model_version_name(context)).find("SDXS") == 0);
            image_test::Options video(sd_vid_gen_opt_create(), sd_opt_free);
            sd_result_t* video_result = reinterpret_cast<sd_result_t*>(1);
            CHECK(sd_generate_video(context, video.get(), &video_result) == SD_STATUS_UNSUPPORTED && !video_result);
        }
        std::puts("POLICY_REFRESH_REFUSED_BEFORE_RUNNERS");
    } else {
        CHECK(status == SD_STATUS_OK && sd_result_get_image_count(result.get()) == 1);
        const auto* tensor = sd_result_get_image(result.get(), 0);
        CHECK(sd_tensor_dim(tensor, 1) == 256 && sd_tensor_dim(tensor, 2) == 256);
        const std::string family = sd_get_model_version_name(context);
        CHECK((family.find("SDXS") == 0) == guarded);
        if (mode == "refresh-tiny" || mode == "unrestricted-reload")
            CHECK(recorded.find("VAE weights:") != std::string::npos);
        std::printf("GENERATED %s %s\n", mode.c_str(), family.c_str());
    }
    sd_dart_exit_free(context);
    CHECK(sd_dart_exit_tracked_count() == 0);
    std::puts("CONTEXT_RELEASED");
    return 0;
}
