#include "image_runtime_options.h"

#include <cstdint>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "devices") {
        std::vector<char> devices(sd_list_devices(nullptr, 0) + 1);
        sd_list_devices(devices.data(), devices.size());
        std::puts(devices.data());
        return 0;
    }
    if (argc != 9 && argc != 12) {
        std::fprintf(stderr, "usage: %s devices | model backend eager vae tae control action output"
                             " [max_vram max_ram params_backend]\n", argv[0]);
        return 2;
    }
    const std::string action = argv[7];
    auto options = image_test::context_options(argv[1], argv[2]);
    image_test::require(sd_opt_set_bool(options.get(), "eager_load", argv[3][0] == '1'));
    if (argc == 12) {
        const char* placement[] = {"max_vram", "max_ram", "params_backend"};
        for (int i = 0; i < 3; ++i) {
            if (argv[9 + i][0])
                image_test::require(sd_opt_set_string(options.get(), placement[i], argv[9 + i]));
        }
    }
    const char* keys[] = {"vae_path", "taesd_path", "control_net_path"};
    for (int i = 0; i < 3; ++i) {
        if (argv[4 + i][0])
            image_test::require(sd_opt_set_string(options.get(), keys[i], argv[4 + i]));
    }

    sd_dart_log_enable();
    sd_dart_progress_enable();
    sd_dart_log_set_level(action == "plan" || action == "plan-generate" ? SD_LOG_VERBOSE : SD_LOG_INFO);
    sd_ctx_t* context = reinterpret_cast<sd_ctx_t*>(1);
    const int before = sd_dart_exit_tracked_count();
    const auto create = action == "intrinsic" ? sd_dart_ctx_create_intrinsic_tiny_v2 : sd_dart_ctx_create_v2;
    const auto status = create(options.get(), &context);
    char error[4096];
    sd_dart_last_error(error, sizeof(error));
    std::printf("create %d context %d tracked %d control %d\n", status, context != nullptr,
                sd_dart_exit_tracked_count() - before, sd_dart_ctx_has_control_net_v2(context));
    if (status != SD_STATUS_OK) {
        std::printf("error: %s\n", error);
        return context == nullptr && sd_dart_exit_tracked_count() == before ? 0 : 3;
    }

    char record[4096];
    uint64_t sequence = 0;
    auto logs = [&](const char* phase) {
        uint64_t next;
        while ((next = sd_dart_log_read(sequence, record, sizeof(record), nullptr, nullptr)) != 0) {
            sequence = next;
            std::printf("%s: %s\n", phase, record);
        }
    };
    logs("create");
    int exit_code = 0;
    if (action == "delete") {
        const bool supported = sd_ctx_supports_image_generation(context);
        const std::string version = sd_get_model_version_name(context);
        const bool control = sd_dart_ctx_has_control_net_v2(context);
        if (!supported || version == "Unknown" || std::remove(argv[1]) != 0 ||
            sd_ctx_supports_image_generation(context) != supported ||
            sd_get_model_version_name(context) != version ||
            sd_dart_ctx_has_control_net_v2(context) != control)
            exit_code = 4;
    } else if (action == "generate" || action == "wait" || action == "control-generate" || action == "plan-generate") {
        if (action == "wait") {
            std::puts("ready");
            std::fflush(stdout);
            if (std::getchar() == EOF)
                return 5;
        }
        const int size = action == "control-generate" ? 512 : 64;
        auto image_options = image_test::image_options(size, 2);
        if (action == "control-generate") {
            if (!sd_dart_ctx_has_control_net_v2(context))
                return 8;
            std::vector<uint8_t> pixels(3 * size * size);
            for (int y = 0; y < size; ++y)
                for (int x = 0; x < size; ++x)
                    for (int c = 0; c < 3; ++c)
                        pixels[3 * (y * size + x) + c] = ((x / 32 + y / 32) % 2) * 255;
            const int64_t shape[] = {3, size, size};
            sd_tensor_t* control = sd_tensor_create(SD_TENSOR_U8, 3, shape, pixels.data(), pixels.size());
            if (!control)
                return 9;
            image_test::require(sd_opt_set_tensor(image_options.get(), "control_image", control));
            sd_tensor_free(control);
        }
        sd_result_t* result = nullptr;
        const auto generated = sd_dart_generate_image_v2(context, image_options.get(), &result);
        sd_dart_progress_t reports[8];
        const auto count = sd_dart_progress_read(0, reports, 8, nullptr);
        std::printf("sampling reports %zu\n", count);
        logs("generate");
        if (generated != SD_STATUS_OK || sd_result_get_image_count(result) != 1 ||
            !image_test::write_rgb(sd_result_get_image(result, 0), argv[8], size)) {
            sd_dart_last_error(error, sizeof(error));
            std::fprintf(stderr, "generate %d: %s\n", generated, error);
            exit_code = 6;
        }
        sd_result_free(result);
    }
    sd_dart_exit_free(context);
    if (sd_dart_ctx_has_control_net_v2(context) || sd_dart_exit_tracked_count() != before)
        return 7;
    return exit_code;
}
