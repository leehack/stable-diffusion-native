#ifndef SD_TEST_IMAGE_RUNTIME_OPTIONS_H
#define SD_TEST_IMAGE_RUNTIME_OPTIONS_H

#include "sd_dart_wrapper.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace image_test {

using Options = std::unique_ptr<sd_opt_t, decltype(&sd_opt_free)>;
using Result = std::unique_ptr<sd_result_t, decltype(&sd_result_free)>;

inline void require(sd_status_t status) {
    if (status != SD_STATUS_OK) {
        std::fprintf(stderr, "option status %d: %s\n", status, sd_get_last_error());
        std::exit(2);
    }
}

inline Options context_options(const char* model, const char* backend, bool embedded_tae = false) {
    Options options(sd_ctx_opt_create(), sd_opt_free);
    require(sd_opt_set_string(options.get(), "model_path", model));
    if (embedded_tae)
        require(sd_opt_set_string(options.get(), "taesd_path", model));
    if (std::strcmp(backend, "default") != 0)
        require(sd_opt_set_string(options.get(), "backend", backend));
    require(sd_opt_set_int(options.get(), "n_threads", 2));
    return options;
}

inline Options image_options(int size, int steps) {
    Options options(sd_img_gen_opt_create(), sd_opt_free);
    require(sd_opt_set_string(options.get(), "prompt", "a lighthouse"));
    require(sd_opt_set_int(options.get(), "width", size));
    require(sd_opt_set_int(options.get(), "height", size));
    require(sd_opt_set_int(options.get(), "seed", 7));
    require(sd_opt_set_int(options.get(), "sample.steps", steps));
    require(sd_opt_set_float(options.get(), "sample.guidance.txt_cfg", 1.0));
    return options;
}

// The request of image_options() as owner program inputs.
inline std::vector<sd_dart_program_input_t> program_inputs(int size, int steps) {
    const auto text = [](const char* name, const char* value) {
        return sd_dart_program_input_t{name, SD_DART_PROGRAM_INPUT_STRING, value, 0, 0, nullptr, 0};
    };
    const auto integer = [](const char* name, int64_t value) {
        return sd_dart_program_input_t{name, SD_DART_PROGRAM_INPUT_INT, nullptr, value, 0, nullptr, 0};
    };
    const auto number = [](const char* name, double value) {
        return sd_dart_program_input_t{name, SD_DART_PROGRAM_INPUT_FLOAT, nullptr, 0, value, nullptr, 0};
    };
    return {text("prompt", "a lighthouse"), integer("width", size), integer("height", size),
            integer("seed", 7), integer("steps", steps), number("cfg_scale", 1.0),
            text("method", "euler"), text("scheduler", "discrete"), number("eta", 0)};
}

inline Options upscaler_options(const char* model, const char* backend, int tile) {
    Options options(sd_upscaler_opt_create(), sd_opt_free);
    require(sd_opt_set_string(options.get(), "model_path", model));
    if (std::strcmp(backend, "default") != 0)
        require(sd_opt_set_string(options.get(), "backend", backend));
    require(sd_opt_set_int(options.get(), "n_threads", 2));
    require(sd_opt_set_int(options.get(), "tile_size", tile));
    return options;
}

inline Options upscale_options(int width, int height, int repeats,
                               const std::vector<uint8_t>& pixels) {
    const int64_t shape[]{3, width, height};
    std::unique_ptr<sd_tensor_t, decltype(&sd_tensor_free)> image(
        sd_tensor_create(SD_TENSOR_U8, 3, shape, pixels.data(), pixels.size()), sd_tensor_free);
    Options options(sd_upscale_opt_create(), sd_opt_free);
    require(sd_opt_set_tensor(options.get(), "image", image.get()));
    require(sd_opt_set_int(options.get(), "repeats", repeats));
    return options;
}

inline Options upscale_options(int width, int height, int repeats = 1) {
    return upscale_options(width, height, repeats, std::vector<uint8_t>(size_t(width) * height * 3, 127));
}

inline bool write_rgb(const sd_tensor_t* image, const char* path, int size) {
    if (!image || sd_tensor_type(image) != SD_TENSOR_U8 || sd_tensor_rank(image) != 3 ||
        sd_tensor_dim(image, 0) != 3 || sd_tensor_dim(image, 1) != size || sd_tensor_dim(image, 2) != size)
        return false;
    FILE* file = std::fopen(path, "wb");
    if (!file)
        return false;
    const size_t bytes = static_cast<size_t>(size) * size * 3;
    const bool written = std::fwrite(sd_tensor_data(image), 1, bytes, file) == bytes;
    return std::fclose(file) == 0 && written;
}

}  // namespace image_test

#endif  // SD_TEST_IMAGE_RUNTIME_OPTIONS_H
