// What the program runner hands on of a reference image. Links
// src/sd_dart_program.cpp against stand-ins for everything it calls.
#include "sd_dart_wrapper.h"
#include "sd_dart_internal.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(condition)                                        \
    do {                                                        \
        if (!(condition)) {                                     \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
            std::exit(1);                                       \
        }                                                       \
    } while (0)

struct sd_tensor_t {
    sd_tensor_type_t type;
    int64_t shape[3];
    std::vector<uint8_t> data;
};

namespace {
int created = 0;
int freed = 0;
const sd_tensor_t* bound = nullptr;
std::vector<uint8_t> bound_pixels;
int64_t bound_width = 0;
int64_t bound_height = 0;
}  // namespace

sd_tensor_t* sd_tensor_create(sd_tensor_type_t type, size_t, const int64_t* shape, const void* data, size_t size) {
    ++created;
    const auto* bytes = static_cast<const uint8_t*>(data);
    return new sd_tensor_t{type, {shape[0], shape[1], shape[2]}, {bytes, bytes + size}};
}
void sd_tensor_free(sd_tensor_t* tensor) {
    ++freed;
    delete tensor;
}
sd_tensor_type_t sd_tensor_type(const sd_tensor_t* tensor) { return tensor->type; }
size_t sd_tensor_rank(const sd_tensor_t*) { return 3; }
int64_t sd_tensor_dim(const sd_tensor_t* tensor, size_t axis) { return tensor->shape[axis]; }
const void* sd_tensor_data(const sd_tensor_t* tensor) { return tensor->data.data(); }

sd_status_t sd_dart_exit_run_program(sd_ctx_t*, const SdDartProgram& program, sd_result_t**) {
    CHECK(program.invalid.empty() && program.tensors.size() == 1);
    bound = program.tensors.front().second;
    bound_width = bound->shape[1];
    bound_height = bound->shape[2];
    bound_pixels = bound->data;
    return SD_STATUS_OK;
}
sd_status_t sd_dart_program_compile_impl(const SdDartProgram& program) {
    CHECK(std::string(program.body).find("pooled = false, clip_skip = 2)") != std::string::npos);
    CHECK(std::string(program.body).find("pooled = false, clip_skip = 2, zero_input = true)") != std::string::npos);
    CHECK(std::string(program.body).find("zeros_like(ip_embedding)") == std::string::npos);
    return SD_STATUS_OK;
}
std::string sd_dart_check_ip_adapter_files(const SdDartProgram&, int) { return ""; }
SdDartStaticsCall::SdDartStaticsCall() : counted_(false) {}
SdDartStaticsCall::~SdDartStaticsCall() {}

namespace {

// Each pixel holds its column and row.
void run(int64_t width, int64_t height, int64_t expected_width, int64_t expected_height) {
    std::vector<uint8_t> pixels;
    for (int64_t y = 0; y < height; ++y)
        for (int64_t x = 0; x < width; ++x)
            pixels.insert(pixels.end(), {static_cast<uint8_t>(x), static_cast<uint8_t>(y), 9});
    sd_tensor_t image{SD_TENSOR_U8, {3, width, height}, pixels};
    const sd_tensor_t* images[]{&image};
    const auto text = [](const char* name) {
        return sd_dart_program_input_t{name, SD_DART_PROGRAM_INPUT_STRING, "x", 0, 0, nullptr, 0};
    };
    const auto number = [](const char* name, int32_t kind) {
        return sd_dart_program_input_t{name, kind, nullptr, 64, 1, nullptr, 0};
    };
    const std::vector<sd_dart_program_input_t> inputs{
        text("prompt"), text("method"), text("scheduler"), text("ip_vision_path"), text("ip_adapter_path"),
        number("width", SD_DART_PROGRAM_INPUT_INT), number("height", SD_DART_PROGRAM_INPUT_INT),
        number("steps", SD_DART_PROGRAM_INPUT_INT), number("seed", SD_DART_PROGRAM_INPUT_INT),
        number("cfg_scale", SD_DART_PROGRAM_INPUT_FLOAT), number("eta", SD_DART_PROGRAM_INPUT_FLOAT),
        number("ip_strength", SD_DART_PROGRAM_INPUT_FLOAT),
        {"ip_reference", SD_DART_PROGRAM_INPUT_TENSOR, nullptr, 0, 0, images, 1}};
    const int before = created;
    CHECK(sd_dart_run_image_program_v1(nullptr, SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG, inputs.data(),
                                       inputs.size(), nullptr) == SD_STATUS_OK);
    CHECK(bound_width == expected_width && bound_height == expected_height);
    const bool unchanged = width == expected_width && height == expected_height;
    CHECK((bound == &image) == unchanged && created == before + !unchanged && created == freed);
    const int64_t left = (width - expected_width) / 2;
    const int64_t top = (height - expected_height) / 2;
    for (int64_t y = 0; y < expected_height; ++y)
        for (int64_t x = 0; x < expected_width; ++x) {
            const auto* pixel = bound_pixels.data() + 3 * (y * expected_width + x);
            CHECK(pixel[0] == static_cast<uint8_t>(x + left) && pixel[1] == static_cast<uint8_t>(y + top));
        }
}

}  // namespace

int main() {
    static_assert(SD_DART_PROGRAM_PLAIN_TXT2IMG == 0);
    static_assert(SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG == 1);
    static_assert(SD_DART_PROGRAM_IP_ADAPTER_SD1_PLUS_TXT2IMG == 2);
    CHECK(sd_dart_program_status_v1(SD_DART_PROGRAM_IP_ADAPTER_SD1_PLUS_TXT2IMG) == SD_STATUS_OK);
    run(64, 64, 64, 64);
    run(256, 64, 256, 64);
    run(64, 256, 64, 256);
    run(4096, 1, 4, 1);
    run(1, 4096, 1, 4);
    run(4096, 16, 64, 16);
    run(17, 100, 17, 68);
}
