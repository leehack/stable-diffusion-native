#include "sd_dart_wrapper.h"

#include <cstdio>
#include <cstring>
#include <type_traits>

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "CHECK(%s) failed\n", #condition); return 1; } } while (0)

using Create = sd_status_t (*)(const sd_ctx_opt_t*, sd_ctx_t**);
using Generate = sd_status_t (*)(sd_ctx_t*, const sd_img_gen_opt_t*, sd_result_t**);
static_assert(std::is_same_v<decltype(&sd_dart_ctx_create_v2), Create>);
static_assert(std::is_same_v<decltype(&sd_dart_ctx_create_intrinsic_tiny_v2), Create>);
static_assert(std::is_same_v<decltype(&sd_dart_generate_image_v2), Generate>);
static_assert(std::is_same_v<decltype(&sd_dart_generate_image_required_loras_v2), Generate>);
static_assert(std::is_same_v<decltype(&sd_dart_graph_split_set_threshold), void (*)(uint64_t)>);
static_assert(std::is_same_v<decltype(&sd_dart_graph_split_threshold), uint64_t (*)(void)>);
static_assert(std::is_same_v<decltype(&sd_dart_graph_split_cuts), uint64_t (*)(void)>);
using Convert = bool (*)(const char*, const char*, const char*, const char*, const char*, const char*,
                         const char*, sd_type_t, const char*, bool, int, const sd_lora_t*, int);
static_assert(std::is_same_v<decltype(&convert_with_components), Convert>);

int main(int argc, char** argv) {
    CHECK(argc == 3);
    sd_img_gen_opt_t* image = sd_img_gen_opt_create();
    CHECK(image);
    CHECK(sd_opt_set_int(image, "width", 64) == SD_STATUS_OK);
    CHECK(sd_opt_set_int(image, "width", -1) == SD_STATUS_OUT_OF_RANGE);
    CHECK(sd_opt_set_string(image, "missing_key", "no") == SD_STATUS_UNKNOWN_KEY);
    sd_ctx_t* ctx = reinterpret_cast<sd_ctx_t*>(1);
    CHECK(sd_dart_ctx_create_v2(image, &ctx) != SD_STATUS_OK && !ctx);
    char error[1024];
    CHECK(sd_dart_last_error(error, sizeof(error)) > 0);
    sd_result_t* result = reinterpret_cast<sd_result_t*>(1);
    CHECK(sd_dart_generate_image_v2(nullptr, image, &result) == SD_STATUS_INVALID_ARGUMENT && !result);
    CHECK(sd_dart_last_error(error, sizeof(error)) > 0);
    CHECK(std::strstr(error, "context"));
    sd_opt_free(image);
    sd_result_free(nullptr);
    CHECK(convert_with_components(argv[1], nullptr, nullptr, nullptr, nullptr, nullptr,
                                  argv[2], SD_TYPE_F16, "", false, 1, nullptr, 0));
    std::puts("opaque options, guarded status and output contracts, and conversion passed");
    return 0;
}
