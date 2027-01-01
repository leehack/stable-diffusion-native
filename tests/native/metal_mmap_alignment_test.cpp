#include "core/ggml_extend_backend.h"
#include "ggml-alloc.h"
#include "model_loader.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <memory>

#define CHECK(condition) do { \
    if (!(condition)) { \
        std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
        return 1; \
    } \
} while (0)

int main(int argc, char** argv) {
    CHECK(argc == 3);
    const bool metal = std::strcmp(argv[2], "metal") == 0;
    const auto name = sd_backend_resolve_name(metal ? "MTL0" : "cpu");
    auto* device = ggml_backend_dev_by_name(name.c_str());
    if (metal && !device) return 77;
    CHECK(device);
    ModelLoader loader;
    CHECK(loader.init_from_file(argv[1]));

    std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
        ggml_init({5 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    CHECK(context);
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
        ggml_backend_dev_init(device, nullptr), ggml_backend_free);
    if (metal && !backend) return 77;
    CHECK(backend);

    auto* aligned_f16 = ggml_new_tensor_2d(context.get(), GGML_TYPE_F16, 4, 1);
    auto* split_f16 = ggml_new_tensor_2d(context.get(), GGML_TYPE_F16, 4, 1);
    auto* aligned_f32 = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, 4, 1);
    auto* split_f32 = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, 4, 1);
    auto* unaligned = ggml_new_tensor_2d(context.get(), GGML_TYPE_F16, 4, 1);
    std::map<std::string, ggml_tensor*> tensors{
        {"aligned_f16", aligned_f16}, {"split_f16", split_f16},
        {"aligned_f32", aligned_f32}, {"split_f32", split_f32}, {"unaligned", unaligned},
    };
    auto mapped = loader.mmap_tensors(tensors, {}, false, metal ? device : nullptr);
    if (metal && mapped.empty()) return 77;
    CHECK(!mapped.empty());
    CHECK(aligned_f16->buffer && aligned_f32->buffer);
    CHECK(loader.is_mmap_buffer(aligned_f16->buffer) && loader.is_mmap_buffer(aligned_f32->buffer));
    if (metal) {
        CHECK(!split_f16->buffer && !split_f32->buffer);
    } else {
        CHECK(loader.is_mmap_buffer(split_f16->buffer) && loader.is_mmap_buffer(split_f32->buffer));
    }
    CHECK(!unaligned->buffer);

    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> copied(
        ggml_backend_alloc_ctx_tensors(context.get(), backend.get()), ggml_backend_buffer_free);
    CHECK(copied && unaligned->buffer == copied.get());
    if (metal)
        CHECK(split_f16->buffer == copied.get() && split_f32->buffer == copied.get());
    CHECK(loader.load_tensors(tensors, {}, true));

    std::array<uint16_t, 4> f16{};
    std::array<float, 4> f32{};
    const std::array<uint16_t, 4> fp16_values{0x3c00, 0x4000, 0x4200, 0x4400};
    const std::array<float, 4> fp32_values{5, 6, 7, 8};
    for (auto* tensor : {aligned_f16, split_f16, unaligned}) {
        ggml_backend_tensor_get(tensor, f16.data(), 0, sizeof(f16));
        CHECK(f16 == fp16_values);
    }
    for (auto* tensor : {aligned_f32, split_f32}) {
        ggml_backend_tensor_get(tensor, f32.data(), 0, sizeof(f32));
        CHECK(f32 == fp32_values);
    }
}
