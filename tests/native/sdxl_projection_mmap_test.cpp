#include <array>
#include <cstdio>
#include <memory>

#include "model_loader.h"

int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }

    ModelLoader loader;
    if (!loader.init_from_file_and_convert_name(argv[1])) {
        std::fputs("Could not load synthetic SDXL tensor catalog\n", stderr);
        return 1;
    }

    auto context = std::unique_ptr<ggml_context, decltype(&ggml_free)>(
        ggml_init({2 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    auto* projection = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, 4, 4);
    auto* control = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, 4, 4);
    std::map<std::string, ggml_tensor*> tensors{
        {"cond_stage_model.1.transformer.text_model.text_projection", projection},
        {"model.diffusion_model.label_emb.0.0.weight", control},
    };

    const auto mappings = loader.mmap_tensors(tensors, {}, false);
    if (mappings.empty() || control->data == nullptr || control->buffer == nullptr) {
        std::fputs("Same-type F32 control tensor did not reach zero-copy mmap\n", stderr);
        return 1;
    }
    if (projection->data != nullptr || projection->buffer != nullptr) {
        std::fputs("OpenCLIP projection was bound to untransposed mmap bytes\n", stderr);
        return 1;
    }

    std::array<float, 16> values{};
    projection->data = values.data();
    if (!loader.load_tensors(tensors, {}, true)) {
        std::fputs("Could not load the projection with mmap I/O\n", stderr);
        return 1;
    }
    const std::array<float, 16> expected{
        1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 4, 8, 12, 16,
    };
    if (values != expected) {
        std::fputs("The projection did not transpose during the copying load\n", stderr);
        return 1;
    }
    return 0;
}
