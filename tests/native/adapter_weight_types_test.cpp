// Checks which weight types a graph may read, per model component. Each graph
// only copies or converts the weight, so it also runs without the check.
//
// Usage: adapter_weight_types_test <directory for the weight files>

#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_runner.h"
#include "model_manager.h"
#include "stable-diffusion.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>

namespace {

constexpr int64_t kSize = 32;
std::string errors;

void require(bool condition, const std::string& what) {
    if (!condition) {
        std::fprintf(stderr, "failed: %s\n", what.c_str());
        std::exit(1);
    }
}

void write_file(const std::string& path, const std::string& dtype, size_t bytes) {
    std::string header = "{\"weight\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + std::to_string(kSize) +
                         "],\"data_offsets\":[0," + std::to_string(bytes) + "]}}";
    header.resize((header.size() + 7) / 8 * 8, ' ');
    const uint64_t length = header.size();
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file << header << std::string(bytes, '\1');
    require(file.good(), "write " + path);
}

struct Runner : GGMLRunner {
    std::shared_ptr<ModelManager> manager;
    ggml_tensor* weight;

    Runner(ggml_backend_t backend, std::shared_ptr<ModelManager> owner, ggml_type type)
        : GGMLRunner(backend, owner), manager(std::move(owner)), weight(ggml_new_tensor_1d(params_ctx, type, kSize)) {}
    ~Runner() override {
        runner_end();
        manager->unregister_param_tensors(std::vector<ggml_tensor*>{weight});
    }

    std::string get_desc() override { return "adapter_weight_types_test"; }

    bool run(ggml_type target) {
        compute(
            [&] {
                ggml_cgraph* graph = new_graph_custom(16);
                // The weight is read through a view, as adapters read theirs.
                auto view = ggml_reshape_2d(compute_ctx, weight, kSize / 2, 2);
                ggml_build_forward_expand(graph, target == weight->type ? ggml_dup(compute_ctx, view)
                                                                        : ggml_cast(compute_ctx, view, target));
                return graph;
            },
            2, false, true);
        return last_compute_status() == GGML_STATUS_SUCCESS;
    }
};

struct Case {
    ModelComponent component;
    const char* dtype;
    ggml_type type, target;
    bool runs;
};

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <directory>\n", argv[0]);
        return 2;
    }
    sd_set_log_callback(
        [](sd_log_level_t level, const char* text, void*) {
            if (level == SD_LOG_ERROR)
                errors += text;
        },
        nullptr, false);
    ggml_backend_t backend = sd_backend_cpu_init();
    require(backend != nullptr, "backend");
    sd_ggml_register_extensions(backend);
    const Case cases[] = {
        {ModelComponent::ControlNet, "I32", GGML_TYPE_I32, GGML_TYPE_F32, false},
        {ModelComponent::ControlNet, "I8", GGML_TYPE_I8, GGML_TYPE_I8, true},
        {ModelComponent::ControlNet, "F16", GGML_TYPE_F16, GGML_TYPE_F32, true},
        {ModelComponent::LoRA, "I32", GGML_TYPE_I32, GGML_TYPE_F32, false},
        {ModelComponent::LoRA, "I8", GGML_TYPE_I8, GGML_TYPE_I8, false},
        {ModelComponent::LoRA, "F32", GGML_TYPE_F32, GGML_TYPE_F16, true},
        {ModelComponent::Diffusion, "I32", GGML_TYPE_I32, GGML_TYPE_F32, true},
        {ModelComponent::Diffusion, "I8", GGML_TYPE_I8, GGML_TYPE_I8, true},
    };
    for (const auto& entry : cases) {
        const std::string name = std::string(model_component_name(entry.component)) + " " + entry.dtype;
        const std::string path = std::string(argv[1]) + "/" + entry.dtype + ".safetensors";
        write_file(path, entry.dtype, ggml_row_size(entry.type, kSize));
        auto manager = std::make_shared<ModelManager>();
        require(manager->add_file(path), name + ": add file");
        errors.clear();
        {
            Runner runner(backend, manager, entry.type);
            require(manager->register_param_tensors(entry.component, {{"weight", runner.weight}},
                                                    ModelManager::ResidencyMode::ParamBackend, backend, backend),
                    name + ": register");
            require(runner.run(entry.target) == entry.runs, name + (entry.runs ? ": refused" : ": not refused"));
        }
        if (!entry.runs) {
            const std::string type = ggml_type_name(entry.type);
            require(errors.find(std::string(entry.dtype) + ".safetensors' has unsupported tensor type '" + type + "' (weight)") !=
                        std::string::npos,
                    name + ": error: " + errors);
        }
    }
    ggml_backend_free(backend);
    std::puts("OK");
    return 0;
}
