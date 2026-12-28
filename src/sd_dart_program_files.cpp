#include "sd_dart_internal.h"

#include <cstring>

#include "core/util.h"
#include "dgl/models/component_sources.h"
#include "model_loader.h"

// Header checks of the model files a program loads. ggml aborts the process on
// integer weights and on an IP-Adapter projection without a token, so those are
// refused here; upstream's loader checks the remaining shapes against its graph.
namespace {

using ::ModelComponent;

constexpr int64_t kClipVisionWidth = 1024;

bool read_header(const std::string& path, ModelComponent component, SDVersion family, ModelLoader& loader) {
    sd::dgl::models::ModelLoadParams params;
    params.path   = path;
    params.family = family;
    return sd::dgl::models::init_component_loader(loader, params, component, family);
}

bool is_float(const TensorStorage& tensor) {
    if (tensor.is_i64) return false;
    return tensor.type == GGML_TYPE_F32 || tensor.type == GGML_TYPE_F16 || tensor.type == GGML_TYPE_BF16 ||
           tensor.is_f8_e4m3 || tensor.is_f8_e5m2;
}

thread_local bool checking_loads = false;
thread_local std::string load_refusal;

std::string check_adapter(ModelLoader& loader) {
    const auto& tensors = loader.get_tensor_storage_map();
    const std::string projection = "ip_adapter.image_proj.";
    const auto find = [&](const std::string& name, int rank) -> const TensorStorage* {
        const auto found = tensors.find(name);
        return found == tensors.end() || found->second.n_dims != rank ? nullptr : &found->second;
    };
    const auto* weight = find(projection + "proj.weight", 2);
    const auto* bias   = find(projection + "proj.bias", 1);
    const auto* norm   = find(projection + "norm.weight", 1);
    const auto* shift  = find(projection + "norm.bias", 1);
    if (!weight || !bias || !norm || !shift)
        return "the IP-Adapter file has no classic image projection";
    const int64_t width = norm->ne[0];
    if (width < 1 || shift->ne[0] != width || weight->ne[0] != kClipVisionWidth || weight->ne[1] < width ||
        weight->ne[1] % width != 0 || bias->ne[0] != weight->ne[1])
        return "the IP-Adapter image projection has inconsistent shapes";

    int layers = 0;
    const std::string key_suffix = ".attn2.to_k_ip.weight";
    for (const auto& [name, tensor] : tensors) {
        const bool attention = name.find(".to_k_ip.") != std::string::npos || name.find(".to_v_ip.") != std::string::npos;
        if (!attention && !starts_with(name, projection)) continue;
        if (!is_float(tensor)) return "IP-Adapter tensor '" + name + "' is not a floating-point tensor";
        if (!ends_with(name, key_suffix)) continue;
        const auto layer  = name.substr(0, name.size() - std::strlen(".to_k_ip.weight"));
        const auto* value = find(layer + ".to_v_ip.weight", 2);
        if (tensor.n_dims != 2 || !value || tensor.ne[0] != width || value->ne[0] != width || tensor.ne[1] < 1 ||
            value->ne[1] != tensor.ne[1])
            return "IP-Adapter attention weights of '" + layer + "' have inconsistent shapes";
        ++layers;
    }
    return layers ? "" : "the IP-Adapter file has no attention weights for this model family";
}

std::string check_vision_encoder(ModelLoader& loader) {
    for (const auto& [name, tensor] : loader.get_tensor_storage_map()) {
        // Other tensors, such as a text tower, are never loaded.
        if (!starts_with(name, "cond_stage_model.transformer.") || ends_with(name, "position_ids")) continue;
        const bool quantized = tensor.n_dims >= 2 && !tensor.is_i64 && ggml_is_quantized(tensor.type);
        if (!is_float(tensor) && !quantized)
            return "vision encoder tensor '" + name + "' is not a floating-point or quantized tensor";
    }
    return "";
}

}  // namespace

std::string sd_dart_check_ip_adapter_files(const SdDartProgram& program, int version) {
    std::string adapter_path, vision_path;
    for (const auto& [name, value] : program.values) {
        if (name == "ip_adapter_path") adapter_path = std::get<std::string>(value);
        if (name == "ip_vision_path") vision_path = std::get<std::string>(value);
    }
    // A pixart context gets the checks too, against an SD 1.x adapter.
    const auto family = static_cast<SDVersion>(version);
    ModelLoader adapter, vision;
    if (!read_header(adapter_path, ModelComponent::IPAdapter, sd_version_is_sd1(family) ? family : VERSION_SD1, adapter))
        return "cannot read the IP-Adapter file";
    if (auto refusal = check_adapter(adapter); !refusal.empty()) return refusal;
    if (!read_header(vision_path, ModelComponent::CLIPVision, VERSION_COUNT, vision))
        return "cannot read the vision encoder file";
    return check_vision_encoder(vision);
}

SdDartCheckedLoads::SdDartCheckedLoads() {
    checking_loads = true;
    load_refusal.clear();
}
SdDartCheckedLoads::~SdDartCheckedLoads() { checking_loads = false; }
std::string SdDartCheckedLoads::refusal() const { return load_refusal; }

std::string sd_dart_check_loaded_weights(const ModelLoader& loader, bool vision) {
    if (!checking_loads) return "";
    auto& read = const_cast<ModelLoader&>(loader);  // The map getter is not const.
    return load_refusal = vision ? check_vision_encoder(read) : check_adapter(read);
}
