#include "sd_dart_internal.h"

#include <algorithm>
#include <filesystem>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/stat.h>
#endif

#include "core/util.h"
#include "dgl/models/component_sources.h"
#include "model_io/gguf_io.h"
#include "model_io/gguf_reader_ext.h"
#include "model_loader.h"

namespace {

constexpr int64_t kClipProjectionWidth = 1024;
constexpr int64_t kClipHiddenWidth = 1280;
constexpr int64_t kSd1ContextWidth = 768;
constexpr char kImageProjection[] = "ip_adapter.image_proj.";
constexpr char kVisionEncoder[] = "cond_stage_model.transformer.";

thread_local const SdDartCheckedLoads* checked_loads = nullptr;

struct FileIdentity {
    ModelLoader::FileStamp stamp;
    // Unset where the file system has no file IDs, as on some Windows network drives.
    bool has_id = false;
    uint64_t device = 0;
    uint64_t inode = 0;
};

bool file_identity(const std::string& path, FileIdentity& identity, bool allow_missing = false) {
    if (!ModelLoader::read_file_stamp(path, identity.stamp, allow_missing)) return false;
    if (!identity.stamp.exists) return allow_missing;
#ifdef _WIN32
    const auto file = std::filesystem::u8path(path);
    const HANDLE handle = CreateFileW(file.c_str(), FILE_READ_ATTRIBUTES,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                      nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (handle == INVALID_HANDLE_VALUE) return true;
    BY_HANDLE_FILE_INFORMATION info{};
    identity.has_id = GetFileInformationByHandle(handle, &info) != 0;
    CloseHandle(handle);
    if (!identity.has_id) return true;
    identity.device = info.dwVolumeSerialNumber;
    identity.inode = (uint64_t{info.nFileIndexHigh} << 32) | info.nFileIndexLow;
#else
    struct stat info {};
    if (stat(path.c_str(), &info) != 0) return false;
    identity.has_id = true;
    identity.device = info.st_dev;
    identity.inode = info.st_ino;
#endif
    return true;
}

bool unchanged(const FileIdentity& before, const FileIdentity& after) {
    return before.stamp.exists == after.stamp.exists && before.stamp.size == after.stamp.size &&
           before.stamp.modified == after.stamp.modified &&
           (!before.has_id || !after.has_id || (before.device == after.device && before.inode == after.inode));
}

bool read_header(const std::string& path, ModelComponent component, SDVersion family, ModelLoader& loader) {
    sd::dgl::models::ModelLoadParams params;
    params.path = path;
    params.family = family;
    try {
        return sd::dgl::models::init_component_loader(loader, params, component, family);
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception&) {
        return false;
    }
}

bool is_float(const TensorStorage& tensor) {
    if (tensor.is_i64) return false;
    return tensor.type == GGML_TYPE_F32 || tensor.type == GGML_TYPE_F16 || tensor.type == GGML_TYPE_BF16 ||
           tensor.is_f8_e4m3 || tensor.is_f8_e5m2;
}

bool has_shape(const String2TensorStorage& tensors, const std::string& name, std::initializer_list<int64_t> shape) {
    const auto found = tensors.find(name);
    return found != tensors.end() && static_cast<size_t>(found->second.n_dims) == shape.size() &&
           *shape.begin() == found->second.logical_ne0() &&
           std::equal(shape.begin() + 1, shape.end(), found->second.ne + 1);
}

std::string check_classic_projection(const String2TensorStorage& tensors, const std::string& prefix) {
    const auto weight = tensors.find(prefix + "proj.weight");
    if (tensors.count(prefix + "latents") || weight == tensors.end() || weight->second.n_dims != 2 ||
        !tensors.count(prefix + "proj.bias") || !tensors.count(prefix + "norm.weight") ||
        !tensors.count(prefix + "norm.bias"))
        return "the IP-Adapter file has no classic image projection";

    const auto output = weight->second.ne[1];
    if (weight->second.ne[0] != kClipProjectionWidth || output < kSd1ContextWidth ||
        output % kSd1ContextWidth != 0 || !has_shape(tensors, prefix + "proj.bias", {output}) ||
        !has_shape(tensors, prefix + "norm.weight", {kSd1ContextWidth}) ||
        !has_shape(tensors, prefix + "norm.bias", {kSd1ContextWidth}))
        return "the IP-Adapter image projection has inconsistent shapes for SD 1.x";
    return "";
}

bool has_plus_latent_shape(const ModelLoader& loader, const TensorStorage& latents) {
    if ((latents.n_dims != 2 && latents.n_dims != 3) || latents.ne[2] != 1) return false;
    const auto dim = latents.ne[0];
    const auto queries = latents.ne[1];
    const auto path = loader.file_path(latents.file_id);
    if (!is_gguf_file(path))
        return latents.n_dims == 3 && dim > 0 && dim % 64 == 0 && dim <= INT64_MAX / 2 && queries > 0;

    if (dim != 768 || queries != 16) return false;
    // ggml strips all trailing singleton axes. Read the declared rank so a
    // rank-four GGUF tensor cannot pass as a rank-two one.
    GGUFReader header;
    if (!header.load(path) || latents.offset < header.data_offset()) return false;
    const auto offset = latents.offset - header.data_offset();
    const auto& tensors = header.tensors();
    const auto entry = std::find_if(tensors.begin(), tensors.end(), [&](const auto& tensor) {
        return tensor.offset == offset && (tensor.name == "image_proj.latents" || tensor.name == latents.name);
    });
    if (entry == tensors.end()) return false;
    const auto& shape = entry->shape;
    return (shape.size() == 2 || (shape.size() == 3 && shape[2] == 1)) && shape[0] == dim && shape[1] == queries;
}

std::string check_plus_projection(const ModelLoader& loader, const std::string& prefix) {
    const auto& tensors = loader.get_tensor_storage_map();
    const auto latents = tensors.find(prefix + "latents");
    if (latents == tensors.end() || tensors.count(prefix + "proj.weight"))
        return "the IP-Adapter file has no Plus image projection";
    if (!has_plus_latent_shape(loader, latents->second))
        return "the IP-Adapter Plus image projection has invalid latent dimensions";
    const auto dim = latents->second.ne[0];
    if (!has_shape(tensors, prefix + "proj_in.weight", {kClipHiddenWidth, dim}) ||
        !has_shape(tensors, prefix + "proj_in.bias", {dim}) ||
        !has_shape(tensors, prefix + "proj_out.weight", {dim, kSd1ContextWidth}) ||
        !has_shape(tensors, prefix + "proj_out.bias", {kSd1ContextWidth}) ||
        !has_shape(tensors, prefix + "norm_out.weight", {kSd1ContextWidth}) ||
        !has_shape(tensors, prefix + "norm_out.bias", {kSd1ContextWidth}))
        return "the IP-Adapter Plus image projection has inconsistent shapes for SD 1.x";

    const auto layers = prefix + "layers.";
    const auto first_ff = tensors.find(layers + "0.1.1.weight");
    const auto ff = first_ff == tensors.end() ? 0 : first_ff->second.ne[1];
    size_t depth = 0;
    while (tensors.count(layers + std::to_string(depth) + ".0.to_q.weight")) {
        // Upstream's projection uses a fixed 1024-node ggml graph.
        if (depth == 8) return "the IP-Adapter Plus resampler exceeds the supported layer count";
        const auto layer = layers + std::to_string(depth++) + ".";
        for (const auto* norm : {"0.norm1.", "0.norm2.", "1.0."}) {
            if (!has_shape(tensors, layer + norm + "weight", {dim}) ||
                !has_shape(tensors, layer + norm + "bias", {dim}))
                return "the IP-Adapter Plus resampler has inconsistent shapes";
        }
        if (ff <= 0 || !has_shape(tensors, layer + "0.to_q.weight", {dim, dim}) ||
            !has_shape(tensors, layer + "0.to_kv.weight", {dim, 2 * dim}) ||
            !has_shape(tensors, layer + "0.to_out.weight", {dim, dim}) ||
            !has_shape(tensors, layer + "1.1.weight", {dim, ff}) ||
            !has_shape(tensors, layer + "1.3.weight", {ff, dim}))
            return "the IP-Adapter Plus resampler has inconsistent shapes";
    }
    if (depth == 0) return "the IP-Adapter Plus file has no resampler layers";
    for (const auto& [name, tensor] : tensors) {
        if (starts_with(name, layers) &&
            (name.size() <= layers.size() + 1 || name[layers.size() + 1] != '.' ||
             name[layers.size()] < '0' || name[layers.size()] >= '0' + static_cast<int>(depth)))
            return "the IP-Adapter Plus file has noncontiguous resampler layers";
    }
    return "";
}

int64_t sd1_attention_width(const std::string& layer) {
    constexpr char prefix[] = "model.diffusion_model.";
    constexpr char suffix[] = ".1.transformer_blocks.0.attn2";
    if (!starts_with(layer, prefix) || !ends_with(layer, suffix)) return 0;
    const auto block = layer.substr(sizeof(prefix) - 1, layer.size() - (sizeof(prefix) + sizeof(suffix) - 2));
    if (block == "input_blocks.1" || block == "input_blocks.2" || block == "output_blocks.9" ||
        block == "output_blocks.10" || block == "output_blocks.11")
        return 320;
    if (block == "input_blocks.4" || block == "input_blocks.5" || block == "output_blocks.6" ||
        block == "output_blocks.7" || block == "output_blocks.8")
        return 640;
    if (block == "input_blocks.7" || block == "input_blocks.8" || block == "middle_block" ||
        block == "output_blocks.3" || block == "output_blocks.4" || block == "output_blocks.5")
        return 1280;
    return 0;
}

std::string check_adapter(const ModelLoader& loader, bool plus) {
    const auto& tensors = loader.get_tensor_storage_map();
    const std::string projection = kImageProjection;
    const auto reason = plus ? check_plus_projection(loader, projection) : check_classic_projection(tensors, projection);
    if (!reason.empty()) return reason;

    int layers = 0;
    constexpr char key[] = ".to_k_ip.weight";
    constexpr char value[] = ".to_v_ip.weight";
    for (const auto& [name, tensor] : tensors) {
        const bool attention = name.find(".to_k_ip.") != std::string::npos || name.find(".to_v_ip.") != std::string::npos;
        if (!attention && !starts_with(name, projection)) continue;
        if (!is_float(tensor)) return "IP-Adapter tensor '" + name + "' is not a floating-point tensor";
        const bool is_key = ends_with(name, key);
        if (!ends_with(name, std::string(".attn2") + (is_key ? key : value))) continue;
        const auto layer = name.substr(0, name.size() - (sizeof(key) - 1));
        const auto width = sd1_attention_width(layer);
        if (width <= 0 || !has_shape(tensors, layer + key, {kSd1ContextWidth, width}) ||
            !has_shape(tensors, layer + value, {kSd1ContextWidth, width}))
            return "IP-Adapter attention weights of '" + layer + "' have inconsistent shapes for SD 1.x";
        layers += is_key;
    }
    return layers ? "" : "the IP-Adapter file has no attention weights for this model family";
}

std::string check_plus_vision_shapes(const String2TensorStorage& tensors, bool merged_qkv) {
    const std::string vision = std::string(kVisionEncoder) + "vision_model.";
    const auto check = [&](const std::string& name, std::initializer_list<int64_t> shape) {
        return has_shape(tensors, vision + name, shape) ? "" :
               "vision encoder tensor '" + vision + name + "' is missing or has the wrong shape for ViT-H/14";
    };
    constexpr auto width = kClipHiddenWidth;
    constexpr int64_t intermediate = 5120;

    const std::string projection = std::string(kVisionEncoder) + "visual_projection.weight";
    if (!has_shape(tensors, projection, {width, kClipProjectionWidth}))
        return "vision encoder tensor '" + projection + "' is missing or has the wrong shape for ViT-H/14";
    if (auto reason = check("embeddings.patch_embedding.weight", {14, 14, 3, width}); !reason.empty()) return reason;
    if (auto reason = check("embeddings.class_embedding", {width}); !reason.empty()) return reason;
    if (auto reason = check("embeddings.position_embedding.weight", {width, 257}); !reason.empty()) return reason;
    for (const auto* norm : {"pre_layernorm.", "post_layernorm."}) {
        for (const auto* param : {"weight", "bias"}) {
            if (auto reason = check(std::string(norm) + param, {width}); !reason.empty()) return reason;
        }
    }
    // The pinned vision runner constructs 32 layers and encodes through layer 31.
    for (int i = 0; i < 32; ++i) {
        const auto layer = "encoder.layers." + std::to_string(i) + ".";
        for (const auto* norm : {"layer_norm1.", "layer_norm2."}) {
            for (const auto* param : {"weight", "bias"}) {
                if (auto reason = check(layer + norm + param, {width}); !reason.empty()) return reason;
            }
        }
        const auto attention = layer + "self_attn.";
        if (merged_qkv) {
            if (auto reason = check(attention + "in_proj.weight", {width, 3 * width}); !reason.empty()) return reason;
            if (auto reason = check(attention + "in_proj.bias", {3 * width}); !reason.empty()) return reason;
        } else {
            for (const auto* projection : {"q_proj.", "k_proj.", "v_proj."}) {
                if (auto reason = check(attention + projection + "weight", {width, width}); !reason.empty()) return reason;
                if (auto reason = check(attention + projection + "bias", {width}); !reason.empty()) return reason;
            }
        }
        if (auto reason = check(attention + "out_proj.weight", {width, width}); !reason.empty()) return reason;
        if (auto reason = check(attention + "out_proj.bias", {width}); !reason.empty()) return reason;
        if (auto reason = check(layer + "mlp.fc1.weight", {width, intermediate}); !reason.empty()) return reason;
        if (auto reason = check(layer + "mlp.fc1.bias", {intermediate}); !reason.empty()) return reason;
        if (auto reason = check(layer + "mlp.fc2.weight", {intermediate, width}); !reason.empty()) return reason;
        if (auto reason = check(layer + "mlp.fc2.bias", {width}); !reason.empty()) return reason;
    }
    return "";
}

std::string check_vision_encoder(const ModelLoader& loader, bool plus) {
    const auto& tensors = loader.get_tensor_storage_map();
    bool merged_qkv = false;
    for (const auto& [name, tensor] : tensors) {
        // Other tensors, such as a text tower, are never loaded.
        if (!starts_with(name, kVisionEncoder) || ends_with(name, "position_ids")) continue;
        const bool quantized = tensor.n_dims >= 2 && !tensor.is_i64 && ggml_is_quantized(tensor.type);
        if (!is_float(tensor) && !quantized)
            return "vision encoder tensor '" + name + "' is not a floating-point or quantized tensor";
        merged_qkv |= name.find("self_attn.in_proj") != std::string::npos;
    }
    return plus ? check_plus_vision_shapes(tensors, merged_qkv) : "";
}

std::string check_file(const std::string& path, ModelComponent component, SDVersion family, bool plus) {
    const bool vision = component == ModelComponent::CLIPVision;
    const std::string label = vision ? "vision encoder" : "IP-Adapter";
    const auto unreadable = "cannot read the " + label + " file";
    FileIdentity root;
    if (!file_identity(path, root)) return unreadable;
    ModelLoader loader;
    if (!read_header(path, component, family, loader)) return unreadable;
    const auto reason = vision ? check_vision_encoder(loader, plus) : check_adapter(loader, plus);
    if (!reason.empty() || !checked_loads) return reason;

    // Rechecking the parsed shapes keeps a replaced file away from ggml. The
    // identities also catch valid replacements, even when a runner is cached.
    const auto replaced = "the " + label + " file changed during the program run";
    std::vector<FileIdentity> sources;
    sources.push_back(std::move(root));
    for (const auto& dependency : loader.dependencies()) {
        FileIdentity identity;
        if (!file_identity(dependency.path, identity, true) ||
            identity.stamp.exists != dependency.exists || identity.stamp.modified != dependency.modified ||
            identity.stamp.size != dependency.size)
            return checked_loads->load_refusal = replaced;
        sources.push_back(std::move(identity));
    }
    auto recheck = [sources = std::move(sources), replaced]() -> std::string {
        for (const auto& source : sources) {
            FileIdentity current;
            if (!file_identity(source.stamp.path, current, true) || !unchanged(source, current)) return replaced;
        }
        return "";
    };
    const auto changed = recheck();
    if (changed.empty()) checked_loads->recheck_files.push_back(std::move(recheck));
    return checked_loads->load_refusal = changed;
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
    if (auto reason = check_file(adapter_path, ModelComponent::IPAdapter, sd_version_is_sd1(family) ? family : VERSION_SD1,
                                 program.ip_adapter_plus); !reason.empty())
        return reason;
    return check_file(vision_path, ModelComponent::CLIPVision, VERSION_COUNT, program.ip_adapter_plus);
}

SdDartCheckedLoads::SdDartCheckedLoads(bool plus) : plus(plus), previous_(checked_loads) {
    checked_loads = this;
}

SdDartCheckedLoads::~SdDartCheckedLoads() { checked_loads = previous_; }

std::string SdDartCheckedLoads::refusal() const {
    if (!load_refusal.empty()) return load_refusal;
    for (const auto& recheck : recheck_files) {
        if (auto reason = recheck(); !reason.empty()) return reason;
    }
    return "";
}

std::string sd_dart_check_loaded_weights(const ModelLoader& loader, bool vision) {
    if (!checked_loads) return "";
    if (const auto reason = checked_loads->refusal(); !reason.empty())
        return checked_loads->load_refusal = reason;
    const bool plus = checked_loads->plus;
    return checked_loads->load_refusal = vision ? check_vision_encoder(loader, plus) : check_adapter(loader, plus);
}
