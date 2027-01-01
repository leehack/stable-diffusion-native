#include "sd_dart_wrapper.h"
#include "sd_dart_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>

namespace {

// The latent loop of upstream's image templates for a plain request.
#define SD_DART_SAMPLE_AND_DECODE                                                                        \
    "    pos = predictor(base_model, positive, prediction = prediction)\n"                               \
    "    neg = predictor(base_model, negative, prediction = prediction)\n"                               \
    "    guided = cfg(pos, neg, scale = cfg_scale)\n"                                                    \
    "    base = tensor::zeros(latent_shape(vae, width = width, height = height))\n"                      \
    "    sigmas = make_sigmas(guided, latent = base, steps = steps, scheduler = scheduler)\n"            \
    "    rng = make_rng(rng_type, seed = seed)\n"                                                        \
    "    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])\n"      \
    "    latent = sample(start, sigmas, predict = guided, method = method, rng = rng, eta = eta, "       \
    "observer = preview(decoder = vae))\n"                                                               \
    "    image = vae_decode(vae, to_vae_latents(vae, latent))\n"                                         \
    "    return {image = image, latent = latent}\n"

#define SD_DART_ENCODE(prompt) \
    "encode_prompt(base_text, " prompt ", width = width, height = height, clip_skip = -1)"

constexpr char kPlainBody[] =
    "    positive = " SD_DART_ENCODE("prompt") "\n"
    "    negative = " SD_DART_ENCODE("negative_prompt") "\n"
    SD_DART_SAMPLE_AND_DECODE;

#define SD_DART_IP_ADAPTER_SAMPLE \
    "    positive = ip_adapter::apply(" SD_DART_ENCODE("prompt") ", ip_model, ip_positive, strength = ip_strength)\n" \
    "    negative = ip_adapter::apply(" SD_DART_ENCODE("negative_prompt") ", ip_model, ip_negative, strength = ip_strength)\n" \
    SD_DART_SAMPLE_AND_DECODE

constexpr char kIpAdapterBody[] =
    "    ip_embedding = encode_vision(ip_vision, ip_reference, pooled = true)\n"
    "    ip_positive = ip_adapter::project(ip_model, ip_embedding)\n"
    "    ip_negative = ip_adapter::project(ip_model, tensor::zeros_like(ip_embedding))\n"
    SD_DART_IP_ADAPTER_SAMPLE;

constexpr char kIpAdapterPlusBody[] =
    "    ip_embedding = encode_vision(ip_vision, ip_reference, pooled = false, clip_skip = 2)\n"
    "    ip_empty = encode_vision(ip_vision, ip_reference, pooled = false, clip_skip = 2, zero_input = true)\n"
    "    ip_positive = ip_adapter::project(ip_model, ip_embedding)\n"
    "    ip_negative = ip_adapter::project(ip_model, ip_empty)\n"
    SD_DART_IP_ADAPTER_SAMPLE;

struct Input {
    const char* name;
    int32_t kind;
    bool required;
    double minimum;
    double maximum;
};

constexpr double kAnySeed = 9223372036854775807.0;

constexpr Input kCommon[] = {
    {"prompt", SD_DART_PROGRAM_INPUT_STRING, true, 0, 0},
    {"negative_prompt", SD_DART_PROGRAM_INPUT_STRING, false, 0, 0},
    {"width", SD_DART_PROGRAM_INPUT_INT, true, 64, 4096},
    {"height", SD_DART_PROGRAM_INPUT_INT, true, 64, 4096},
    {"steps", SD_DART_PROGRAM_INPUT_INT, true, 1, 200},
    {"seed", SD_DART_PROGRAM_INPUT_INT, true, 0, kAnySeed},
    {"cfg_scale", SD_DART_PROGRAM_INPUT_FLOAT, true, 0, 100},
    {"method", SD_DART_PROGRAM_INPUT_STRING, true, 0, 0},
    {"scheduler", SD_DART_PROGRAM_INPUT_STRING, true, 0, 0},
    {"eta", SD_DART_PROGRAM_INPUT_FLOAT, true, 0, 100},
};

constexpr Input kIpAdapter[] = {
    {"ip_vision_path", SD_DART_PROGRAM_INPUT_STRING, true, 0, 0},
    {"ip_adapter_path", SD_DART_PROGRAM_INPUT_STRING, true, 0, 0},
    {"ip_reference", SD_DART_PROGRAM_INPUT_TENSOR, true, 0, 0},
    {"ip_strength", SD_DART_PROGRAM_INPUT_FLOAT, true, 0, 2},
};

bool describe(int32_t id, SdDartProgram& program, std::vector<Input>& schema) {
    schema.assign(std::begin(kCommon), std::end(kCommon));
    switch (id) {
        case SD_DART_PROGRAM_PLAIN_TXT2IMG:
            program.families = {"sd1", "pixart"};
            program.body     = kPlainBody;
            return true;
        case SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG:
        case SD_DART_PROGRAM_IP_ADAPTER_SD1_PLUS_TXT2IMG:
            program.families   = {"sd1"};
            program.ip_adapter_plus = id == SD_DART_PROGRAM_IP_ADAPTER_SD1_PLUS_TXT2IMG;
            program.body        = program.ip_adapter_plus ? kIpAdapterPlusBody : kIpAdapterBody;
            program.check_files = sd_dart_check_ip_adapter_files;
            program.resources = {{"ip_vision", "load_vision_encoder", "ip_vision_path", true},
                                 {"ip_model", "ip_adapter::load", "ip_adapter_path", false}};
            schema.insert(schema.end(), std::begin(kIpAdapter), std::end(kIpAdapter));
            return true;
        default:
            return false;
    }
}

bool is_rgb_image(const sd_tensor_t* tensor) {
    if (!tensor || sd_tensor_type(tensor) != SD_TENSOR_U8 || sd_tensor_rank(tensor) != 3 ||
        sd_tensor_dim(tensor, 0) != 3)
        return false;
    for (size_t axis = 1; axis < 3; ++axis) {
        if (sd_tensor_dim(tensor, axis) < 1 || sd_tensor_dim(tensor, axis) > 4096)
            return false;
    }
    return true;
}

// The vision preprocessing scales the short side to its input size and then
// crops the middle square, so a longer side only costs memory and time. Sides
// within this ratio are passed on unchanged.
constexpr int64_t kMaxAspect = 4;

const sd_tensor_t* crop_reference(const sd_tensor_t* image, SdDartProgram& program) {
    const int64_t width  = sd_tensor_dim(image, 1);
    const int64_t height = sd_tensor_dim(image, 2);
    const int64_t shape[]{3, std::min(width, height * kMaxAspect), std::min(height, width * kMaxAspect)};
    if (shape[1] == width && shape[2] == height) return image;
    const int64_t left = (width - shape[1]) / 2;
    const int64_t top  = (height - shape[2]) / 2;
    const auto* source = static_cast<const uint8_t*>(sd_tensor_data(image));
    std::vector<uint8_t> pixels;
    pixels.reserve(static_cast<size_t>(3 * shape[1] * shape[2]));
    for (int64_t y = top; y < top + shape[2]; ++y) {
        const uint8_t* row = source + 3 * (y * width + left);
        pixels.insert(pixels.end(), row, row + 3 * shape[1]);
    }
    std::shared_ptr<sd_tensor_t> cropped(
        sd_tensor_create(SD_TENSOR_U8, 3, shape, pixels.data(), pixels.size()), sd_tensor_free);
    if (!cropped) throw std::bad_alloc();
    program.owned.push_back(cropped);
    return cropped.get();
}

// Returns why the inputs are refused, or an empty string.
std::string bind_inputs(const std::vector<Input>& schema, const sd_dart_program_input_t* inputs, size_t count,
                        SdDartProgram& program) {
    if (!inputs && count != 0) return "inputs are required";
    std::set<std::string> bound;
    for (size_t i = 0; i < count; ++i) {
        const auto& input = inputs[i];
        if (!input.name) return "an input has no name";
        const std::string name = input.name;
        const Input* expected  = nullptr;
        for (const auto& candidate : schema) {
            if (name == candidate.name) expected = &candidate;
        }
        if (!expected) return "unknown program input '" + name + "'";
        if (!bound.insert(name).second) return "program input '" + name + "' is given twice";
        if (input.kind != expected->kind) return "program input '" + name + "' has the wrong kind";
        const auto in_range = [&](double value) {
            return value >= expected->minimum && value <= expected->maximum;
        };
        switch (input.kind) {
            case SD_DART_PROGRAM_INPUT_STRING:
                if (!input.string) return "program input '" + name + "' has no string";
                program.values.emplace_back(name, std::string(input.string));
                break;
            case SD_DART_PROGRAM_INPUT_INT:
                if (!in_range(static_cast<double>(input.integer))) return "program input '" + name + "' is out of range";
                program.values.emplace_back(name, input.integer);
                break;
            case SD_DART_PROGRAM_INPUT_FLOAT:
                if (!std::isfinite(input.number) || !in_range(input.number))
                    return "program input '" + name + "' is out of range";
                program.values.emplace_back(name, input.number);
                break;
            default:
                if (input.tensor_count != 1 || !input.tensors || !is_rgb_image(input.tensors[0]))
                    return "program input '" + name + "' must be one U8 RGB image of at most 4096 pixels a side";
                program.tensors.emplace_back(name, crop_reference(input.tensors[0], program));
        }
    }
    for (const auto& input : schema) {
        if (bound.count(input.name)) continue;
        if (input.required) return std::string("program input '") + input.name + "' is missing";
        program.values.emplace_back(input.name, std::string());
    }
    return "";
}

}  // namespace

sd_status_t sd_dart_program_status_v1(int32_t id) {
    // Compiling reads the library's operation registry.
    SdDartStaticsCall statics;
    try {
        SdDartProgram program;
        std::vector<Input> schema;
        if (!describe(id, program, schema)) return SD_STATUS_INVALID_ARGUMENT;
        for (const auto& input : schema) {
            // Compilation checks choices, so those need real names.
            const std::string name = input.name;
            if (input.kind == SD_DART_PROGRAM_INPUT_STRING)
                program.values.emplace_back(name, std::string(name == "method" ? "euler" : name == "scheduler" ? "discrete" : "x"));
            if (input.kind == SD_DART_PROGRAM_INPUT_INT) program.values.emplace_back(input.name, int64_t{64});
            if (input.kind == SD_DART_PROGRAM_INPUT_FLOAT) program.values.emplace_back(input.name, 1.0);
            if (input.kind == SD_DART_PROGRAM_INPUT_TENSOR) program.tensors.emplace_back(input.name, nullptr);
        }
        return sd_dart_program_compile_impl(program);
    } catch (...) {
        return SD_STATUS_OUT_OF_MEMORY;
    }
}

sd_status_t sd_dart_run_image_program_v1(sd_ctx_t* context, int32_t id, const sd_dart_program_input_t* inputs,
                                         size_t count, sd_result_t** out) {
    if (out) *out = nullptr;
    try {
        SdDartProgram program;
        std::vector<Input> schema;
        program.invalid = describe(id, program, schema) ? bind_inputs(schema, inputs, count, program)
                                                        : std::string("unknown program");
        return sd_dart_exit_run_program(context, program, out);
    } catch (...) {
        return SD_STATUS_OUT_OF_MEMORY;
    }
}
