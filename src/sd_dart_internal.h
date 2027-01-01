#ifndef SD_DART_INTERNAL_H
#define SD_DART_INTERNAL_H

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <variant>
#include <vector>
#include "stable-diffusion.h"

struct ggml_cgraph;
struct ggml_tensor;


bool sd_dart_intrinsic_tiny_required(const void* engine);
void sd_dart_set_intrinsic_tiny_required(const void* engine, bool required);
void sd_dart_ctx_settings_impl(const sd_ctx_t* ctx, bool* max_vram, bool* auto_fit,
                               bool* params_backend, bool* backend);
void sd_dart_ctx_require_intrinsic_tiny_impl(sd_ctx_t* ctx);
sd_status_t sd_dart_ctx_prepare_components_impl(sd_ctx_t* ctx, bool* control_net_out);
// An owner program and its validated inputs, rendered and run by
// patches/ctx_run_program_v1.patch.
struct SdDartProgramResource {
    const char* variable;
    const char* loader;
    const char* path_variable;
    bool vision;  // loads on the CLIP vision backend, without a model family
};
struct SdDartProgram {
    std::vector<std::string> families;
    std::vector<SdDartProgramResource> resources;
    std::vector<std::pair<std::string, std::variant<std::string, int64_t, double>>> values;
    std::vector<std::pair<std::string, const sd_tensor_t*>> tensors;
    const char* body = nullptr;
    bool ip_adapter_plus = false;
    std::string invalid;  // why the inputs were refused
    // Why the model files are refused for this upstream SDVersion, or empty.
    // Runs before anything is loaded and before the family check.
    std::string (*check_files)(const SdDartProgram& program, int version) = nullptr;
    // Tensors the runner created for `tensors`, such as a cropped reference.
    std::vector<std::shared_ptr<sd_tensor_t>> owned;
};
std::string sd_dart_check_ip_adapter_files(const SdDartProgram& program, int version);

class ModelLoader;

// While one lives, the loaders of this thread check the header they are about
// to read weights by, as a file can change after the check above.
struct SdDartCheckedLoads {
    explicit SdDartCheckedLoads(bool plus = false);
    ~SdDartCheckedLoads();
    SdDartCheckedLoads(const SdDartCheckedLoads&) = delete;
    // Why a load was refused, or empty.
    std::string refusal() const;
    const bool plus;
    mutable std::string load_refusal;
    mutable std::vector<std::function<std::string()>> recheck_files;

private:
    const SdDartCheckedLoads* previous_;
};
// Empty when accepted, or when no program is running.
std::string sd_dart_check_loaded_weights(const ModelLoader& loader, bool vision);
sd_status_t sd_dart_ctx_run_program_impl(sd_ctx_t* ctx, const SdDartProgram& program, sd_result_t** out);
sd_status_t sd_dart_program_compile_impl(const SdDartProgram& program);
sd_status_t sd_dart_exit_run_program(sd_ctx_t* ctx, const SdDartProgram& program, sd_result_t** out);
void sd_dart_upscaler_cancel_impl(sd_upscaler_t* upscaler);
bool sd_dart_upscaler_architecture_impl(const sd_upscaler_t* upscaler, char* out, size_t capacity);
sd_status_t sd_dart_upscale_impl(sd_upscaler_t* upscaler, const sd_upscale_opt_t* options,
                                sd_result_t** out, int32_t* scale, char* architecture, size_t capacity);
void sd_dart_upscaler_progress_record(const sd_generation_progress_t* progress, void* data);
bool sd_dart_progress_enabled();
void sd_dart_progress_record_sampling(const sd_generation_progress_t* progress, void*);
sd_status_t sd_dart_progress_restore(sd_ctx_t* ctx, bool record);

struct sd_dart_preview_opt_t;
sd_status_t sd_dart_preview_run(sd_ctx_t* ctx, const sd_img_gen_opt_t* options,
                                const sd_dart_preview_opt_t* preview, sd_result_t** out,
                                bool progress_enabled);
sd_status_t sd_dart_preview_register(sd_ctx_t* ctx, sd_generation_progress_cb_t callback,
                                     void* data, const sd_progress_options_t* options);

// True on the thread of a sd_dart_generate_image_required_loras_v2() call
// while upstream's sd_generate_image() runs. The carried
// patches/lora_required_v2.patch reads it.
bool sd_dart_required_loras_active();

// Registers the graph splitter with upstream when its threshold is nonzero.
void sd_dart_graph_split_install();

// Whether `backend` and `params_backend` keep a context or upscaler on the CPU.
bool sd_dart_backend_is_explicit_cpu(const char* backend, const char* params_backend);
// The same for options not yet loaded from. False when they do not resolve.
bool sd_dart_options_are_cpu_only(const sd_opt_t* options, bool upscaler);

// The Vulkan flash attention work one query piece may hold, or 0 to leave it whole.
uint64_t sd_dart_attention_piece_flops(bool vulkan);
void sd_dart_mark_regular_attention(ggml_tensor* scores, ggml_tensor* probabilities,
                                    ggml_tensor* values, bool vulkan);
// Chooses the evaluation callback for one graph. `callback` and `data` hold
// the registered one on entry; `pending` must outlive the graph's compute.
void sd_dart_graph_eval_select(const ggml_cgraph* graph, bool vulkan, uint64_t* pending,
                               sd_graph_eval_callback_t* callback, void** data);
// For tests: the bounds in flops, and whether they apply to any backend.
void sd_dart_flash_attention_set_bounds(uint64_t piece_flops, uint64_t cut_flops, bool any_backend);
void sd_dart_attention_test_use_defaults(bool any_backend);

// What the wrapper's sources share with each other. Not shipped and not
// exported.

// Where C exit() keeps the statics of the library alive and frees nothing.
// Android is left out: an exit during a call in flight has not been examined
// there.
#if defined(__linux__) && !defined(__ANDROID__)
#define SD_DART_EXIT_ON_LINUX 1
#else
#define SD_DART_EXIT_ON_LINUX 0
#endif

#if SD_DART_EXIT_ON_LINUX
bool sd_dart_exit_driver_is_armed();
void sd_dart_exit_arm_discovered_driver();
void sd_dart_discover_driver_for_exit() noexcept;
void sd_dart_exit_classify_generation(const sd_dgl_ctx_t* execution,
                                     const char* backend, const char* params_backend);
bool sd_dart_upscaler_is_cpu_only(const sd_upscaler_t* upscaler);
void sd_dart_try_cancel_context(sd_ctx_t* context);
void sd_dart_try_cancel_upscaler(sd_upscaler_t* upscaler);
#endif

// A call that uses the statics of the library without a tracked object, as a
// query of ggml's device registry does. Exit teardown waits for it whatever
// is tracked, with the bound of a load, and it blocks once teardown has
// begun.
class SdDartStaticsCall {
public:
    SdDartStaticsCall();
    ~SdDartStaticsCall();
    SdDartStaticsCall(const SdDartStaticsCall&)            = delete;
    SdDartStaticsCall& operator=(const SdDartStaticsCall&) = delete;


private:
    // False on the teardown thread once teardown has begun.
    bool counted_;
};

// Mark the start and end of a call whose error messages
// sd_dart_last_error() reports to the calling thread.
void sd_dart_log_call_begin();
void sd_dart_log_call_end();

// Monotonic backend-failure count, independent of log level, ring eviction,
// and dropped messages. Upstream callbacks have no context identity, so a
// failure conservatively invalidates every generation overlapping it.
uint64_t sd_dart_log_backend_failures();
void sd_dart_log_generation_failed();
void sd_dart_log_load_rejected(const char* reason);

// Called only inside the tracked context-creation call. May throw on a
// backend registry failure, which the caller must convert to a load error.
bool sd_dart_default_gpu_is_integrated();

#endif  // SD_DART_INTERNAL_H
