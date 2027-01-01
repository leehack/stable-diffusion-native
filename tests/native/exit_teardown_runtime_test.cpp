// Exit teardown against a built runtime and a real sd_ctx_t.
//
// Usage: exit_teardown_runtime_test make-model <model> [<hidden> [<caption>]]
//        exit_teardown_runtime_test <scenario> <model> <backend>|default [<size>]
//
// `make-model` writes a PixArt model with one small transformer block, a
// one-block T5 text encoder and a TAESD decoder: 12 MB that the runtime loads
// and samples like any other model, on Metal as well as on the CPU. Nothing
// is downloaded. A model that carries no TAESD decoder, as real ones do, is
// loaded as it is; give the image size it needs. <hidden> sets the transformer
// width (32 by default) for a model of the same version with other shapes.
//
// The other scenarios each run in their own process, as teardown runs once
// per process, and most of them leave by returning from main. On Apple
// platforms teardown then runs during exit(). On Linux exit() frees nothing:
// there the scenarios check that every tracked object is still tracked, and
// `generate-wait`, `load-wait` and `free-quit`, which are about an exit that
// waits and frees, do not apply. `exit-in-generation`, `exit-in-load` and
// `exit-status` exit with a call in flight, which ends the process on Linux
// before the host's own exit handlers. `generate-through-exit` and
// `join-idle` and `join-idle-late` are what a Linux exit goes on to with no call in flight.
//
// `generate` only loads, generates and frees, to tell whether the backend can
// compute on this machine at all. Where it cannot, SD_EXIT_TEARDOWN_LOAD_ONLY
// makes the scenarios that can do without a generation on that backend skip
// it: a loaded context already holds the backend's buffers.

#include "image_runtime_options.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <regex>
#include <string>
#include <thread>
#include <vector>

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define SD_TEST_ADDRESS_SANITIZER 1
#endif
#endif

#if defined(SD_TEST_ADDRESS_SANITIZER)
#include <sanitizer/asan_interface.h>
#elif defined(__APPLE__)
#include <malloc/malloc.h>
#endif

#define CHECK(condition)                                                                       \
    do {                                                                                       \
        if (!(condition)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #condition); \
            std::_Exit(1);                                                                     \
        }                                                                                      \
    } while (0)

namespace {

void sleep_ms(int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

int64_t elapsed_ms(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - since).count();
}

// Whether the heap block that began at `object` has been freed, for a build
// that can tell: AddressSanitizer poisons a freed block, and the macOS
// allocator reports no size for one until it hands the block out again.
#if defined(SD_TEST_ADDRESS_SANITIZER)
const bool kSeesFreedBlocks = true;
bool is_freed(const void* object) {
    return __asan_address_is_poisoned(object) != 0;
}
#elif defined(__APPLE__)
const bool kSeesFreedBlocks = true;
bool is_freed(const void* object) {
    return malloc_size(object) == 0;
}
#else
const bool kSeesFreedBlocks = false;
bool is_freed(const void*) {
    return false;
}
#endif

// Whether exit() frees the tracked objects. Where it does not, it blocks no
// thread, and ends the process when a call is in flight.
#if defined(__APPLE__)
const bool kExitFrees = true;
#else
const bool kExitFrees = false;
#endif

// The object that owns the weights, runners and backends of a context: the
// only member of upstream's sd_ctx_t. Unlike the 8-byte sd_ctx_t itself it is
// large enough for every allocator to tell whether it is freed.
const void* engine_of(const sd_ctx_t* context) {
    const void* engine = *reinterpret_cast<const void* const*>(context);
    CHECK(engine != nullptr && !is_freed(engine));
    return engine;
}

std::mutex log_mutex;
std::string log_text;
std::atomic<void (*)()> on_log{nullptr};

void collect_log(enum sd_log_level_t level, const char* text, void*) {
    if (void (*hook)() = on_log.load()) {
        if (std::strstr(text, "weights:") != nullptr) hook();
    }
    std::lock_guard<std::mutex> lock(log_mutex);
    if (level >= SD_LOG_WARN) {
        log_text += text;
    }
}

std::atomic<void (*)(int)> on_progress{nullptr};

void collect_progress(const sd_generation_progress_t* progress, void*) {
    if (std::strcmp(progress->stage, "sampling") == 0) {
        if (void (*hook)(int) = on_progress.load()) {
            hook(static_cast<int>(progress->completed));
        }
    }
}

int image_size = 64;
bool load_only = false;

// The model `make-model` writes holds its TAESD decoder itself.
bool holds_taesd(const char* model) {
    std::string header(1 << 16, '\0');
    FILE* file = std::fopen(model, "rb");
    if (file == nullptr) {
        return false;
    }
    header.resize(std::fread(&header[0], 1, header.size(), file));
    std::fclose(file);
    return header.find("\"tae.decoder.") != std::string::npos;
}

image_test::Options context_options(const char* model, const char* backend, bool taesd) {
    auto options = image_test::context_options(model, backend, taesd);
    image_test::require(sd_opt_set_bool(options.get(), "eager_load", true));
    return options;
}

sd_ctx_t* load(const char* model, const char* backend, bool tracked = true) {
    auto options = context_options(model, backend, holds_taesd(model));
    sd_ctx_t* context = nullptr;
    const auto create = tracked ? sd_dart_ctx_create_v2 : sd_ctx_create;
    if (create(options.get(), &context) != SD_STATUS_OK) {
        char error[4096];
        sd_dart_last_error(error, sizeof(error));
        std::fprintf(stderr, "%s\n%s\n", error, sd_get_last_error());
    }
    CHECK(context != nullptr);
    return context;
}

// Returns the number of images, or -1 when the generation failed.
int generate(sd_ctx_t* context, int steps, bool guarded = true) {
    auto options = image_test::image_options(image_size, steps);
    if (on_progress.load()) {
        const sd_progress_options_t progress{};
        image_test::require(sd_ctx_set_progress_callback(context, collect_progress, nullptr, &progress));
    }
    const auto generate_image = guarded ? sd_dart_generate_image_v2 : sd_generate_image;
    sd_result_t* result = nullptr;
    const auto status = generate_image(context, options.get(), &result);
    if (status != SD_STATUS_OK) {
        char error[4096];
        sd_dart_last_error(error, sizeof(error));
        std::fprintf(stderr, "generation failed %d: %s\n%s\n", status, error, sd_get_last_error());
    }
    const int count = status == SD_STATUS_OK ? static_cast<int>(sd_result_get_image_count(result)) : -1;
    sd_result_free(result);
    return count;
}

// As generate(), through the plain owner program.
void run_program(sd_ctx_t* context, int steps, int32_t program) {
    const sd_progress_options_t progress{};
    image_test::require(sd_ctx_set_progress_callback(context, collect_progress, nullptr, &progress));
    auto inputs = image_test::program_inputs(image_size, steps);
    std::unique_ptr<sd_tensor_t, decltype(&sd_tensor_free)> reference(nullptr, sd_tensor_free);
    const sd_tensor_t* image = nullptr;
    if (program == SD_DART_PROGRAM_IP_ADAPTER_SD1_PLUS_TXT2IMG) {
        const char* vision = std::getenv("SD_IP_ADAPTER_EXIT_VISION");
        const char* adapter = std::getenv("SD_IP_ADAPTER_EXIT_ADAPTER");
        CHECK(vision && adapter);
        const int64_t shape[]{3, 8, 8};
        const uint8_t pixels[3 * 8 * 8]{};
        reference.reset(sd_tensor_create(SD_TENSOR_U8, 3, shape, pixels, sizeof(pixels)));
        CHECK(reference);
        image = reference.get();
        inputs.push_back({"ip_vision_path", SD_DART_PROGRAM_INPUT_STRING, vision, 0, 0, nullptr, 0});
        inputs.push_back({"ip_adapter_path", SD_DART_PROGRAM_INPUT_STRING, adapter, 0, 0, nullptr, 0});
        inputs.push_back({"ip_reference", SD_DART_PROGRAM_INPUT_TENSOR, nullptr, 0, 0, &image, 1});
        inputs.push_back({"ip_strength", SD_DART_PROGRAM_INPUT_FLOAT, nullptr, 0, 0.8, nullptr, 0});
    }
    sd_result_t* result = nullptr;
    sd_dart_run_image_program_v1(context, program, inputs.data(), inputs.size(), &result);
    sd_result_free(result);
}

using Tensors = std::map<std::string, std::vector<int64_t>>;

bool write_model(const char* path, const Tensors& tensors) {
    std::string header = "{";
    uint64_t offset    = 0;
    for (const auto& [name, shape] : tensors) {
        uint64_t elements = 1;
        std::string dims;
        for (int64_t dim : shape) {
            elements *= static_cast<uint64_t>(dim);
            dims += (dims.empty() ? "" : ",") + std::to_string(dim);
        }
        header += (offset == 0 ? "\"" : ",\"") + name + "\":{\"dtype\":\"F32\",\"shape\":[" + dims +
                  "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + 4 * elements) + "]}";
        offset += 4 * elements;
    }
    header += "}";
    FILE* file = std::fopen(path, "wb");
    if (file == nullptr) {
        return false;
    }
    const uint64_t header_size = header.size();
    std::fwrite(&header_size, sizeof(header_size), 1, file);
    std::fwrite(header.data(), 1, header.size(), file);
    const std::vector<float> weights(16384, 0.02f);
    for (uint64_t written = 0; written < offset;) {
        const uint64_t bytes = std::min<uint64_t>(offset - written, weights.size() * sizeof(float));
        std::fwrite(weights.data(), 1, bytes, file);
        written += bytes;
    }
    return std::fclose(file) == 0;
}

// The tensors the runtime reads the model's dimensions from are given here.
// The rest are whatever its own validation asks for: a load that fails names
// each missing tensor and the shape it wants, so the model follows the
// pinned upstream revision without a tensor list to maintain.
int make_model(const char* path, int64_t hidden, int64_t caption) {
    const int64_t vocabulary = 32128;
    const std::string dit = "model.diffusion_model.";
    const std::string t5  = "text_encoders.t5xxl.transformer.";
    Tensors tensors       = {
        {dit + "t_block.1.weight", {6 * hidden, hidden}},
        {dit + "x_embedder.proj.weight", {hidden, 4, 2, 2}},
        {dit + "y_embedder.y_proj.fc1.weight", {hidden, caption}},
        {dit + "blocks.0.mlp.fc1.weight", {2 * hidden, hidden}},
        {dit + "blocks.0.cross_attn.kv_linear.weight", {2 * hidden, hidden}},
        {dit + "final_layer.linear.weight", {32, hidden}},
        {t5 + "shared.weight", {vocabulary, caption}},
        {t5 + "encoder.block.0.layer.0.SelfAttention.q.weight", {64, caption}},
        {t5 + "encoder.block.0.layer.1.DenseReluDense.wi_0.weight", {2 * caption, caption}},
    };
    const std::regex missing("tensor '([^']+)' not in model metadata");
    const std::regex wrong("tensor '([^']+)' has wrong shape in model metadata: got \\[[^\\]]*\\], "
                           "expected \\[(\\d+), (\\d+), (\\d+), (\\d+)\\]");
    for (int attempt = 0; attempt < 8; ++attempt) {
        CHECK(write_model(path, tensors));
        {
            std::lock_guard<std::mutex> lock(log_mutex);
            log_text.clear();
        }
        // With a TAESD decoder the model needs no VAE, which would be 320 MB.
        auto options = context_options(path, "cpu", true);
        sd_ctx_t* context = nullptr;
        if (sd_dart_ctx_create_v2(options.get(), &context) == SD_STATUS_OK) {
            sd_dart_exit_free(context);
            CHECK(holds_taesd(path));
            return 0;
        }
        std::lock_guard<std::mutex> lock(log_mutex);
        bool changed = false;
        for (std::sregex_iterator it(log_text.begin(), log_text.end(), missing), end; it != end; ++it) {
            changed |= tensors.insert({(*it)[1], {1}}).second;
        }
        for (std::sregex_iterator it(log_text.begin(), log_text.end(), wrong), end; it != end; ++it) {
            // ggml lists dimensions innermost first; safetensors outermost.
            std::vector<int64_t> shape;
            for (int dim = 5; dim >= 2; --dim) {
                const int64_t size = std::stoll((*it)[dim]);
                if (size != 1 || !shape.empty() || dim == 2) {
                    shape.push_back(size);
                }
            }
            changed |= tensors[(*it)[1]] != shape;
            tensors[(*it)[1]] = shape;
        }
        if (!changed) {
            std::fprintf(stderr, "the runtime rejected the model without naming a tensor:\n%s", log_text.c_str());
            return 1;
        }
    }
    std::fprintf(stderr, "the model did not settle\n");
    return 1;
}

// Teardown blocks a thread that reaches the registry outside a call in
// flight. This one keeps reaching it, so when its count stops after the
// scenario asked for teardown, teardown has begun.
std::atomic<int64_t> heartbeat{0};
std::atomic<bool> teardown_requested{false};

void start_heartbeat() {
    std::thread([] {
        for (;;) {
            sd_dart_exit_untrack(nullptr);
            heartbeat.fetch_add(1);
            sleep_ms(1);
        }
    }).detach();
    while (heartbeat.load() == 0) {
        sleep_ms(1);
    }
}

bool wait_for_teardown() {
    while (!teardown_requested.load()) {
        sleep_ms(1);
    }
    const auto started = std::chrono::steady_clock::now();
    int64_t seen       = heartbeat.load();
    auto changed       = std::chrono::steady_clock::now();
    while (elapsed_ms(started) < 60000) {
        sleep_ms(5);
        const int64_t now = heartbeat.load();
        if (now != seen) {
            seen    = now;
            changed = std::chrono::steady_clock::now();
        } else if (elapsed_ms(changed) > 400) {
            return true;
        }
    }
    return false;
}

// What a scenario returns when it leaves its verdict to a check that runs
// during exit(). Where exit() frees nothing it can end the process before the
// host's handlers, so there the check ends it with 0, and this status says
// that the exit never reached the check. Where exit() frees, the process has
// to go on from the check to the static destructors, ggml-metal's among them.
const int kNotChecked = kExitFrees ? 0 : 3;

void end_checked_exit() {
    if (kNotChecked != 0) {
        std::fflush(stdout);
        std::_Exit(0);
    }
}

// What the two objects tracked around the contexts saw during teardown.
struct Witness {
    std::atomic<const void*> engine{nullptr};
    std::atomic<int> expected_contexts{1};
    std::atomic<bool> before_ran{false};
    std::atomic<bool> after_ran{false};
    // What else the scenario expects once teardown is over; null if nothing.
    std::atomic<const char* (*)()> failure{nullptr};
    // Set by a scenario that returns from main with nothing in flight.
    std::atomic<bool> idle{false};
    std::chrono::steady_clock::time_point main_returned;
};
Witness witness;
char witness_before[] = "before";
char witness_after[]  = "after";

// Freed before any context: every context is still there.
void free_before_contexts(void*) {
    CHECK(sd_dart_exit_tracked_count() == witness.expected_contexts.load() + 1);
    const void* engine = witness.engine.load();
    CHECK(engine == nullptr || !is_freed(engine));
    witness.before_ran.store(true);
}

// Freed after every context, with nothing allocated in between.
void free_after_contexts(void*) {
    CHECK(sd_dart_exit_tracked_count() == 0);
    const void* engine = witness.engine.load();
    CHECK(engine == nullptr || is_freed(engine));
    witness.after_ran.store(true);
}

void expect_teardown_ran() {
    const char* (*failure)() = witness.failure.load();
    const char* message      = failure != nullptr ? failure() : nullptr;
    if (kExitFrees) {
        if (!witness.before_ran.load() || !witness.after_ran.load()) {
            message = "exit teardown did not free the tracked objects";
        }
    } else if (witness.before_ran.load() || witness.after_ran.load() ||
               sd_dart_exit_tracked_count() <= witness.expected_contexts.load()) {
        message = "exit freed tracked objects";
    } else if (!sd_dart_exit_untrack(witness_before)) {
        // Linux C exit must not put the wrapper into a refusal state.
        message = "Linux exit refused ordinary host cleanup";
    } else if (witness.idle.load() && elapsed_ms(witness.main_returned) >= 100) {
        message = "an exit with nothing in flight took time";
    }
    if (message != nullptr) {
        std::fprintf(stderr, "%s\n", message);
        std::_Exit(1);
    }
    end_checked_exit();
}

// Call before anything is tracked: the check then runs after the teardown
// that tracking registers.
void expect_teardown_at_exit(int contexts) {
    witness.expected_contexts.store(contexts);
    CHECK(atexit(expect_teardown_ran) == 0);
    CHECK(sd_dart_exit_track(witness_before, free_before_contexts, SD_DART_EXIT_STAGE_CONTEXT_USER));
}

// Call once the contexts exist, where the scenario can. Within a stage the
// latest tracked object goes first, so this witness would also be freed
// before a context that was tracked in its stage.
void expect_contexts_freed_first() {
    CHECK(sd_dart_exit_track(witness_after, free_after_contexts, SD_DART_EXIT_STAGE_RESOURCE));
}

// Exits with a loaded context that nothing frees.
int test_idle(const char* model, const char* backend, bool tracked) {
    if (tracked) {
        expect_teardown_at_exit(1);
    }
    sd_ctx_t* context = load(model, backend, tracked);
    CHECK(load_only || generate(context, 2, tracked) == 1);
    CHECK(sd_dart_exit_tracked_count() == (tracked ? 2 : 0));
    if (tracked) {
        witness.engine.store(engine_of(context));
        expect_contexts_freed_first();
    }
    // Tells the caller that whatever follows happened during exit().
    std::printf("%s on %s\n", load_only ? "loaded" : "generated", backend);
    std::fflush(stdout);
    // Right after a generation: where exit() frees nothing, it has nothing
    // to give the thread time for.
    witness.main_returned = std::chrono::steady_clock::now();
    witness.idle.store(true);
    return tracked ? kNotChecked : 0;
}

int test_generate(const char* model, const char* backend, bool guarded = false) {
    sd_ctx_t* context = load(model, backend, guarded);
    CHECK(generate(context, 1, guarded) == 1);
    if (guarded) sd_dart_exit_free(context);
    else sd_ctx_free(context);
    return 0;
}

int test_dispose(const char* model, const char* backend) {
    for (int i = 0; i < 3; ++i) {
        sd_ctx_t* context  = load(model, backend);
        const void* engine = engine_of(context);
        if (i != 1 && !load_only) {
            CHECK(generate(context, 1) == 1);
        }
        CHECK(sd_ctx_supports_image_generation(context));
        CHECK(sd_get_model_version_name(context) != nullptr);
        CHECK(sd_dart_exit_tracked_count() == 1);
        sd_dart_exit_free(context);
        CHECK(!kSeesFreedBlocks || is_freed(engine));
        CHECK(sd_dart_exit_tracked_count() == 0);
        sd_dart_exit_free(context);
        sd_dart_cancel_generation(context, SD_CANCEL_ALL);
    }
    return 0;
}

std::atomic<int> steps_seen{0};
std::atomic<bool> cancel_requested{false};

// Cancelling through the wrapper ends a generation on a tracked context.
int test_cancel(const char* model, const char* backend) {
    static sd_ctx_t* context = load(model, backend);
    on_progress.store([](int) {
        steps_seen.fetch_add(1);
        if (!cancel_requested.exchange(true)) {
            std::thread([] { sd_dart_cancel_generation(context, SD_CANCEL_ALL); }).join();
        }
    });
    generate(context, 40);
    CHECK(steps_seen.load() > 0 && steps_seen.load() < 10);
    sd_dart_exit_free(context);
    return 0;
}

std::atomic<bool> held{false};
std::atomic<bool> released{false};
std::atomic<int> steps_after_release{0};

// A generation in flight when the process exits: teardown cancels it, waits
// for it to end and then frees the context it ran on.
int test_generate_wait(const char* model, const char* backend, int32_t program = -1) {
    static int32_t program_id = program;
    witness.failure.store([]() -> const char* {
        if (!released.load()) {
            return "teardown did not wait for the generation";
        }
        return steps_after_release.load() > 3 ? "teardown did not cancel the generation" : nullptr;
    });
    expect_teardown_at_exit(1);
    start_heartbeat();
    static sd_ctx_t* context = load(model, backend);
    witness.engine.store(engine_of(context));
    expect_contexts_freed_first();
    on_progress.store([](int) {
        if (released.load()) {
            steps_after_release.fetch_add(1);
            return;
        }
        if (held.exchange(true)) {
            return;
        }
        CHECK(wait_for_teardown());
        const void* engine = witness.engine.load();
        CHECK(!is_freed(engine));
        sleep_ms(100);
        CHECK(!is_freed(engine));
        CHECK(!witness.before_ran.load());
        released.store(true);
    });
    std::thread([] {
        if (program_id >= 0) {
            run_program(context, 40, program_id);
        } else {
            generate(context, 40);
        }
        std::fprintf(stderr, "a call in flight returned after teardown: %s\n", sd_get_last_error());
        std::_Exit(1);
    }).detach();
    while (!held.load()) {
        sleep_ms(1);
    }
    teardown_requested.store(true);
    return kNotChecked;
}

int test_preview_exit(const char* model, const char* backend) {
    expect_teardown_at_exit(1);
    start_heartbeat();
    auto* context = load(model, backend);
    witness.engine.store(engine_of(context));
    expect_contexts_freed_first();
    const sd_dart_preview_opt_t preview{
        sd_dart_preview_next_id(), SD_DART_PREVIEW_MODE_PROJ, 1, 0};
    std::thread([context, preview] {
        auto options = image_test::image_options(image_size, 40);
        sd_result_t* result = nullptr;
        const auto status = sd_dart_generate_image_preview_v1(context, options.get(), &preview, &result);
        sd_result_free(result);
        char error[4096]{};
        sd_dart_last_error(error, sizeof(error));
        std::fprintf(stderr, "preview generation returned before exit (%s, status %d): %s\n",
                     sd_get_model_version_name(context), status, error);
        std::_Exit(1);
    }).detach();
    sd_dart_preview_t frame{};
    while (sd_dart_preview_read(preview.request_id, 0, &frame, nullptr, 0) !=
           SD_DART_PREVIEW_READ_TOO_SMALL) {
        sleep_ms(1);
    }
    CHECK(frame.step < frame.steps);
    std::printf("exiting during preview step %d/%d on %s\n", frame.step, frame.steps, backend);
    std::fflush(stdout);
    teardown_requested.store(true);
    std::exit(kNotChecked);
}

int test_preview_cancel(const char* model, const char* backend) {
    auto* context = load(model, backend);
    auto options = image_test::image_options(image_size, 4);
    int failures = 0;
    constexpr int attempts = 200;
    for (const auto mode : {SD_CANCEL_RESET, SD_CANCEL_ALL}) {
        int ready_frames = 0, cancelled = 0, finished = 0, busy = 0, other = 0;
        for (int i = 0; i < attempts; ++i) {
            const sd_dart_preview_opt_t preview{
                sd_dart_preview_next_id(), SD_DART_PREVIEW_MODE_PROJ, 1, 0};
            std::atomic<bool> done{false};
            bool sampled = false;
            std::thread canceller([&] {
                while (!done.load()) {
                    sd_dart_preview_t frame{};
                    if (sd_dart_preview_read(preview.request_id, 0, &frame, nullptr, 0) ==
                        SD_DART_PREVIEW_READ_TOO_SMALL) {
                        sampled = true;
                        break;
                    }
                    std::this_thread::yield();
                }
                while (!done.load()) sd_dart_cancel_generation(context, mode);
            });
            sd_result_t* image = nullptr;
            const auto status = sd_dart_generate_image_preview_v1(context, options.get(), &preview, &image);
            done = true;
            canceller.join();
            ready_frames += sampled;
            if (status == SD_STATUS_OK && image) ++finished;
            else if (status == SD_STATUS_CANCELLED && !image) ++cancelled;
            else if (status == SD_STATUS_BUSY && !image) ++busy;
            else ++other;
            sd_result_free(image);
        }
        std::printf("preview cancel %s: attempts=%d frames=%d ok=%d cancelled=%d busy=%d other=%d\n",
                    mode == SD_CANCEL_ALL ? "ALL" : "RESET", attempts,
                    ready_frames, finished, cancelled, busy, other);
        if (busy || other || !ready_frames ||
            (mode == SD_CANCEL_RESET ? finished != attempts : cancelled == 0)) ++failures;
    }
    sd_dart_exit_free(context);
    return failures;
}

// A load in flight when the process exits: teardown waits for it, and the
// context it creates is tracked and freed although teardown has begun.
int test_load_wait(const char* model, const char* backend) {
    witness.failure.store([]() -> const char* {
        return released.load() ? nullptr : "teardown did not wait for the load";
    });
    expect_teardown_at_exit(1);
    expect_contexts_freed_first();
    start_heartbeat();
    static const char* load_model   = model;
    static const char* load_backend = backend;
    sd_set_log_callback(collect_log, nullptr, false);
    on_log.store([] {
        if (held.exchange(true)) {
            return;
        }
        CHECK(wait_for_teardown());
        CHECK(sd_dart_exit_tracked_count() == 2);
        released.store(true);
    });
    std::thread([] {
        load(load_model, load_backend);
        std::fprintf(stderr, "a call in flight returned after teardown: %s\n", sd_get_last_error());
        std::_Exit(1);
    }).detach();
    while (!held.load()) {
        sleep_ms(1);
    }
    teardown_requested.store(true);
    return kNotChecked;
}

std::atomic<bool> freeing{false};

// The process exits while the only tracked context is being freed. Nothing is
// tracked then, and teardown still waits for the free: the free needs the
// statics that are destroyed once teardown is over.
int test_free_quit(const char* model, const char* backend) {
    CHECK(atexit([] {
        if (!is_freed(witness.engine.load())) {
            std::fprintf(stderr, "exit did not wait for the context that was being freed\n");
            std::_Exit(1);
        }
    }) == 0);
    static sd_ctx_t* context = load(model, backend);
    CHECK(load_only || generate(context, 1) == 1);
    witness.engine.store(engine_of(context));
    std::thread([] {
        freeing.store(true);
        sd_dart_exit_free(context);
        // Reached when the free was over before the exit began.
        for (;;) {
            sleep_ms(1000);
        }
    }).detach();
    // Without a sleep: the exit has to begin while the free is running.
    while (!freeing.load()) {
    }
    return 0;
}

// A context on another device, loaded after the first one was tracked, makes
// the runtime create statics that did not exist when teardown was registered.
// They are destroyed after teardown all the same.
int test_late_load(const char* model, const char* backend) {
    expect_teardown_at_exit(2);
    sd_ctx_t* first = load(model, "cpu");
    CHECK(generate(first, 1) == 1);
    sd_ctx_t* second = load(model, backend);
    CHECK(load_only || generate(second, 1) == 1);
    // The first context is freed last, so nothing reuses its block before the
    // witness looks at it.
    witness.engine.store(engine_of(first));
    expect_contexts_freed_first();
    return kNotChecked;
}

std::atomic<bool> call_began{false};

// A log callback that still works while exit() destroys this program's own
// statics, which collect_log() uses.
void note_log(enum sd_log_level_t, const char*, void*) {
    call_began.store(true);
}

// The host's own exit handler, registered before the first call into the
// library, so it would run after the library's. Where exit() frees nothing,
// it must not run at all once the process exits with a call in flight: the
// rest of exit() would run under that call.
void expect_exit_ends_process() {
    CHECK(atexit([] {
        std::fprintf(stderr, "exit went on to the host's handlers under a call in flight\n");
        std::_Exit(1);
    }) == 0);
}

void stay_in_call() {
    call_began.store(true);
    for (;;) {
        sleep_ms(1000);
    }
}

// Exits with `status` while another thread is inside a generation that does
// not end. The process ends with that status and what it wrote to stdout.
int test_exit_in_generation(const char* model, const char* backend, int status) {
    expect_exit_ends_process();
    static sd_ctx_t* context = load(model, backend);
    call_began.store(false);
    on_progress.store([](int) { stay_in_call(); });
    std::thread([] { generate(context, 40); }).detach();
    while (!call_began.load()) {
        sleep_ms(1);
    }
    std::printf("generating on %s\n", backend);
    std::exit(status);
}

// The same for a load, the first of the process, with nothing tracked yet.
int test_exit_in_load(const char* model, const char* backend) {
    expect_exit_ends_process();
    static const char* load_model   = model;
    static const char* load_backend = backend;
    call_began.store(false);
    sd_set_log_callback([](enum sd_log_level_t, const char* text, void*) {
        if (std::strstr(text, "weights:")) stay_in_call();
    }, nullptr, false);
    std::thread([] { load(load_model, load_backend); }).detach();
    while (!call_began.load()) {
        sleep_ms(1);
    }
    std::printf("loading on %s\n", backend);
    return 0;
}

#if defined(__linux__) && !defined(__ANDROID__)
std::atomic<bool> linux_exit_work_finished{false};
bool expect_linux_gpu_wait = false;
std::chrono::steady_clock::time_point linux_exit_started;

void check_linux_work_exit() {
    if (expect_linux_gpu_wait) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
        while (!linux_exit_work_finished.load() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        CHECK(linux_exit_work_finished.load());
    }
    const auto duration = std::chrono::steady_clock::now() - linux_exit_started;
    std::fprintf(stderr, "LINUX_HOST_HANDLER worker_finished=%d elapsed_ms=%lld\n",
                 linux_exit_work_finished.load(),
                 static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(duration).count()));
}

int test_linux_exit_in_work(const char* model, const char* backend, bool loading) {
    const bool gpu = std::strcmp(backend, "cpu") != 0;
    expect_linux_gpu_wait = gpu;
    CHECK(std::atexit(check_linux_work_exit) == 0);
    sd_dart_exit_set_wait_ms(2000, 15000);
    if (gpu) CHECK(sd_dart_gpu_device_count() > 0);

    if (loading) {
        sd_set_log_callback([](enum sd_log_level_t, const char* text, void*) {
            if (std::strstr(text, "weights:")) call_began.store(true);
        }, nullptr, false);
        std::thread([=] {
            load(model, backend);
            linux_exit_work_finished.store(true);
        }).detach();
    } else {
        sd_ctx_t* context = load(model, backend);
        on_progress.store([](int completed) {
            if (completed >= 1) call_began.store(true);
        });
        std::thread([=] {
            generate(context, 150);
            linux_exit_work_finished.store(true);
        }).detach();
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (!call_began.load()) {
        CHECK(!linux_exit_work_finished.load() && std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
    CHECK(!linux_exit_work_finished.load() || loading);
    std::puts("LINUX_WORK_EXIT_BUFFERED");
    linux_exit_started = std::chrono::steady_clock::now();
    std::exit(37);
}

int test_linux_exit_in_upscale(const char* model, const char* backend) {
    expect_linux_gpu_wait = std::strcmp(backend, "cpu") != 0;
    CHECK(std::atexit(check_linux_work_exit) == 0);
    sd_dart_exit_set_wait_ms(2000, 15000);
    const auto options = image_test::upscaler_options(model, backend, 32);
    sd_upscaler_t* upscaler = nullptr;
    CHECK(sd_dart_upscaler_create_v1(options.get(), &upscaler) == SD_STATUS_OK);

    std::thread([upscaler] {
        const auto request = image_test::upscale_options(256, 256);
        sd_result_t* out = nullptr;
        const auto status = sd_dart_upscale_v1(upscaler, request.get(), &out);
        CHECK(status == SD_STATUS_OK || status == SD_STATUS_CANCELLED);
        sd_result_free(out);
        linux_exit_work_finished.store(true);
    }).detach();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    for (;;) {
        sd_dart_upscaler_progress_t report{};
        if (sd_dart_upscaler_progress_read_v1(0, &report, 1, nullptr) != 0) {
            CHECK(report.completed == 0 && report.total > 1);
            break;
        }
        CHECK(!linux_exit_work_finished.load() && std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
    CHECK(!linux_exit_work_finished.load());
    std::puts("LINUX_WORK_EXIT_BUFFERED");
    linux_exit_started = std::chrono::steady_clock::now();
    std::exit(37);
}
#endif

// Returns from main while another thread generates through upstream's own
// functions, which the library does not see as a call in flight. exit() goes
// on, the generation runs on through the rest of it, and on Linux, where
// exit() destroys no static of the library, it finds everything it reads.
int test_generate_through_exit(const char* model, const char* backend) {
    CHECK(atexit([] {
        sleep_ms(300);
        end_checked_exit();
    }) == 0);
    static sd_ctx_t* context = load(model, backend, false);
    sd_set_log_callback(note_log, nullptr, false);
    call_began.store(false);
    on_progress.store([](int) { call_began.store(true); });
    std::thread([] {
        for (;;) {
            generate(context, 40, false);
        }
    }).detach();
    while (!call_began.load()) {
        sleep_ms(1);
    }
    CHECK(sd_dart_exit_tracked_count() == 0);
    std::printf("generating on %s\n", backend);
    std::fflush(stdout);
    return kNotChecked;
}

std::atomic<bool> host_exiting{false};
std::thread* host_worker = nullptr;

// What a host's own exit handler does when it stops and joins its worker.
// Call before anything else, so that it runs after the wait of exit().
void join_worker_at_exit() {
    CHECK(atexit([] {
        host_exiting.store(true);
        host_worker->join();
        end_checked_exit();
    }) == 0);
}

// A worker that the host joins at exit frees its context then. Where exit()
// frees nothing, the free returns at once and the worker is not blocked.
// `join-idle-late` registers the handler after the load and a generation, so it
// runs before the exit handlers a GPU driver registered while preparing them.
int test_join_idle(const char* model, const char* backend, bool register_after_load = false) {
    if (!register_after_load) join_worker_at_exit();
    static sd_ctx_t* context = load(model, backend);
    CHECK(load_only || generate(context, 1) == 1);
    if (register_after_load) join_worker_at_exit();
    host_worker = new std::thread([] {
        while (!host_exiting.load()) {
            sleep_ms(1);
        }
        sd_dart_exit_free(context);
    });
    return kNotChecked;
}

// Finish a dependency-using worker and free its context before C exit.
int test_host_shutdown(const char* model, const char* backend, bool generating) {
    CHECK(atexit([] {
        CHECK(sd_dart_exit_tracked_count() == 0);
        sleep_ms(300);
        std::fprintf(stderr, "HOST_HANDLER_COMPLETED\n");
    }) == 0);
    std::thread worker([=] {
        sd_ctx_t* context = load(model, backend);
        if (generating) CHECK(generate(context, 1) == 1);
        sd_dart_exit_free(context);
    });
    worker.join();
    CHECK(sd_dart_exit_tracked_count() == 0);
    std::printf("COOPERATIVE_BUFFERED_OUTPUT\n");
    return 0;
}

std::atomic<int> device_queries{0};

// Returns from main while threads query the device memory and nothing is
// tracked. Teardown still waits for the queries: they read ggml's device
// registry, which exit() destroys.
int test_query_quit() {
    for (int i = 0; i < 4; ++i) {
        std::thread([] {
            sd_dart_gpu_device_memory_t memory;
            for (;;) {
                sd_dart_gpu_device_memory(SD_DART_GPU_DEFAULT_DEVICE, &memory);
                device_queries.fetch_add(1);
            }
        }).detach();
    }
    while (device_queries.load() < 1000) {
        sleep_ms(1);
    }
    CHECK(sd_dart_exit_tracked_count() == 0);
    return 0;
}

std::string last_error() {
    char text[SD_DART_LOG_TEXT_SIZE];
    const size_t length = sd_dart_last_error(text, sizeof(text));
    CHECK(length < sizeof(text) && std::strlen(text) == length);
    return text;
}

// Reads on from `after` and returns the sequence of the newest message.
uint64_t read_log(uint64_t after) {
    char text[SD_DART_LOG_TEXT_SIZE];
    int32_t level = -1;
    size_t length = 0;
    for (uint64_t next = 0; (next = sd_dart_log_read(after, text, sizeof(text), &level, &length)) != 0;) {
        CHECK(next > after && level >= SD_LOG_DEBUG && level <= SD_LOG_ERROR);
        CHECK(length > 0 && std::strlen(text) == length && text[length - 1] != '\n');
        after = next;
    }
    return after;
}

std::atomic<uint64_t> logged_before_exit{0};

// A load that fails leaves upstream's reason with the recorder, and the
// recorder goes on working while exit teardown frees a context: a thread
// reads it for as long as the process lives, and the thread that ran
// teardown reads what the free logged.
int test_log(const char* model, const char* backend) {
    sd_dart_log_enable();
    sd_dart_log_set_level(SD_LOG_DEBUG);
    const bool taesd = holds_taesd(model);

    const std::string missing    = std::string(model) + ".missing";
    sd_ctx_t* failed = nullptr;
    auto absent = context_options(missing.c_str(), backend, false);
    CHECK(sd_dart_ctx_create_v2(absent.get(), &failed) != SD_STATUS_OK && failed == nullptr);
    const std::string no_file = last_error();
    CHECK(no_file.find(missing) != std::string::npos);

    // The first megabyte of the model: its header names tensors that the
    // file no longer holds.
    const std::string truncated = std::string(model) + ".truncated";
    {
        std::string start(1 << 20, '\0');
        FILE* source = std::fopen(model, "rb");
        CHECK(source != nullptr);
        start.resize(std::fread(&start[0], 1, start.size(), source));
        std::fclose(source);
        FILE* copy = std::fopen(truncated.c_str(), "wb");
        CHECK(copy != nullptr && std::fwrite(start.data(), 1, start.size(), copy) == start.size());
        CHECK(std::fclose(copy) == 0);
    }
    auto cut = context_options(truncated.c_str(), backend, taesd);
    CHECK(sd_dart_ctx_create_v2(cut.get(), &failed) != SD_STATUS_OK && failed == nullptr);
    const std::string cut_file = last_error();
    std::remove(truncated.c_str());
    CHECK(!cut_file.empty() && cut_file != no_file && cut_file.find(missing) == std::string::npos);

    // The model in the place of a VAE, with nothing to denoise.
    auto wrong_role = context_options(model, backend, false);
    image_test::require(sd_opt_unset(wrong_role.get(), "model_path"));
    image_test::require(sd_opt_set_string(wrong_role.get(), "vae_path", model));
    CHECK(sd_dart_ctx_create_v2(wrong_role.get(), &failed) != SD_STATUS_OK && failed == nullptr);
    const std::string wrong_file = last_error();
    CHECK(!wrong_file.empty() && wrong_file != cut_file);
    CHECK(sd_dart_exit_tracked_count() == 0);
    std::printf("missing file: %s\ntruncated file: %s\nwrong role: %s\n", no_file.c_str(), cut_file.c_str(),
                wrong_file.c_str());

    witness.failure.store([]() -> const char* {
        const uint64_t before = logged_before_exit.load();
        const uint64_t after  = read_log(before);
        std::printf("%llu messages during exit teardown\n", static_cast<unsigned long long>(after - before));
        std::fflush(stdout);
        last_error();
        return before == 0 ? "no message was recorded before the exit" : nullptr;
    });
    expect_teardown_at_exit(1);
    std::thread([] {
        for (uint64_t after = 0;;) {
            after = read_log(after);
            sleep_ms(1);
        }
    }).detach();
    sd_ctx_t* context = load(model, backend);
    CHECK(load_only || generate(context, 2) == 1);
    witness.engine.store(engine_of(context));
    expect_contexts_freed_first();
    logged_before_exit.store(read_log(0));
    CHECK(sd_dart_log_dropped() == 0);
    return kNotChecked;
}

sd_upscaler_t* exit_upscaler = nullptr;
bool upscaler_was_active = false;

void check_upscaler_exit() {
    CHECK(sd_dart_exit_tracked_count() == 0);
    sd_dart_upscaler_info_t info{};
    CHECK(!sd_dart_upscaler_info_v1(exit_upscaler, &info));
    if (kSeesFreedBlocks)
        CHECK(is_freed(exit_upscaler));
    if (upscaler_was_active) {
        uint64_t latest = 0;
        sd_dart_upscaler_progress_read_v1(0, nullptr, 0, &latest);
        sd_dart_upscaler_progress_t report{};
        CHECK(latest > 0 && sd_dart_upscaler_progress_read_v1(latest - 1, &report, 1, nullptr) == 1);
        CHECK(report.completed < report.total);
    }
    std::puts("UPSCALE_EXIT_CLEAN");
}

int test_upscaler_exit(const char* model, const char* backend, bool active) {
    upscaler_was_active = active;
    CHECK(std::atexit(check_upscaler_exit) == 0);
    const auto options = image_test::upscaler_options(model, backend, 32);
    CHECK(sd_dart_upscaler_create_v1(options.get(), &exit_upscaler) == SD_STATUS_OK);
    CHECK(sd_dart_exit_tracked_count() == 1);
    if (!load_only) {
        const auto warmup = image_test::upscale_options(16, 16);
        sd_result_t* result = nullptr;
        CHECK(sd_dart_upscale_v1(exit_upscaler, warmup.get(), &result) == SD_STATUS_OK);
        sd_result_free(result);
    }
    if (!active) {
        if (!kExitFrees) sd_dart_exit_free(exit_upscaler);
        return 0;
    }

    const auto request = image_test::upscale_options(256, 256);
    std::atomic<bool> finished{false};
    sd_status_t status = SD_STATUS_OK;
    std::thread worker([&] {
        sd_result_t* out = nullptr;
        status = sd_dart_upscale_v1(exit_upscaler, request.get(), &out);
        finished = true;
        sd_result_free(out);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;;) {
        sd_dart_upscaler_progress_t report{};
        if (sd_dart_upscaler_progress_read_v1(0, &report, 1, nullptr) != 0) {
            CHECK(report.completed == 0 && report.total > 1);
            break;
        }
        CHECK(!finished && std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
    }
    CHECK(!finished);
    if (kExitFrees) std::exit(0);

    // Linux requires the host to join its worker before C exit.
    sd_dart_upscaler_cancel_v1(exit_upscaler);
    worker.join();
    CHECK(status == SD_STATUS_CANCELLED);
    sd_dart_exit_free(exit_upscaler);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string scenario = argc > 1 ? argv[1] : "";
    sd_dart_log_enable();
    // The scenarios are about what teardown does once the calls in flight
    // have ended. A busy machine must not turn that into the timeout.
    sd_dart_exit_set_wait_ms(120000, 120000);
    if (argc >= 3 && argc <= 5 && scenario == "make-model") {
        sd_set_log_callback(collect_log, nullptr, false);
        return make_model(argv[2], argc >= 4 ? std::atoll(argv[3]) : 32,
                          argc == 5 ? std::atoll(argv[4]) : 16);
    }
    if (argc == 4 || argc == 5) {
        const char* model   = argv[2];
        const char* backend = argv[3];
        image_size          = argc == 5 ? std::atoi(argv[4]) : image_size;
        load_only           = std::getenv("SD_EXIT_TEARDOWN_LOAD_ONLY") != nullptr;
        if (scenario == "upscaler-idle" || scenario == "upscaler-active") {
            return test_upscaler_exit(model, backend, scenario == "upscaler-active");
        }
        if (scenario == "generate") {
            return test_generate(model, backend);
        }
        if (scenario == "generate-guarded") {
            return test_generate(model, backend, true);
        }
        if (scenario == "idle") {
            return test_idle(model, backend, true);
        }
        if (scenario == "idle-untracked") {
            return test_idle(model, backend, false);
        }
        if (scenario == "dispose") {
            return test_dispose(model, backend);
        }
        if (scenario == "cancel") {
            return test_cancel(model, backend);
        }
        if (scenario == "preview-cancel") {
            return test_preview_cancel(model, backend);
        }
        if (scenario == "preview-exit") {
            return test_preview_exit(model, backend);
        }
        if (scenario == "generate-wait") {
            return test_generate_wait(model, backend);
        }
        if (scenario == "program-wait") {
            return test_generate_wait(model, backend, SD_DART_PROGRAM_PLAIN_TXT2IMG);
        }
        if (scenario == "ip-plus-wait") {
            return test_generate_wait(model, backend, SD_DART_PROGRAM_IP_ADAPTER_SD1_PLUS_TXT2IMG);
        }
        if (scenario == "free-quit") {
            return test_free_quit(model, backend);
        }
        if (scenario == "load-wait") {
            return test_load_wait(model, backend);
        }
        if (scenario == "late-load") {
            return test_late_load(model, backend);
        }
        if (scenario == "log") {
            return test_log(model, backend);
        }
        if (scenario == "query-quit") {
            return test_query_quit();
        }
        if (scenario == "exit-in-generation") {
            return test_exit_in_generation(model, backend, 0);
        }
        if (scenario == "exit-status") {
            return test_exit_in_generation(model, backend, 37);
        }
        if (scenario == "exit-in-load") {
            return test_exit_in_load(model, backend);
        }
#if defined(__linux__) && !defined(__ANDROID__)
        if (scenario == "exit-in-gpu-generation" || scenario == "exit-in-gpu-load") {
            return test_linux_exit_in_work(model, backend, scenario == "exit-in-gpu-load");
        }
        if (scenario == "exit-in-gpu-upscale") {
            return test_linux_exit_in_upscale(model, backend);
        }
#endif
        if (scenario == "generate-through-exit") {
            return test_generate_through_exit(model, backend);
        }
        if (scenario == "host-shutdown-generation" || scenario == "host-shutdown-load") {
            return test_host_shutdown(model, backend, scenario == "host-shutdown-generation");
        }
        if (scenario == "join-idle" || scenario == "join-idle-late") {
            return test_join_idle(model, backend, scenario == "join-idle-late");
        }
    }
    std::fprintf(stderr, "usage: %s make-model <model> [<hidden> [<caption>]] | <scenario> <model> <backend>|default [<size>]\n", argv[0]);
    return 2;
}
