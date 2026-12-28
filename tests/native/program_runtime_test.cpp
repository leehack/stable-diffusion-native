// Usage: program_runtime_test status
//        program_runtime_test run <model> <backend> <adapter> <vision>
//        program_runtime_test files <model> <backend> (<adapter> <vision> <reason>|-)...
//
// `run` needs the PixArt model of `exit_teardown_runtime_test make-model`.
//        program_runtime_test ip-adapter <sd15> <vision> <adapter> <backend> <size> <steps> <out-dir> [<bad>...]
#include "image_runtime_options.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <string>
#include <thread>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

#define CHECK(condition)                                                                        \
    do {                                                                                        \
        if (!(condition)) {                                                                     \
            char error[4096]{};                                                                 \
            sd_dart_last_error(error, sizeof(error));                                           \
            std::fprintf(stderr, "line %d: %s\n%s\n%s\n", __LINE__, #condition, error,          \
                         sd_get_last_error());                                                  \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

constexpr int kSize = 64;
using Inputs = std::vector<sd_dart_program_input_t>;

sd_dart_program_input_t& find(Inputs& inputs, const char* name) {
    for (auto& input : inputs)
        if (std::strcmp(input.name, name) == 0) return input;
    std::exit(2);
}

std::vector<uint8_t> pixels_of(const sd_result_t* result) {
    CHECK(result && sd_result_get_image_count(result) == 1);
    const auto* image = sd_result_get_image(result, 0);
    const auto* data  = static_cast<const uint8_t*>(sd_tensor_data(image));
    return {data, data + sd_tensor_byte_size(image)};
}

sd_status_t run(sd_ctx_t* context, int32_t program, const Inputs& inputs, std::vector<uint8_t>* pixels = nullptr) {
    sd_result_t* out = reinterpret_cast<sd_result_t*>(1);
    const auto status = sd_dart_run_image_program_v1(context, program, inputs.data(), inputs.size(), &out);
    const image_test::Result result(out, sd_result_free);
    CHECK((status == SD_STATUS_OK) == (out != nullptr));
    if (pixels && out) *pixels = pixels_of(out);
    return status;
}

std::vector<uint8_t> generate(sd_ctx_t* context, const sd_opt_t* options) {
    sd_result_t* out = nullptr;
    CHECK(sd_dart_generate_image_v2(context, options, &out) == SD_STATUS_OK);
    const image_test::Result result(out, sd_result_free);
    return pixels_of(out);
}

// Process memory, including Metal buffers. 0 where it is not measured.
double footprint_gib() {
#ifdef __APPLE__
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    CHECK(task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS);
    return static_cast<double>(info.phys_footprint) / (1 << 30);
#else
    return 0;
#endif
}

// Upstream reads a model file's header each time it loads a component from it.
int model_reads(const char* model, uint64_t after) {
    char text[SD_DART_LOG_TEXT_SIZE];
    int reads = 0;
    while (const uint64_t next = sd_dart_log_read(after, text, sizeof(text), nullptr, nullptr)) {
        CHECK(next == after + 1);
        if (std::strstr(text, "parse '") && std::strstr(text, model)) ++reads;
        after = next;
    }
    return reads;
}

uint64_t latest_log() {
    char text[SD_DART_LOG_TEXT_SIZE];
    uint64_t latest = 0;
    while (const uint64_t next = sd_dart_log_read(latest, text, sizeof(text), nullptr, nullptr)) latest = next;
    return latest;
}

void expect_refused(sd_ctx_t* context, const Inputs& inputs, sd_status_t status, const char* message,
                    int32_t program = SD_DART_PROGRAM_PLAIN_TXT2IMG) {
    CHECK(run(context, program, inputs) == status);
    char error[4096]{};
    CHECK(sd_dart_last_error(error, sizeof(error)) > 0);
    if (!std::strstr(error, message)) {
        std::fprintf(stderr, "expected '%s' in: %s\n", message, error);
        std::exit(1);
    }
}

Inputs adapter_inputs(const char* adapter, const char* vision, const sd_tensor_t* const* reference) {
    auto inputs = image_test::program_inputs(kSize, 2);
    inputs.push_back({"ip_vision_path", SD_DART_PROGRAM_INPUT_STRING, vision, 0, 0, nullptr, 0});
    inputs.push_back({"ip_adapter_path", SD_DART_PROGRAM_INPUT_STRING, adapter, 0, 0, nullptr, 0});
    inputs.push_back({"ip_reference", SD_DART_PROGRAM_INPUT_TENSOR, nullptr, 0, 0, reference, 1});
    inputs.push_back({"ip_strength", SD_DART_PROGRAM_INPUT_FLOAT, nullptr, 0, 1, nullptr, 0});
    return inputs;
}

void check_inputs(sd_ctx_t* context, const char* adapter, const char* vision) {
    const auto base = image_test::program_inputs(kSize, 2);
    auto inputs = base;
    inputs.push_back({"script", SD_DART_PROGRAM_INPUT_STRING, "x", 0, 0, nullptr, 0});
    expect_refused(context, inputs, SD_STATUS_INVALID_ARGUMENT, "unknown program input 'script'");
    inputs = base;
    inputs.push_back(base.front());
    expect_refused(context, inputs, SD_STATUS_INVALID_ARGUMENT, "given twice");
    inputs = base;
    inputs.erase(inputs.begin());
    expect_refused(context, inputs, SD_STATUS_INVALID_ARGUMENT, "'prompt' is missing");
    inputs = base;
    find(inputs, "steps").kind = SD_DART_PROGRAM_INPUT_FLOAT;
    expect_refused(context, inputs, SD_STATUS_INVALID_ARGUMENT, "wrong kind");
    inputs = base;
    find(inputs, "steps").integer = 201;
    expect_refused(context, inputs, SD_STATUS_INVALID_ARGUMENT, "'steps' is out of range");
    inputs = base;
    find(inputs, "cfg_scale").number = 0.0 / 0.0;
    expect_refused(context, inputs, SD_STATUS_INVALID_ARGUMENT, "'cfg_scale' is out of range");
    inputs = base;
    find(inputs, "prompt").string = nullptr;
    expect_refused(context, inputs, SD_STATUS_INVALID_ARGUMENT, "has no string");
    inputs = base;
    find(inputs, "width").integer = 65;
    expect_refused(context, inputs, SD_STATUS_INVALID_ARGUMENT, "width must be a multiple of");
    expect_refused(context, base, SD_STATUS_INVALID_ARGUMENT, "unknown program", 99);
    CHECK(sd_dart_run_image_program_v1(context, 0, base.data(), base.size(), nullptr) == SD_STATUS_INVALID_ARGUMENT);

    const uint8_t pixels[3 * 8 * 8]{};
    const int64_t shape[]{3, 8, 8};
    const sd_tensor_t* image = sd_tensor_create(SD_TENSOR_U8, 3, shape, pixels, sizeof(pixels));
    inputs = adapter_inputs(adapter, vision, &image);
    expect_refused(context, inputs, SD_STATUS_UNSUPPORTED, "model family: pixart",
                   SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG);
    const float values[3 * 8 * 8]{};
    const sd_tensor_t* floats = sd_tensor_create(SD_TENSOR_F32, 3, shape, values, sizeof(values));
    find(inputs, "ip_reference").tensors = &floats;
    expect_refused(context, inputs, SD_STATUS_INVALID_ARGUMENT, "one U8 RGB image",
                   SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG);
    sd_tensor_free(const_cast<sd_tensor_t*>(floats));
    find(inputs, "ip_reference").tensors = &image;
    find(inputs, "ip_reference").tensor_count = 0;
    expect_refused(context, inputs, SD_STATUS_INVALID_ARGUMENT, "one U8 RGB image",
                   SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG);
    sd_tensor_free(const_cast<sd_tensor_t*>(image));
}

// Runs a long program and, once it samples, calls `during` and cancels it.
template <class During>
void while_sampling(sd_ctx_t* context, During&& during) {
    uint64_t before = 0;
    sd_dart_progress_read(0, nullptr, 0, &before);
    std::atomic<bool> done{false};
    sd_status_t status = SD_STATUS_OK;
    std::thread worker([&] {
        status = run(context, SD_DART_PROGRAM_PLAIN_TXT2IMG, image_test::program_inputs(kSize, 200));
        done = true;
    });
    uint64_t latest = before;
    while (!done && latest == before) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        sd_dart_progress_read(0, nullptr, 0, &latest);
    }
    CHECK(!done);
    during();
    sd_dart_cancel_generation(context, SD_CANCEL_ALL);
    worker.join();
    CHECK(status == SD_STATUS_CANCELLED);
}

// Context settings a program takes from the context, or refuses.
void check_context_settings(const char* model, const char* backend) {
    const auto load = [](const sd_opt_t* options) {
        sd_ctx_t* context = nullptr;
        CHECK(sd_dart_ctx_create_v2(options, &context) == SD_STATUS_OK);
        return context;
    };
    for (const auto& [key, value] : {std::pair<const char*, const char*>{"rng_type", "cpu"}, {"prediction", "v"}}) {
        auto options = image_test::context_options(model, backend, true);
        image_test::require(sd_opt_set_string(options.get(), key, value));
        sd_ctx_t* context = load(options.get());
        auto plain = image_test::image_options(kSize, 2);
        image_test::require(sd_opt_set_string(plain.get(), "sample.method", "euler"));
        image_test::require(sd_opt_set_string(plain.get(), "sample.scheduler", "discrete"));
        std::vector<uint8_t> actual;
        CHECK(run(context, SD_DART_PROGRAM_PLAIN_TXT2IMG, image_test::program_inputs(kSize, 2), &actual) ==
              SD_STATUS_OK);
        const auto expected = generate(context, plain.get());
        CHECK(actual == expected);
        sd_dart_exit_free(context);
        // The setting has to show, or ignoring it would pass.
        auto defaults = image_test::context_options(model, backend, true);
        context       = load(defaults.get());
        CHECK(generate(context, plain.get()) != expected);
        sd_dart_exit_free(context);
    }
    auto options = image_test::context_options(model, backend, true);
    image_test::require(sd_opt_set_string(options.get(), "sampler_rng_type", "cpu"));
    sd_ctx_t* context = load(options.get());
    expect_refused(context, image_test::program_inputs(kSize, 1), SD_STATUS_UNSUPPORTED, "sampler_rng_type");
    sd_dart_exit_free(context);

    options = image_test::context_options(model, backend, true);
    const sd_embedding_t embedding{"lighthouse", model};
    image_test::require(sd_opt_set_embeddings(options.get(), "embeddings", &embedding, 1));
    context = load(options.get());
    expect_refused(context, image_test::program_inputs(kSize, 1), SD_STATUS_UNSUPPORTED, "context embeddings");
    sd_dart_exit_free(context);
}

// The files are checked before the family, so a PixArt context shows whether
// they were accepted.
void check_files(char** argv, int argc) {
    auto options = image_test::context_options(argv[2], argv[3], true);
    sd_ctx_t* context = nullptr;
    CHECK(sd_dart_ctx_create_v2(options.get(), &context) == SD_STATUS_OK);
    const uint8_t pixels[3 * 8 * 8]{};
    const int64_t shape[]{3, 8, 8};
    const sd_tensor_t* image = sd_tensor_create(SD_TENSOR_U8, 3, shape, pixels, sizeof(pixels));
    for (int i = 4; i + 2 < argc; i += 3) {
        const bool accepted = std::strcmp(argv[i + 2], "-") == 0;
        std::printf("%s %s\n", argv[i], argv[i + 1]);
        std::fflush(stdout);
        expect_refused(context, adapter_inputs(argv[i], argv[i + 1], &image),
                       accepted ? SD_STATUS_UNSUPPORTED : SD_STATUS_LOAD_FAILED,
                       accepted ? "model family: pixart" : argv[i + 2],
                       SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG);
    }
    sd_tensor_free(const_cast<sd_tensor_t*>(image));
    sd_dart_exit_free(context);
}

// The program text decides what a run on real weights loads and conditions on.
void check_rendered_adapter_program() {
    char text[SD_DART_LOG_TEXT_SIZE];
    uint64_t after = 0;
    std::string program;
    while (const uint64_t next = sd_dart_log_read(after, text, sizeof(text), nullptr, nullptr)) {
        if (std::strstr(text, "Checking DGL program") && std::strstr(text, "ip_adapter::load")) program = text;
        after = next;
    }
    CHECK(program.find("ip_vision = load_vision_encoder(ip_vision_path)\n") != std::string::npos);
    CHECK(program.find("ip_model = ip_adapter::load(ip_adapter_path, family = \"sd1\")\n") != std::string::npos);
    CHECK(program.find("ip_negative = ip_adapter::project(ip_model, tensor::zeros_like(ip_embedding))\n") !=
          std::string::npos);
}

void exercise(const char* model, const char* backend, const char* adapter, const char* vision) {
    sd_dart_log_enable();
    sd_dart_log_set_level(SD_LOG_VERBOSE);
    sd_dart_progress_enable();
    auto options = image_test::context_options(model, backend, true);
    image_test::require(sd_opt_set_bool(options.get(), "eager_load", true));
    uint64_t mark = latest_log();
    sd_ctx_t* context = nullptr;
    CHECK(sd_dart_ctx_create_v2(options.get(), &context) == SD_STATUS_OK);
    CHECK(model_reads(model, mark) > 0);
    mark = latest_log();

    // A prompt that would end the program text if it were not escaped.
    const char* prompt = "a \"quoted\" lighthouse\n}\\";
    for (const double cfg : {1.0, 4.0}) {
        auto plain = image_test::image_options(kSize, 2);
        image_test::require(sd_opt_set_float(plain.get(), "sample.guidance.txt_cfg", cfg));
        image_test::require(sd_opt_set_string(plain.get(), "prompt", prompt));
        image_test::require(sd_opt_set_string(plain.get(), "negative_prompt", "fog"));
        image_test::require(sd_opt_set_string(plain.get(), "sample.method", "euler"));
        image_test::require(sd_opt_set_string(plain.get(), "sample.scheduler", "discrete"));
        const auto expected = generate(context, plain.get());
        auto inputs = image_test::program_inputs(kSize, 2);
        find(inputs, "cfg_scale").number = cfg;
        find(inputs, "prompt").string = prompt;
        inputs.push_back({"negative_prompt", SD_DART_PROGRAM_INPUT_STRING, "fog", 0, 0, nullptr, 0});
        std::vector<uint8_t> actual;
        CHECK(run(context, SD_DART_PROGRAM_PLAIN_TXT2IMG, inputs, &actual) == SD_STATUS_OK);
        CHECK(actual == expected);
        CHECK(generate(context, plain.get()) == expected);
    }
    CHECK(model_reads(model, mark) == 0);

    check_inputs(context, adapter, vision);

    while_sampling(context, [&] {
        sd_result_t* out = nullptr;
        const auto plain = image_test::image_options(kSize, 1);
        CHECK(sd_dart_generate_image_v2(context, plain.get(), &out) == SD_STATUS_BUSY && !out);
        CHECK(run(context, SD_DART_PROGRAM_PLAIN_TXT2IMG, image_test::program_inputs(kSize, 1)) == SD_STATUS_BUSY);
    });
    CHECK(run(context, SD_DART_PROGRAM_PLAIN_TXT2IMG, image_test::program_inputs(kSize, 1)) == SD_STATUS_OK);
    sd_dart_exit_free(context);

    sd_ctx_t* untracked = nullptr;
    CHECK(sd_ctx_create(options.get(), &untracked) == SD_STATUS_OK);
    expect_refused(untracked, image_test::program_inputs(kSize, 1), SD_STATUS_INVALID_ARGUMENT,
                   "created by the native wrapper");
    sd_ctx_free(untracked);
    check_context_settings(model, backend);
    CHECK(sd_dart_exit_tracked_count() == 0);
}

// Real weights. The references are procedural patterns.
void ip_adapter(char** argv, int argc) {
    const char* model = argv[2];
    const char* backend = argv[5];
    const int size = std::atoi(argv[6]);
    const int steps = std::atoi(argv[7]);
    const std::string out = argv[8];
    auto options = image_test::context_options(model, backend);
    image_test::require(sd_opt_set_bool(options.get(), "eager_load", true));
    sd_ctx_t* context = nullptr;
    CHECK(sd_dart_ctx_create_v2(options.get(), &context) == SD_STATUS_OK);

    const auto plain_inputs = [&] {
        auto inputs = image_test::program_inputs(size, steps);
        find(inputs, "cfg_scale").number = 7;
        return inputs;
    };
    auto plain = image_test::image_options(size, steps);
    image_test::require(sd_opt_set_float(plain.get(), "sample.guidance.txt_cfg", 7));
    image_test::require(sd_opt_set_string(plain.get(), "sample.method", "euler"));
    image_test::require(sd_opt_set_string(plain.get(), "sample.scheduler", "discrete"));
    const auto baseline = generate(context, plain.get());
    std::vector<uint8_t> actual;
    CHECK(run(context, SD_DART_PROGRAM_PLAIN_TXT2IMG, plain_inputs(), &actual) == SD_STATUS_OK);
    CHECK(actual == baseline);

    constexpr int kReference = 224;
    std::vector<uint8_t> bytes[2];
    for (int y = 0; y < kReference; ++y)
        for (int x = 0; x < kReference; ++x) {
            const bool stripe = (x / 28) % 2;
            bytes[0].insert(bytes[0].end(), {220, static_cast<uint8_t>(stripe ? 40 : 160), 20});
            const bool check = ((x / 56) + (y / 56)) % 2;
            bytes[1].insert(bytes[1].end(), {20, 60, static_cast<uint8_t>(check ? 230 : 90)});
        }
    const int64_t shape[]{3, kReference, kReference};
    const sd_tensor_t* references[2];
    for (int i = 0; i < 2; ++i)
        references[i] = sd_tensor_create(SD_TENSOR_U8, 3, shape, bytes[i].data(), bytes[i].size());

    const auto adapted = [&](const char* adapter, int reference, double strength) {
        auto inputs = plain_inputs();
        inputs.push_back({"ip_vision_path", SD_DART_PROGRAM_INPUT_STRING, argv[3], 0, 0, nullptr, 0});
        inputs.push_back({"ip_adapter_path", SD_DART_PROGRAM_INPUT_STRING, adapter, 0, 0, nullptr, 0});
        inputs.push_back({"ip_reference", SD_DART_PROGRAM_INPUT_TENSOR, nullptr, 0, 0, &references[reference], 1});
        inputs.push_back({"ip_strength", SD_DART_PROGRAM_INPUT_FLOAT, nullptr, 0, strength, nullptr, 0});
        return inputs;
    };
    const auto render = [&](const char* name, int reference, double strength) {
        const auto started = std::chrono::steady_clock::now();
        std::vector<uint8_t> pixels;
        CHECK(run(context, SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG, adapted(argv[4], reference, strength), &pixels) ==
              SD_STATUS_OK);
        std::printf("%s %.1f s\n", name,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        FILE* file = std::fopen((out + "/" + name + ".ppm").c_str(), "wb");
        CHECK(file);
        std::fprintf(file, "P6\n%d %d\n255\n", size, size);
        std::fwrite(pixels.data(), 1, pixels.size(), file);
        std::fclose(file);
        return pixels;
    };
    std::printf("memory after plain runs: %.2f GiB\n", footprint_gib());
    const auto first = render("orange", 0, 0.8);
    const double one_adapter = footprint_gib();
    std::printf("memory after one adapter and encoder: %.2f GiB\n", one_adapter);
    CHECK(first != baseline);
    CHECK(render("blue", 1, 0.8) != first);
    CHECK(render("orange-weak", 0, 0.3) != first);
    CHECK(render("orange-again", 0, 0.8) == first);
    std::printf("zero strength equals plain: %s\n", render("zero", 0, 0) == baseline ? "yes" : "no");
    CHECK(generate(context, plain.get()) == baseline);
    // Other paths to the same files are other adapters and encoders.
    for (int copy = 0; copy < 2; ++copy) {
        std::string paths[2];
        for (int file = 0; file < 2; ++file) {
            paths[file] = out + "/copy" + std::to_string(copy) + (file ? "-adapter" : "-vision") + ".safetensors";
            std::filesystem::remove(paths[file]);
            // Hard links, as symlinks resolve to one cache entry.
            std::error_code error;
            std::filesystem::create_hard_link(argv[3 + file], paths[file], error);
            if (error) std::filesystem::copy_file(argv[3 + file], paths[file]);
        }
        auto inputs = adapted(paths[1].c_str(), 0, 0.8);
        find(inputs, "ip_vision_path").string = paths[0].c_str();
        std::vector<uint8_t> pixels;
        CHECK(run(context, SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG, inputs, &pixels) == SD_STATUS_OK);
        CHECK(pixels == first);
        std::printf("memory after %d more: %.2f GiB\n", copy + 1, footprint_gib());
        for (const auto& path : paths) std::filesystem::remove(path);
    }
    CHECK(footprint_gib() < one_adapter + 1);

    // A reference of one row: cropped before the resize, so fast to cancel.
    const std::vector<uint8_t> row(3 * 4096, 128);
    const int64_t thin[]{3, 1, 4096};
    const sd_tensor_t* narrow = sd_tensor_create(SD_TENSOR_U8, 3, thin, row.data(), row.size());
    auto extreme = adapted(argv[4], 0, 0.8);
    find(extreme, "ip_reference").tensors = &narrow;
    const auto timed = [](const char* name, const auto& action) {
        const auto started = std::chrono::steady_clock::now();
        action();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::printf("%s %.1f s\n", name, seconds);
        return seconds;
    };
    timed("1x4096 reference", [&] { CHECK(run(context, SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG, extreme) == SD_STATUS_OK); });
    std::atomic<bool> done{false};
    sd_status_t status = SD_STATUS_OK;
    std::thread worker([&] {
        status = run(context, SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG, extreme);
        done = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    CHECK(!done);
    CHECK(timed("1x4096 cancel", [&] {
              sd_dart_cancel_generation(context, SD_CANCEL_ALL);
              worker.join();
          }) < 10);
    CHECK(status == SD_STATUS_CANCELLED);
    sd_tensor_free(const_cast<sd_tensor_t*>(narrow));
    for (int i = 9; i < argc; ++i) {
        const auto status = run(context, SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG, adapted(argv[i], 0, 0.8));
        char error[4096]{};
        CHECK(status != SD_STATUS_OK && sd_dart_last_error(error, sizeof(error)) > 0);
        std::printf("refused %s (%d)\n", argv[i], status);
    }
    CHECK(generate(context, plain.get()) == baseline);
    for (const auto* reference : references)
        sd_tensor_free(const_cast<sd_tensor_t*>(reference));
    sd_dart_exit_free(context);
    CHECK(sd_dart_exit_tracked_count() == 0);
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc >= 2);
    if (std::string(argv[1]) == "status") {
        sd_dart_log_enable();
        sd_dart_log_set_level(SD_LOG_DEBUG);
        CHECK(sd_dart_program_status_v1(SD_DART_PROGRAM_PLAIN_TXT2IMG) == SD_STATUS_OK);
        CHECK(sd_dart_program_status_v1(SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG) == SD_STATUS_OK);
        CHECK(sd_dart_program_status_v1(99) == SD_STATUS_INVALID_ARGUMENT);
        check_rendered_adapter_program();
        return 0;
    }
    if (std::string(argv[1]) == "ip-adapter") {
        CHECK(argc >= 9);
        ip_adapter(argv, argc);
        return 0;
    }
    if (std::string(argv[1]) == "files") {
        CHECK(argc >= 7);
        check_files(argv, argc);
        return 0;
    }
    CHECK(argc == 6);
    exercise(argv[2], argv[3], argv[4], argv[5]);
}
