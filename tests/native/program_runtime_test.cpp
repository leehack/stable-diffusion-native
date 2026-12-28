// Usage: program_runtime_test status
//        program_runtime_test run <model> <backend>
//
// `run` needs the PixArt model of `exit_teardown_runtime_test make-model`.
//        program_runtime_test ip-adapter <sd15> <vision> <adapter> <backend> <size> <steps> <out-dir> [<bad>...]
#include "image_runtime_options.h"

#include <atomic>
#include <chrono>
#include <string>
#include <thread>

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

void check_inputs(sd_ctx_t* context) {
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
    inputs = base;
    inputs.push_back({"ip_vision_path", SD_DART_PROGRAM_INPUT_STRING, "v.safetensors", 0, 0, nullptr, 0});
    inputs.push_back({"ip_adapter_path", SD_DART_PROGRAM_INPUT_STRING, "a.safetensors", 0, 0, nullptr, 0});
    inputs.push_back({"ip_reference", SD_DART_PROGRAM_INPUT_TENSOR, nullptr, 0, 0, &image, 1});
    inputs.push_back({"ip_strength", SD_DART_PROGRAM_INPUT_FLOAT, nullptr, 0, 1, nullptr, 0});
    expect_refused(context, inputs, SD_STATUS_UNSUPPORTED, "model family: pixart",
                   SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG);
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

void exercise(const char* model, const char* backend) {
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

    check_inputs(context);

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
    const auto first = render("orange", 0, 0.8);
    CHECK(first != baseline);
    CHECK(render("blue", 1, 0.8) != first);
    CHECK(render("orange-weak", 0, 0.3) != first);
    CHECK(render("orange-again", 0, 0.8) == first);
    std::printf("zero strength equals plain: %s\n", render("zero", 0, 0) == baseline ? "yes" : "no");
    CHECK(generate(context, plain.get()) == baseline);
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
        CHECK(sd_dart_program_status_v1(SD_DART_PROGRAM_PLAIN_TXT2IMG) == SD_STATUS_OK);
        CHECK(sd_dart_program_status_v1(SD_DART_PROGRAM_IP_ADAPTER_SD1_TXT2IMG) == SD_STATUS_OK);
        CHECK(sd_dart_program_status_v1(99) == SD_STATUS_INVALID_ARGUMENT);
        return 0;
    }
    if (std::string(argv[1]) == "ip-adapter") {
        CHECK(argc >= 9);
        ip_adapter(argv, argc);
        return 0;
    }
    CHECK(argc == 4);
    exercise(argv[2], argv[3]);
}
