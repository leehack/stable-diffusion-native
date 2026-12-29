#include "image_runtime_options.h"

#include <atomic>
#include <chrono>
#include <fstream>
#include <iterator>
#include <thread>

#define CHECK(condition)                                                                    \
    do {                                                                                   \
        if (!(condition)) {                                                                \
            std::fprintf(stderr, "line %d: %s; upstream error: %s\n",                        \
                         __LINE__, #condition, sd_get_last_error());                        \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

namespace {

using Upscaler = std::unique_ptr<sd_upscaler_t, decltype(&sd_dart_exit_free)>;

Upscaler create(const char* model, const char* backend, int tile) {
    const auto options = image_test::upscaler_options(model, backend, tile);
    sd_upscaler_t* handle = nullptr;
    CHECK(sd_dart_upscaler_create_v1(options.get(), &handle) == SD_STATUS_OK);
    CHECK(handle != nullptr);
    return {handle, sd_dart_exit_free};
}

uint64_t latest_tile() {
    uint64_t latest = 0;
    CHECK(sd_dart_upscaler_progress_read_v1(0, nullptr, 0, &latest) == 0);
    return latest;
}

uint64_t latest_sampling() {
    uint64_t latest = 0;
    CHECK(sd_dart_progress_read(0, nullptr, 0, &latest) == 0);
    return latest;
}

std::vector<uint8_t> upscale(sd_upscaler_t* handle, const sd_upscale_opt_t* options,
                             int width, int height) {
    sd_result_t* out = nullptr;
    CHECK(sd_dart_upscale_v1(handle, options, &out) == SD_STATUS_OK);
    const image_test::Result result(out, sd_result_free);
    CHECK(sd_result_get_image_count(out) == 1);
    const auto* image = sd_result_get_image(out, 0);
    CHECK(sd_tensor_type(image) == SD_TENSOR_U8 && sd_tensor_rank(image) == 3);
    CHECK(sd_tensor_dim(image, 0) == 3 && sd_tensor_dim(image, 1) == width && sd_tensor_dim(image, 2) == height);
    const auto* data = static_cast<const uint8_t*>(sd_tensor_data(image));
    return {data, data + sd_tensor_byte_size(image)};
}

void check_tiles(uint64_t after, uint64_t id, size_t passes) {
    sd_dart_upscaler_progress_t reports[64]{};
    uint64_t latest = 0;
    const auto count = sd_dart_upscaler_progress_read_v1(after, reports, 64, &latest);
    CHECK(count > 0 && latest == after + count);
    int32_t completed = 0;
    int32_t tiles = 0;
    size_t finished = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& report = reports[i];
        CHECK(report.sequence == after + i + 1 && report.upscaler_id == id);
        if (completed == 0) {
            CHECK(report.total > 1);
            tiles = report.total;
        }
        CHECK(report.completed == completed && report.total == tiles);
        if (completed++ == tiles) {
            ++finished;
            completed = 0;
        }
    }
    CHECK(completed == 0 && finished == passes);
}

void exercise(const char* model, const char* backend, const char* architecture, int scale) {
    auto handle = create(model, backend, 16);
    sd_dart_upscaler_info_t info{};
    CHECK(sd_dart_upscaler_info_v1(handle.get(), &info));
    CHECK(info.id != 0 && info.scale == scale && std::strcmp(info.architecture, architecture) == 0);
    CHECK(!sd_dart_upscaler_info_v1(nullptr, &info));
    CHECK(!sd_dart_upscaler_info_v1(handle.get(), nullptr));

    const auto sample = latest_sampling();
    auto after = latest_tile();
    const auto small = image_test::upscale_options(9, 7);
    sd_dart_upscaler_cancel_v1(handle.get());
    upscale(handle.get(), small.get(), 9 * scale, 7 * scale);
    CHECK(latest_tile() == after);

    const auto tiled = image_test::upscale_options(28, 21);
    const auto expected = upscale(handle.get(), tiled.get(), 28 * scale, 21 * scale);
    check_tiles(after, info.id, 1);
    if (scale == 1) {
        after = latest_tile();
        const auto repeats = image_test::upscale_options(28, 21, 2);
        upscale(handle.get(), repeats.get(), 28, 21);
        check_tiles(after, info.id, 2);
    }

    if (std::strcmp(architecture, "esrgan") == 0) {
        const auto large = image_test::upscale_options(192, 128);
        after = latest_tile();
        std::atomic<bool> done{false};
        sd_status_t status = SD_STATUS_OK;
        sd_result_t* out = nullptr;
        std::thread worker([&] {
            status = sd_dart_upscale_v1(handle.get(), large.get(), &out);
            done = true;
        });
        bool cancelled_on_progress = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!done && std::chrono::steady_clock::now() < deadline) {
            sd_dart_upscaler_progress_t reports[8]{};
            const auto count = sd_dart_upscaler_progress_read_v1(after, reports, 8, nullptr);
            if (count != 0) {
                after = reports[count - 1].sequence;
                if (reports[count - 1].completed >= 1) {
                    sd_dart_upscaler_cancel_v1(handle.get());
                    cancelled_on_progress = true;
                    break;
                }
            }
            std::this_thread::yield();
        }
        worker.join();
        const image_test::Result result(out, sd_result_free);
        CHECK(cancelled_on_progress && status == SD_STATUS_CANCELLED && out == nullptr);
        CHECK(upscale(handle.get(), tiled.get(), 28 * scale, 21 * scale) == expected);
    }

    CHECK(latest_sampling() == sample);
    auto* freed = handle.release();
    sd_dart_exit_free(freed);
    sd_dart_upscaler_cancel_v1(freed);
    CHECK(!sd_dart_upscaler_info_v1(freed, &info));
    sd_dart_exit_free(freed);
    CHECK(sd_dart_exit_tracked_count() == 0);

    const auto options = image_test::upscaler_options(model, backend, 16);
    sd_upscaler_t* raw = nullptr;
    CHECK(sd_upscaler_create(options.get(), &raw) == SD_STATUS_OK);
    CHECK(!sd_dart_upscaler_info_v1(raw, &info));
    sd_dart_upscaler_cancel_v1(raw);
    sd_result_t* out = nullptr;
    CHECK(sd_dart_upscale_v1(raw, small.get(), &out) == SD_STATUS_INVALID_ARGUMENT && out == nullptr);
    sd_upscaler_free(raw);
}

void cancellation_boundaries(const char* model, const char* backend) {
    auto handle = create(model, backend, 16);
    const auto untiled = image_test::upscale_options(9, 7);
    const auto before = latest_tile();
    struct GraphProbe {
        sd_upscaler_t* handle;
        bool cancelled = false;
    } probe{handle.get()};
    sd_set_backend_eval_callback(+[](ggml_tensor*, bool ask, void* data) {
        auto& state = *static_cast<GraphProbe*>(data);
        if (ask && !state.cancelled) {
            sd_dart_upscaler_cancel_v1(state.handle);
            state.cancelled = true;
        }
        return false;
    }, &probe);
    sd_result_t* out = nullptr;
    const auto status = sd_dart_upscale_v1(handle.get(), untiled.get(), &out);
    sd_set_backend_eval_callback(nullptr, nullptr);
    CHECK(probe.cancelled && status == SD_STATUS_CANCELLED && out == nullptr);
    CHECK(latest_tile() == before);
    upscale(handle.get(), untiled.get(), 9, 7);

    struct RepeatProbe {
        sd_upscaler_t* handle;
        int passes = 0;
        int finished = 0;
    } repeats{handle.get()};
    const sd_progress_options_t quiet{};
    CHECK(sd_upscaler_set_progress_callback(handle.get(), +[](const sd_generation_progress_t* progress, void* data) {
        if (std::strcmp(progress->stage, "tiling") != 0) return;
        auto& state = *static_cast<RepeatProbe*>(data);
        if (progress->completed == 0) ++state.passes;
        if (progress->completed == progress->total) {
            ++state.finished;
            sd_dart_upscaler_cancel_v1(state.handle);
        }
    }, &repeats, &quiet) == SD_STATUS_OK);
    const auto request = image_test::upscale_options(28, 21, 2);
    CHECK(sd_dart_upscale_v1(handle.get(), request.get(), &out) == SD_STATUS_CANCELLED);
    CHECK(out == nullptr && repeats.passes == 1 && repeats.finished == 1);
}

void refresh(const char* model, const char* backend, const char* replacement, const char* invalid,
             const char* recovery, int scale, bool cancel) {
    auto handle = create(model, backend, 16);
    sd_dart_upscaler_info_t info{};
    CHECK(sd_dart_upscaler_info_v1(handle.get(), &info));
    const uint64_t id = info.id;
    CHECK(id != 0 && info.scale == 1 && std::strcmp(info.architecture, "esrgan") == 0);
    const auto request = image_test::upscale_options(9, 7);
    upscale(handle.get(), request.get(), 9, 7);

    CHECK(std::rename(replacement, model) == 0);
    sd_result_t* result = nullptr;
    if (cancel) {
        sd_set_backend_eval_callback(+[](ggml_tensor*, bool ask, void* data) {
            if (ask) sd_dart_upscaler_cancel_v1(static_cast<sd_upscaler_t*>(data));
            return false;
        }, handle.get());
        const auto status = sd_dart_upscale_v1(handle.get(), request.get(), &result);
        sd_set_backend_eval_callback(nullptr, nullptr);
        CHECK(status == SD_STATUS_CANCELLED && result == nullptr);
    } else {
        upscale(handle.get(), request.get(), 9 * scale, 7 * scale);
    }
    CHECK(sd_dart_upscaler_info_v1(handle.get(), &info));
    CHECK(info.id == id && info.scale == scale && std::strcmp(info.architecture, "mosr") == 0);
    upscale(handle.get(), request.get(), 9 * scale, 7 * scale);

    CHECK(std::rename(invalid, model) == 0);
    CHECK(sd_dart_upscale_v1(handle.get(), request.get(), &result) == SD_STATUS_LOAD_FAILED);
    char error[2048]{};
    CHECK(result == nullptr && sd_dart_last_error(error, sizeof(error)) > 0);
    CHECK(sd_dart_upscaler_info_v1(handle.get(), &info));
    CHECK(info.id == id && info.scale == 0 && info.architecture[0] == '\0');

    CHECK(std::rename(recovery, model) == 0);
    upscale(handle.get(), request.get(), 9, 7);
    CHECK(sd_dart_upscaler_info_v1(handle.get(), &info));
    CHECK(info.id == id && info.scale == 1 && std::strcmp(info.architecture, "esrgan") == 0);
}

void unique_ids(const char* model, const char* backend) {
    auto first = create(model, backend, 16);
    auto second = create(model, backend, 16);
    sd_dart_upscaler_info_t first_info{}, second_info{}, reopened_info{};
    CHECK(sd_dart_upscaler_info_v1(first.get(), &first_info));
    CHECK(sd_dart_upscaler_info_v1(second.get(), &second_info));
    CHECK(first_info.id > 0 && second_info.id > first_info.id);
    first.reset();
    auto reopened = create(model, backend, 16);
    CHECK(sd_dart_upscaler_info_v1(reopened.get(), &reopened_info));
    CHECK(reopened_info.id > second_info.id);
    auto after = latest_tile();
    const auto request = image_test::upscale_options(28, 21);
    upscale(second.get(), request.get(), 28, 21);
    check_tiles(after, second_info.id, 1);
    after = latest_tile();
    upscale(reopened.get(), request.get(), 28, 21);
    check_tiles(after, reopened_info.id, 1);
}

void reject_layout(const char* model, const char* backend, const char* replacement,
                   const char* recovery) {
    const auto options = image_test::upscaler_options(replacement, backend, 16);
    sd_upscaler_t* out = nullptr;
    CHECK(sd_dart_upscaler_create_v1(options.get(), &out) == SD_STATUS_LOAD_FAILED);
    char error[2048]{};
    CHECK(out == nullptr && sd_dart_last_error(error, sizeof(error)) > 0);
    CHECK(sd_dart_exit_tracked_count() == 0);
    std::printf("%s\n", error);

    auto handle = create(model, backend, 16);
    const auto request = image_test::upscale_options(9, 7);
    const auto expected = upscale(handle.get(), request.get(), 18, 14);
    CHECK(std::rename(replacement, model) == 0);
    sd_result_t* result = nullptr;
    CHECK(sd_dart_upscale_v1(handle.get(), request.get(), &result) == SD_STATUS_LOAD_FAILED);
    CHECK(result == nullptr && sd_dart_last_error(error, sizeof(error)) > 0);

    CHECK(std::rename(recovery, model) == 0);
    CHECK(upscale(handle.get(), request.get(), 18, 14) == expected);
    handle.reset();
    CHECK(sd_dart_exit_tracked_count() == 0);
}

void reject(const char* model, const char* backend, bool may_fail_on_upscale) {
    const auto options = image_test::upscaler_options(model, backend, 16);
    sd_upscaler_t* out = nullptr;
    const auto status = sd_dart_upscaler_create_v1(options.get(), &out);
    char error[2048]{};
    if (status != SD_STATUS_OK) {
        CHECK(out == nullptr && sd_dart_last_error(error, sizeof(error)) > 0);
        std::printf("rejected at create (%d)\n", status);
    } else {
        CHECK(may_fail_on_upscale && out != nullptr);
        const Upscaler handle(out, sd_dart_exit_free);
        const auto request = image_test::upscale_options(9, 7);
        for (int attempt = 0; attempt < 2; ++attempt) {
            sd_result_t* result = nullptr;
            const auto failed = sd_dart_upscale_v1(out, request.get(), &result);
            CHECK(failed != SD_STATUS_OK && result == nullptr);
            CHECK(sd_dart_last_error(error, sizeof(error)) > 0);
            CHECK(std::strstr(error, "Metal backend failed") == nullptr);
            std::printf("rejected at upscale (%d)\n", failed);
        }
    }
    CHECK(sd_dart_exit_tracked_count() == 0);
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc >= 4);
    const std::string scenario = argv[1];
    const char* model = argv[2];
    const char* backend = argv[3];
    if (scenario == "exercise") {
        CHECK(argc == 6);
        exercise(model, backend, argv[4], std::atoi(argv[5]));
    } else if (scenario == "boundaries") {
        cancellation_boundaries(model, backend);
    } else if (scenario == "refresh") {
        CHECK(argc == 9);
        refresh(model, backend, argv[4], argv[5], argv[6], std::atoi(argv[7]), std::atoi(argv[8]) != 0);
    } else if (scenario == "unique-ids") {
        unique_ids(model, backend);
    } else if (scenario == "reject-layout") {
        CHECK(argc == 6);
        reject_layout(model, backend, argv[4], argv[5]);
    } else if (scenario == "reject" || scenario == "truncated") {
        reject(model, backend, scenario == "truncated");
    } else if (scenario == "rgb") {
        CHECK(argc == 9);
        const int width = std::atoi(argv[4]);
        const int height = std::atoi(argv[5]);
        auto handle = create(model, backend, std::atoi(argv[6]));
        std::ifstream input(argv[7], std::ios::binary);
        const std::vector<uint8_t> pixels((std::istreambuf_iterator<char>(input)), {});
        const auto request = image_test::upscale_options(width, height, 1, pixels);
        sd_dart_upscaler_info_t info{};
        CHECK(sd_dart_upscaler_info_v1(handle.get(), &info));
        const auto result = upscale(handle.get(), request.get(), width * info.scale, height * info.scale);
        std::ofstream output(argv[8], std::ios::binary);
        CHECK(output.write(reinterpret_cast<const char*>(result.data()), result.size()));
    } else {
        CHECK(false);
    }
}
