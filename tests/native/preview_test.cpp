#include "sd_dart_internal.h"
#include "sd_dart_wrapper.h"

#include <array>
#include <atomic>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <thread>

struct sd_tensor_t {
    sd_tensor_type_t type = SD_TENSOR_U8;
    size_t rank = 3;
    int64_t dims[3] = {3, 2, 2};
    size_t bytes = 12;
    const void* data = nullptr;
};

struct sd_ctx_t {
    const char* model = "SD 2.x";
    bool image = true;
    sd_generation_progress_cb_t callback = nullptr;
    void* data = nullptr;
    bool preview = false;
    bool fail_restore = false;
    bool record_progress = false;
    int interval = 1;
    uint64_t request = 0;
    sd_status_t outcome = SD_STATUS_OK;
    void (*sampling)(sd_ctx_t*) = nullptr;
};

sd_tensor_type_t sd_tensor_type(const sd_tensor_t* t) { return t->type; }
size_t sd_tensor_rank(const sd_tensor_t* t) { return t->rank; }
int64_t sd_tensor_dim(const sd_tensor_t* t, size_t axis) { return t->dims[axis]; }
size_t sd_tensor_byte_size(const sd_tensor_t* t) { return t->bytes; }
const void* sd_tensor_data(const sd_tensor_t* t) { return t->data; }
const char* sd_get_model_version_name(const sd_ctx_t* ctx) { return ctx->model; }
bool sd_ctx_supports_image_generation(const sd_ctx_t* ctx) { return ctx->image; }
const char* sd_get_last_error() { return "stand-in failed"; }
void sd_dart_log_load_rejected(const char*) {}

sd_status_t sd_ctx_set_progress_callback(sd_ctx_t* ctx, sd_generation_progress_cb_t callback,
                                         void* data, const sd_progress_options_t* options) {
    const bool preview = options && options->preview.mode;
    if (!preview && ctx->fail_restore) return SD_STATUS_BUSY;
    if (preview) {
        assert(std::strcmp(options->preview.mode, "proj") == 0);
        assert(options->preview.interval == ctx->interval);
        assert(options->preview.denoised && !options->preview.noisy);
        assert(options->console_progress == !ctx->record_progress);
    }
    ctx->callback = callback;
    ctx->data = data;
    ctx->preview = preview;
    return SD_STATUS_OK;
}

sd_status_t sd_dart_preview_register(sd_ctx_t* ctx, sd_generation_progress_cb_t callback,
                                     void* data, const sd_progress_options_t* options) {
    return callback ? sd_ctx_set_progress_callback(ctx, callback, data, options)
                    : sd_dart_progress_restore(ctx, ctx->record_progress);
}

sd_status_t sd_generate_image(sd_ctx_t* ctx, const sd_img_gen_opt_t*, sd_result_t**) {
    if (ctx->sampling) ctx->sampling(ctx);
    return ctx->outcome;
}

namespace {

sd_dart_preview_opt_t options() {
    return {sd_dart_preview_next_id(), SD_DART_PREVIEW_MODE_PROJ, 1, 0};
}

void emit(sd_ctx_t* ctx, sd_tensor_t tensor, int step = 1, int count = 1) {
    const sd_tensor_t* frames[] = {&tensor};
    sd_sampling_progress_t sampling{2, .02f, {count, frames}, {}};
    const sd_generation_progress_t progress{"sampling", "", "steps", step, 25, &sampling};
    if (ctx->callback) ctx->callback(&progress, ctx->data);
}

void colored(sd_ctx_t* ctx, uint8_t color, int step = 1) {
    std::array<uint8_t, 12> pixels;
    pixels.fill(color);
    sd_tensor_t frame;
    frame.data = pixels.data();
    emit(ctx, frame, step);
    // The source is borrowed and upstream can overwrite it immediately.
    pixels.fill(0xaa);
}

sd_status_t run(sd_ctx_t& ctx, const sd_dart_preview_opt_t& opt, bool progress = false) {
    sd_result_t* result = nullptr;
    ctx.request = opt.request_id;
    ctx.record_progress = progress;
    return sd_dart_preview_run(&ctx, nullptr, &opt, &result, progress);
}

void read_frame(uint64_t id, sd_dart_preview_t& meta, uint8_t color) {
    std::array<uint8_t, 12> pixels{};
    assert(sd_dart_preview_read(id, 0, &meta, pixels.data(), pixels.size()) == SD_DART_PREVIEW_READ_OK);
    for (auto pixel : pixels) assert(pixel == color);
}

void test_latest() {
    sd_ctx_t ctx;
    ctx.sampling = [](sd_ctx_t* c) {
        for (int step = 1; step <= 20; ++step) colored(c, step, step);
        uint8_t source[13]{};
        sd_tensor_t frame;
        frame.data = source;
        auto bad = frame;
        bad.type = SD_TENSOR_F32;
        emit(c, bad);
        bad = frame;
        bad.rank = 2;
        emit(c, bad);
        bad = frame;
        bad.dims[0] = 4;
        emit(c, bad);
        bad = frame;
        bad.dims[1] = 0;
        emit(c, bad);
        bad = frame;
        bad.bytes = 13;
        emit(c, bad);
        bad = frame;
        bad.dims[1] = 100000;
        bad.bytes = 600000;
        emit(c, bad);
        bad = frame;
        bad.data = nullptr;
        emit(c, bad);
        emit(c, frame, 1, 2);
        bad = frame;
        bad.dims[1] = INT64_MAX;
        emit(c, bad);
    };
    const auto opt = options();
    assert(run(ctx, opt) == SD_STATUS_OK);
    sd_dart_preview_t meta{};
    uint8_t short_buffer = 42;
    assert(sd_dart_preview_read(opt.request_id, 0, &meta, &short_buffer, 1) ==
           SD_DART_PREVIEW_READ_TOO_SMALL);
    assert(meta.byte_size == 12 && short_buffer == 42);
    read_frame(opt.request_id, meta, 20);
    assert(meta.sequence == 20 && meta.dropped == 28 && meta.step == 20);
    assert(meta.steps == 25 && meta.sample_pass == 2);
    assert(meta.channels == 3 && meta.width == 2 && meta.height == 2);
    assert(sd_dart_preview_read(opt.request_id, meta.sequence, &meta, nullptr, 0) ==
           SD_DART_PREVIEW_READ_EMPTY);
    assert(meta.sequence == 20 && meta.dropped == 28);
    assert(sd_dart_preview_read(opt.request_id, 0, nullptr, nullptr, 0) ==
           SD_DART_PREVIEW_READ_INVALID);
    assert(sd_dart_preview_read(opt.request_id, 0, &meta, nullptr, 1) ==
           SD_DART_PREVIEW_READ_INVALID);
    assert(sd_dart_preview_read(sd_dart_preview_next_id(), 0, &meta, nullptr, 0) ==
           SD_DART_PREVIEW_READ_EMPTY);
    assert(meta.sequence == 0 && meta.dropped == 0);

    ctx.sampling = [](sd_ctx_t* c) {
        colored(c, 7);
        sd_dart_preview_t frame{};
        assert(sd_dart_preview_read(c->request, 0, &frame, nullptr, 0) ==
               SD_DART_PREVIEW_READ_TOO_SMALL);
        colored(c, 8);
    };
    const auto short_read = options();
    assert(run(ctx, short_read) == SD_STATUS_OK);
    read_frame(short_read.request_id, meta, 8);
    assert(meta.sequence == 2 && meta.dropped == 1);

    auto capped = options();
    capped.max_bytes = 11;
    ctx.sampling = [](sd_ctx_t* c) { colored(c, 7); };
    assert(run(ctx, capped) == SD_STATUS_OK);
    assert(sd_dart_preview_read(capped.request_id, 0, &meta, nullptr, 0) ==
           SD_DART_PREVIEW_READ_EMPTY);
    assert(meta.sequence == 0 && meta.dropped == 1);
}

void test_restore() {
    for (const auto outcome : {SD_STATUS_OK, SD_STATUS_CANCELLED, SD_STATUS_GENERATION_FAILED}) {
        for (const bool recording : {false, true}) {
            sd_ctx_t ctx;
            ctx.outcome = outcome;
            assert(sd_dart_progress_restore(&ctx, recording) == SD_STATUS_OK);
            const auto original = ctx.callback;
            ctx.sampling = [](sd_ctx_t* c) {
                colored(c, 77);
            };
            uint64_t before, after;
            sd_dart_progress_read(0, nullptr, 0, &before);
            assert(run(ctx, options(), recording) == outcome);
            assert(ctx.callback == original && !ctx.preview);
            sd_dart_progress_read(0, nullptr, 0, &after);
            assert(after == before + recording);
            assert(sd_generate_image(&ctx, nullptr, nullptr) == outcome);
            sd_dart_progress_read(0, nullptr, 0, &before);
            assert(before == after + recording);
        }
    }
}

sd_generation_progress_cb_t stale_callback = nullptr;
void* stale_data = nullptr;

void test_stale_callback() {
    sd_ctx_t ctx;
    ctx.fail_restore = true;
    ctx.sampling = [](sd_ctx_t* c) {
        stale_callback = c->callback;
        stale_data = c->data;
        colored(c, 9);
    };
    const auto original = options();
    assert(run(ctx, original) == SD_STATUS_OK);
    assert(ctx.preview);
    // Simulate a raw generation using the stale registration outside the
    // wrapper route. The token is still readable and must not change.
    colored(&ctx, 1);
    sd_dart_preview_t meta{};
    read_frame(original.request_id, meta, 9);
    assert(meta.sequence == 1 && meta.dropped == 0);

    sd_ctx_t next;
    next.sampling = [](sd_ctx_t* c) {
        sd_ctx_t stale;
        stale.callback = stale_callback;
        stale.data = stale_data;
        colored(&stale, 1);
        colored(c, 2);
    };
    const auto opt = options();
    assert(run(next, opt) == SD_STATUS_OK);
    read_frame(opt.request_id, meta, 2);
    assert(meta.sequence == 1 && meta.dropped == 0);
}

std::array<uint64_t, 4> fill_slots() {
    std::array<uint64_t, 4> requests;
    for (auto& request : requests) {
        sd_ctx_t ctx;
        ctx.sampling = [](sd_ctx_t* c) { colored(c, 9); };
        const auto opt = options();
        assert(run(ctx, opt) == SD_STATUS_OK);
        request = opt.request_id;
    }
    return requests;
}

void test_slot_retention() {
    const auto requests = fill_slots();
    sd_dart_preview_t meta{};
    for (auto request : requests) read_frame(request, meta, 9);
    sd_ctx_t next;
    next.sampling = [](sd_ctx_t* c) { colored(c, 7); };
    const auto opt = options();
    assert(run(next, opt) == SD_STATUS_OK);
    assert(sd_dart_preview_read(requests[0], 0, &meta, nullptr, 0) == SD_DART_PREVIEW_READ_EMPTY);
    assert(meta.sequence == 0 && meta.dropped == 0);
    for (size_t i = 1; i < requests.size(); ++i) read_frame(requests[i], meta, 9);
    read_frame(opt.request_id, meta, 7);
}

void test_options() {
    sd_ctx_t ctx;
    auto opt = options();
    opt.request_id = 0;
    assert(run(ctx, opt) == SD_STATUS_INVALID_ARGUMENT);
    opt = options();
    opt.interval = 0;
    assert(run(ctx, opt) == SD_STATUS_INVALID_ARGUMENT);
    opt.interval = 2;
    opt.mode = 0;
    assert(run(ctx, opt) == SD_STATUS_INVALID_ARGUMENT);
    opt.mode = SD_DART_PREVIEW_MODE_PROJ;
    ctx.interval = 2;
    assert(run(ctx, opt) == SD_STATUS_OK);
}

thread_local uint64_t inspect_reuse = 0;
thread_local void (*before_read)(uint64_t, std::atomic_flag&) = nullptr;
thread_local uint64_t replacement_id = 0;

void test_claim_while_reading() {
    const auto requests = fill_slots();
    before_read = [](uint64_t, std::atomic_flag& flag) {
        before_read = nullptr;
        assert(!flag.test_and_set());
        sd_ctx_t ctx;
        ctx.sampling = [](sd_ctx_t* c) { colored(c, 42); };
        const auto opt = options();
        replacement_id = opt.request_id;
        assert(run(ctx, opt) == SD_STATUS_OK);
        flag.clear();
    };
    sd_dart_preview_t meta{};
    read_frame(requests[0], meta, 9);
    assert(sd_dart_preview_read(requests[1], 0, &meta, nullptr, 0) == SD_DART_PREVIEW_READ_EMPTY);
    assert(meta.sequence == 0 && meta.dropped == 0);
    for (size_t i = 2; i < requests.size(); ++i) read_frame(requests[i], meta, 9);
    read_frame(replacement_id, meta, 42);
}

void test_contended_last_frame() {
    sd_ctx_t ctx;
    ctx.sampling = [](sd_ctx_t* c) {
        colored(c, 9);
        // Let the polling attempt represent a reader still holding the copy flag.
        before_read = [](uint64_t, std::atomic_flag& flag) {
            assert(!flag.test_and_set());
        };
        sd_dart_preview_t meta{};
        assert(sd_dart_preview_read(c->request, 0, &meta, nullptr, 0) == SD_DART_PREVIEW_READ_EMPTY);
        assert(meta.sequence == 1);
        colored(c, 8);
        before_read = [](uint64_t, std::atomic_flag& flag) {
            flag.clear();
        };
        assert(sd_dart_preview_read(c->request, 1, &meta, nullptr, 0) == SD_DART_PREVIEW_READ_EMPTY);
        assert(meta.sequence == 1 && meta.dropped == 1);
        before_read = nullptr;
        read_frame(c->request, meta, 9);
    };
    assert(run(ctx, options()) == SD_STATUS_OK);
}

template <bool contended>
void test_reuse_during_read() {
    const auto oldest = fill_slots()[0];
    before_read = [](uint64_t request, std::atomic_flag& flag) {
        before_read = nullptr;
        inspect_reuse = request;
        sd_ctx_t ctx;
        ctx.sampling = [](sd_ctx_t* c) { colored(c, 42); };
        const auto opt = options();
        replacement_id = opt.request_id;
        assert(run(ctx, opt) == SD_STATUS_OK);
        assert(!inspect_reuse);
        if constexpr (contended) assert(!flag.test_and_set());
    };
    sd_dart_preview_t meta{};
    assert(sd_dart_preview_read(oldest, 0, &meta, nullptr, 0) == SD_DART_PREVIEW_READ_EMPTY);
    assert(meta.sequence == 0 && meta.dropped == 0);
    if constexpr (contended) {
        before_read = [](uint64_t, std::atomic_flag& flag) {
            before_read = nullptr;
            flag.clear();
        };
    }
    read_frame(replacement_id, meta, 42);
}

std::atomic<int> ready{0};
std::atomic<bool> finish{false};
std::atomic<int> copies{0};

void test_concurrent(bool exit_while_reporting) {
    std::array<sd_ctx_t, 4> contexts;
    std::array<sd_dart_preview_opt_t, 4> opts;
    std::array<std::thread, 4> writers;
    sd_ctx_t fifth;
    for (size_t i = 0; i < contexts.size(); ++i) {
        opts[i] = options();
        contexts[i].sampling = [](sd_ctx_t* ctx) {
            ++ready;
            int color = ctx->model[0];
            while (!finish.load()) {
                colored(ctx, color);
                std::this_thread::yield();
            }
        };
        // The first character identifies the context's frames.
        contexts[i].model = i % 2 == 0 ? "SD 2.x" : "Flux";
        writers[i] = std::thread([&, i] { assert(run(contexts[i], opts[i]) == SD_STATUS_OK); });
        while (ready.load() != static_cast<int>(i + 1)) std::this_thread::yield();
        if (i == 0) {
            assert(run(fifth, opts[0]) == SD_STATUS_BUSY);
            auto overlap = options();
            sd_result_t* result = nullptr;
            assert(sd_dart_preview_run(&contexts[0], nullptr, &overlap, &result, false) == SD_STATUS_BUSY);
        }
    }
    assert(run(fifth, options()) == SD_STATUS_BUSY);
    std::thread reader([&] {
        std::array<sd_dart_preview_t, 4> meta{};
        while (!finish.load()) {
            for (size_t i = 0; i < contexts.size(); ++i) {
                uint8_t pixels[12];
                const auto status = sd_dart_preview_read(opts[i].request_id, meta[i].sequence,
                    &meta[i], pixels, sizeof(pixels));
                if (status != SD_DART_PREVIEW_READ_OK) continue;
                for (uint8_t pixel : pixels) assert(pixel == contexts[i].model[0]);
                ++copies;
            }
        }
    });
    while (copies.load() < 30) std::this_thread::yield();
    if (exit_while_reporting) std::exit(0);
    finish = true;
    reader.join();
    for (auto& writer : writers) writer.join();
}

}  // namespace

void sd_dart_preview_test_before_reuse(uint64_t request_id) {
    if (!inspect_reuse) return;
    assert(request_id == inspect_reuse);
    inspect_reuse = 0;
    sd_dart_preview_t meta{};
    assert(sd_dart_preview_read(request_id, 0, &meta, nullptr, 0) == SD_DART_PREVIEW_READ_EMPTY);
    assert(meta.sequence == 0 && meta.dropped == 0);
}

void sd_dart_preview_test_before_read_lock(uint64_t request_id, std::atomic_flag& flag) {
    if (before_read) before_read(request_id, flag);
}

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "supports") == 0) {
        sd_ctx_t ctx;
        ctx.model = argv[2];
        return sd_dart_ctx_supports_preview_v1(&ctx, SD_DART_PREVIEW_MODE_PROJ) ? 0 : 1;
    }
    if (argc == 2) {
        test_concurrent(true);
        return 0;
    }
    sd_ctx_t ctx;
    assert(sd_dart_ctx_supports_preview_v1(&ctx, SD_DART_PREVIEW_MODE_PROJ));
    ctx.model = "Qwen Image 2.1";
    assert(!sd_dart_ctx_supports_preview_v1(&ctx, SD_DART_PREVIEW_MODE_PROJ));
    assert(run(ctx, options()) == SD_STATUS_UNSUPPORTED);
    ctx.model = "Qwen Image Layered";
    assert(!sd_dart_ctx_supports_preview_v1(&ctx, SD_DART_PREVIEW_MODE_PROJ));
    ctx.image = false;
    ctx.model = "SD 2.x";
    assert(!sd_dart_ctx_supports_preview_v1(&ctx, SD_DART_PREVIEW_MODE_PROJ));
    test_options();
    test_slot_retention();
    test_claim_while_reading();
    test_contended_last_frame();
    test_reuse_during_read<false>();
    test_reuse_during_read<true>();
    test_latest();
    test_restore();
    test_stale_callback();
    test_concurrent(false);
}
