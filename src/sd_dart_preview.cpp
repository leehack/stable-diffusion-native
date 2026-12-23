#include "sd_dart_internal.h"
#include "sd_dart_wrapper.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <thread>
#include <type_traits>

#ifdef SD_DART_PREVIEW_TEST
void sd_dart_preview_test_before_reuse(uint64_t request_id);
void sd_dart_preview_test_before_read_lock(uint64_t request_id, std::atomic_flag& flag);
#endif

namespace {

constexpr size_t kSlots = 4;
constexpr uint64_t kChannels = 3;

struct Slot {
    std::atomic_flag copying = ATOMIC_FLAG_INIT;
    std::atomic<bool> active{false};
    std::atomic<uint64_t> dropped{0};
    const sd_ctx_t* context = nullptr;
    std::atomic<uint64_t> request_id{0};
    std::atomic<uint64_t> released{0};
    std::atomic<uint64_t> latest{0};
    uint32_t max_bytes = 0;
    uint64_t last_read = 0;
    sd_dart_preview_t frame{};
    uint8_t pixels[SD_DART_PREVIEW_MAX_BYTES]{};
};

struct PreviewStore {
    std::atomic_flag claiming = ATOMIC_FLAG_INIT;
    std::atomic<uint64_t> last_id{0};
    std::atomic<uint64_t> release_order{0};
    Slot slots[kSlots];
};

static_assert(std::is_trivially_destructible<PreviewStore>::value, "Previews must outlive exit()");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "Preview recording must not wait");
static_assert(sizeof(uintptr_t) >= sizeof(uint64_t), "Preview token must fit in userdata");
PreviewStore store;

struct TryLock {
    explicit TryLock(std::atomic_flag& flag) : flag(flag), acquired(!flag.test_and_set()) {}
    ~TryLock() { if (acquired) flag.clear(); }
    TryLock(const TryLock&) = delete;
    TryLock& operator=(const TryLock&) = delete;
    std::atomic_flag& flag;
    const bool acquired;
};

Slot* claim_slot(const sd_ctx_t* ctx, const sd_dart_preview_opt_t& opt) {
    for (int attempt = 0; attempt < 64; ++attempt) {
        TryLock claim(store.claiming);
        if (!claim.acquired) {
            std::this_thread::yield();
            continue;
        }
        for (const auto& slot : store.slots) {
            if ((slot.active.load() && slot.context == ctx) || slot.request_id == opt.request_id) {
                return nullptr;
            }
        }
        struct Candidate {
            uint64_t released;
            bool available;
        };
        std::array<Candidate, kSlots> candidates{};
        for (size_t i = 0; i < kSlots; ++i) {
            const auto& slot = store.slots[i];
            if (!slot.active.load()) candidates[i] = {slot.released.load(), true};
        }
        for (size_t probe = 0; probe < kSlots; ++probe) {
            size_t candidate = kSlots;
            uint64_t earliest = 0;
            for (size_t i = 0; i < kSlots; ++i) {
                if (!candidates[i].available) continue;
                const auto released = candidates[i].released;
                if (candidate == kSlots || released < earliest) {
                    candidate = i;
                    earliest = released;
                }
            }
            if (candidate == kSlots) break;
            candidates[candidate].available = false;
            auto& slot = store.slots[candidate];
            TryLock copy(slot.copying);
            if (!copy.acquired) continue;
            // Invalidate before reinitializing the atomic poll metadata.
#ifdef SD_DART_PREVIEW_TEST
            const auto previous_request = slot.request_id.load();
#endif
            slot.request_id.store(0);
#ifdef SD_DART_PREVIEW_TEST
            sd_dart_preview_test_before_reuse(previous_request);
#endif
            slot.context = ctx;
            slot.max_bytes = opt.max_bytes == 0 ? SD_DART_PREVIEW_MAX_BYTES :
                std::min(opt.max_bytes, static_cast<uint32_t>(SD_DART_PREVIEW_MAX_BYTES));
            slot.last_read = 0;
            slot.frame = {};
            slot.dropped.store(0);
            slot.latest.store(0);
            slot.request_id.store(opt.request_id);
            slot.active.store(true);
            return &slot;
        }
        return nullptr;
    }
    return nullptr;
}

struct SamplingRoute {
    Slot* slot;
    bool record_progress;
};

// Upstream invokes the sampling callback synchronously on the generating
// thread. Matching the registration token also makes a failed clear harmless
// to the store, even when that slot is reused.
thread_local SamplingRoute route{};

void record_preview(const sd_generation_progress_t* progress, void* data) {
    Slot* const slot = route.slot;
    if (!slot || slot->request_id != reinterpret_cast<uintptr_t>(data) ||
        std::strcmp(progress->stage, "sampling") != 0 || !progress->stage_data) {
        return;
    }
    if (route.record_progress) sd_dart_progress_record_sampling(progress, nullptr);
    const auto& sampling = *static_cast<const sd_sampling_progress_t*>(progress->stage_data);
    const auto& images = sampling.denoised;
    if (images.frame_count == 0) return;
    const auto* tensor = images.frame_count == 1 && images.frames ? images.frames[0] : nullptr;
    if (!tensor || sd_tensor_type(tensor) != SD_TENSOR_U8 || sd_tensor_rank(tensor) != 3 ||
        sd_tensor_dim(tensor, 0) != kChannels) {
        ++slot->dropped;
        return;
    }
    const auto width = sd_tensor_dim(tensor, 1);
    const auto height = sd_tensor_dim(tensor, 2);
    const auto bytes = sd_tensor_byte_size(tensor);
    const auto* pixels = sd_tensor_data(tensor);
    if (!pixels || width <= 0 || height <= 0 || bytes > slot->max_bytes ||
        static_cast<uint64_t>(width) > bytes / kChannels ||
        static_cast<uint64_t>(height) > bytes / (kChannels * width) ||
        kChannels * width * height != bytes) {
        ++slot->dropped;
        return;
    }

    TryLock copy(slot->copying);
    if (!copy.acquired) {
        ++slot->dropped;
        return;
    }
    if (slot->frame.sequence > slot->last_read) ++slot->dropped;
    std::memcpy(slot->pixels, pixels, bytes);
    slot->frame = {slot->frame.sequence + 1, 0,
                   static_cast<int32_t>(progress->completed), static_cast<int32_t>(progress->total),
                   sampling.sample_pass, static_cast<uint32_t>(width), static_cast<uint32_t>(height),
                   kChannels, bytes};
    slot->latest.store(slot->frame.sequence);
}

struct PreviewScope {
    Slot& slot;
    const SamplingRoute previous = route;
    PreviewScope(Slot& slot, bool progress) : slot(slot) { route = {&slot, progress}; }
    ~PreviewScope() {
        route = previous;
        slot.released.store(++store.release_order);
        slot.active.store(false);
    }
    PreviewScope(const PreviewScope&) = delete;
    PreviewScope& operator=(const PreviewScope&) = delete;
};

sd_status_t report_error(sd_status_t status) {
    if (status != SD_STATUS_OK) {
        const char* message = sd_get_last_error();
        if (message && *message) sd_dart_log_load_rejected(message);
    }
    return status;
}

// RGB-producing entries of upstream src/dgl/ops/preview.cpp, restricted to
// single-frame image sampling on a downscaled latent grid. Qwen Image Layered samples several layers
// together. The test compares this list to the upstream branches and
// their model definitions, including the alpha-projection branch.
constexpr const char* kRgbModels[] = {
    "Anima", "Boogu Image", "Chroma", "Ernie Image", "Fibo-2.0",
    "Flex.2", "Flux", "Flux Control", "Flux Fill", "Flux.2", "Flux.2 klein",
    "Flux.3 Image Klein", "Ideogram 4", "Ideogram 4.6", "Instruct-Pix2Pix",
    "Krea2", "LLaDA-Image", "Lens", "Longcat-Image", "MOSS-Image",
    "Ming-Image", "MiniMax-H3-Image", "Nucleus-Image", "Ovis Image",
    "P-H3-Image", "Qwen Image", "SD 1.x", "SD 1.x Inpaint", "SD 1.x Tiny UNet",
    "SD 2.x", "SD 2.x Inpaint", "SD 2.x Tiny UNet", "SD3.x", "SDXL", "SDXL (SSD1B)",
    "SDXL (Vega)", "SDXL Inpaint", "SDXL Instruct-Pix2Pix", "SDXS (09)", "SDXS (512-DS)",
    "SeFi-Image", "Z-Image",
};

}  // namespace

uint64_t sd_dart_preview_next_id(void) {
    return ++store.last_id;
}

bool sd_dart_ctx_supports_preview_v1(const sd_ctx_t* ctx, int32_t mode) {
    if (!ctx || mode != SD_DART_PREVIEW_MODE_PROJ || !sd_ctx_supports_image_generation(ctx))
        return false;
    const char* name = sd_get_model_version_name(ctx);
    for (const char* model : kRgbModels) {
        if (std::strcmp(name, model) == 0) return true;
    }
    return false;
}

sd_status_t sd_dart_preview_run(sd_ctx_t* ctx, const sd_img_gen_opt_t* options,
                                const sd_dart_preview_opt_t* preview, sd_result_t** out,
                                bool progress_enabled) {
    if (!preview || preview->request_id == 0 || preview->mode != SD_DART_PREVIEW_MODE_PROJ ||
        preview->interval < 1) {
        sd_dart_log_load_rejected("Projection previews require a nonzero request id, projection mode, and a positive interval.");
        return SD_STATUS_INVALID_ARGUMENT;
    }
    if (!sd_dart_ctx_supports_preview_v1(ctx, preview->mode)) {
        sd_dart_log_load_rejected("This model does not support RGB projection previews for image generation.");
        return SD_STATUS_UNSUPPORTED;
    }

    Slot* const slot = claim_slot(ctx, *preview);
    if (!slot) {
        sd_dart_log_load_rejected("No preview slot is available for this context and request id.");
        return SD_STATUS_BUSY;
    }
    PreviewScope scope(*slot, progress_enabled);
    const sd_progress_options_t progress{!progress_enabled, {"proj", preview->interval, true, false}};
    auto status = sd_dart_preview_register(ctx, record_preview,
        reinterpret_cast<void*>(static_cast<uintptr_t>(preview->request_id)), &progress);
    if (status != SD_STATUS_OK) return report_error(status);

    status = report_error(sd_generate_image(ctx, options, out));
    if (sd_dart_preview_register(ctx, nullptr, nullptr, nullptr) != SD_STATUS_OK) {
        sd_dart_log_load_rejected("Could not restore the context's progress callback after sampling previews.");
    }
    return status;
}

int32_t sd_dart_preview_read(uint64_t request_id, uint64_t after_sequence,
                             sd_dart_preview_t* preview_out, uint8_t* pixels_out,
                             size_t pixels_capacity) {
    if (!preview_out || (!pixels_out && pixels_capacity != 0)) return SD_DART_PREVIEW_READ_INVALID;
    *preview_out = {};
    if (request_id == 0) return SD_DART_PREVIEW_READ_EMPTY;

    for (auto& slot : store.slots) {
        if (slot.request_id != request_id) continue;
#ifdef SD_DART_PREVIEW_TEST
        sd_dart_preview_test_before_read_lock(request_id, slot.copying);
#endif
        TryLock copy(slot.copying);
        if (!copy.acquired) {
            const auto sequence = slot.latest.load();
            const auto dropped = slot.dropped.load();
            if (slot.request_id == request_id) {
                preview_out->sequence = sequence;
                preview_out->dropped = dropped;
            }
            return SD_DART_PREVIEW_READ_EMPTY;
        }
        if (slot.request_id != request_id) continue;
        *preview_out = slot.frame;
        preview_out->dropped = slot.dropped.load();
        if (slot.frame.sequence <= after_sequence) return SD_DART_PREVIEW_READ_EMPTY;
        if (pixels_capacity < slot.frame.byte_size) return SD_DART_PREVIEW_READ_TOO_SMALL;
        std::memcpy(pixels_out, slot.pixels, slot.frame.byte_size);
        slot.last_read = slot.frame.sequence;
        return SD_DART_PREVIEW_READ_OK;
    }
    return SD_DART_PREVIEW_READ_EMPTY;
}
