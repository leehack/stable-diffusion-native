#include "sd_dart_internal.h"
#include "sd_dart_wrapper.h"

#include "ggml.h"

#include <atomic>
#include <thread>
#include <type_traits>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

// Set by the top-level CMakeLists.txt: whether Metal is compiled in.
#ifndef SD_DART_METAL
#define SD_DART_METAL 0
#endif

namespace {

// 2^26 elements: on an iPhone 16 Pro the VAE decode then runs in command
// buffers well under the GPU watchdog's limit (llamadart#1047).
#if SD_DART_METAL && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
constexpr uint64_t kDefaultThreshold = 1ull << 26;
#else
constexpr uint64_t kDefaultThreshold = 0;
#endif

// On an RTX 2080 a 128 GFLOP flash attention node with about as much work
// already pending stays far below the 2 s Windows watchdog (llamadart#3457).
constexpr uint64_t kFlashPieceFlops = 128'000'000'000;
constexpr uint64_t kFlashCutFlops   = 120'000'000'000;

enum Registration : int { kUnregistered, kRegistering, kRegistered };

// Never destroyed: upstream's threads can still evaluate graphs after exit()
// has run static destructors.
struct Split {
    std::atomic<uint64_t> threshold{kDefaultThreshold};
    std::atomic<uint64_t> cuts{0};
    std::atomic<int> registration{kUnregistered};
    std::atomic<uint64_t> flash_piece{kFlashPieceFlops};
    std::atomic<uint64_t> flash_cut{kFlashCutFlops};
    std::atomic<bool> flash_any_backend{false};
};
static_assert(std::is_trivially_destructible<Split>::value, "Split must outlive exit()");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "the callback must not take a lock");
Split split;

uint64_t elements(const ggml_tensor* tensor) {
    return static_cast<uint64_t>(tensor->ne[0]) * static_cast<uint64_t>(tensor->ne[1]) *
           static_cast<uint64_t>(tensor->ne[2]) * static_cast<uint64_t>(tensor->ne[3]);
}

// The work of an unmasked flash attention node, as ggml-vulkan counts it.
// Masked attention is neither split nor counted.
uint64_t flash_flops(const ggml_tensor* node) {
    if (node->op != GGML_OP_FLASH_ATTN_EXT || node->src[3] != nullptr) {
        return 0;
    }
    const ggml_tensor* q = node->src[0];
    const ggml_tensor* k = node->src[1];
    const ggml_tensor* v = node->src[2];
    return 2 * static_cast<uint64_t>(q->ne[1]) * static_cast<uint64_t>(q->ne[2]) *
           static_cast<uint64_t>(k->ne[0] + v->ne[0]) * static_cast<uint64_t>(k->ne[1]) *
           static_cast<uint64_t>(q->ne[3]);
}

// Upstream's graph evaluator computes the nodes up to and including the one
// for which `ask` returns true as one backend call, then calls again with
// `ask` false, which is where a cut is counted. Cutting after each heavy node
// bounds one command buffer. Keeps no state but its counters, as it runs on
// upstream's threads.
// `data` is null, or the flash attention work since the last cut of a graph
// that sd_dart_graph_eval_select() chose to bound.
bool split_graph(ggml_tensor* node, bool ask, void* data) {
    if (!ask) {
        split.cuts.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    auto* pending = static_cast<uint64_t*>(data);
    if (pending != nullptr) {
        *pending += flash_flops(node);
        const uint64_t bound = split.flash_cut.load(std::memory_order_relaxed);
        if (bound != 0 && *pending >= bound) {
            *pending = 0;
            return true;
        }
    }
    const uint64_t threshold = split.threshold.load(std::memory_order_relaxed);
    if (threshold == 0) {
        return false;
    }
    uint64_t cost = elements(node);
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (node->src[i] != nullptr) {
            cost += elements(node->src[i]);
        }
    }
    if (cost < threshold) {
        return false;
    }
    if (pending != nullptr) {
        *pending = 0;
    }
    return true;
}

}  // namespace

void sd_dart_graph_split_install() {
    if (split.threshold.load() == 0) {
        return;
    }
    // Upstream keeps its callback in an unsynchronized global, so it is
    // written once rather than on every call.
    int expected = kUnregistered;
    if (split.registration.compare_exchange_strong(expected, kRegistering)) {
        sd_set_backend_eval_callback(split_graph, nullptr);
        split.registration.store(kRegistered);
        return;
    }
    while (split.registration.load() != kRegistered) {
        std::this_thread::yield();
    }
}

uint64_t sd_dart_flash_attention_piece_flops(bool vulkan) {
    return vulkan || split.flash_any_backend.load() ? split.flash_piece.load() : 0;
}

void sd_dart_graph_eval_select(const ggml_cgraph* graph, bool vulkan, uint64_t* pending,
                               sd_graph_eval_callback_t* callback, void** data) {
    // Another owner's callback decides alone.
    if (*callback != nullptr && *callback != split_graph) {
        return;
    }
    const uint64_t bound = vulkan || split.flash_any_backend.load() ? split.flash_cut.load() : 0;
    if (bound != 0) {
        auto* nodes  = const_cast<ggml_cgraph*>(graph);
        uint64_t work = 0;
        for (int i = 0; i < ggml_graph_n_nodes(nodes) && work < bound; ++i) {
            work += flash_flops(ggml_graph_node(nodes, i));
        }
        if (work >= bound) {
            *pending  = 0;
            *callback = split_graph;
            *data     = pending;
            return;
        }
    }
    // The element rule alone, and only while it has a threshold: any callback
    // costs a graph its fusion.
    if (split.threshold.load() == 0) {
        *callback = nullptr;
    }
    *data = nullptr;
}

void sd_dart_flash_attention_set_bounds(uint64_t piece_flops, uint64_t cut_flops, bool any_backend) {
    split.flash_piece.store(piece_flops);
    split.flash_cut.store(cut_flops);
    split.flash_any_backend.store(any_backend);
}

void sd_dart_graph_split_set_threshold(uint64_t elements) {
    split.threshold.store(elements);
}

uint64_t sd_dart_graph_split_threshold(void) {
    return split.threshold.load();
}

uint64_t sd_dart_graph_split_cuts(void) {
    return split.cuts.load();
}
