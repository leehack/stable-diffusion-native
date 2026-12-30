#include "sd_dart_internal.h"
#include "sd_dart_wrapper.h"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cstring>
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
constexpr uint64_t kPieceFlops            = 128'000'000'000;
constexpr uint64_t kCutFlops              = 120'000'000'000;
constexpr uint64_t kRegularActivateFlops  = 1'000'000'000'000;
constexpr uint64_t kMaskedScoreLimit     = 1ull << 29;
// Score traffic dominates a full chunk on a T4 (stable-diffusion-native#112).
constexpr uint64_t kRegularScoreWeight = 256;

constexpr char kRegularScores[] = "sd_dart_attention_scores";
constexpr char kRegularSoftmax[] = "sd_dart_attention_softmax";
constexpr char kRegularValues[] = "sd_dart_attention_values";

enum Registration : int { kUnregistered, kRegistering, kRegistered };

// Never destroyed: upstream's threads can still evaluate graphs after exit()
// has run static destructors.
struct Split {
    std::atomic<uint64_t> threshold{kDefaultThreshold};
    std::atomic<uint64_t> cuts{0};
    std::atomic<int> registration{kUnregistered};
    std::atomic<uint64_t> piece{kPieceFlops};
    std::atomic<uint64_t> cut{kCutFlops};
    std::atomic<uint64_t> regular_activate{kRegularActivateFlops};
    std::atomic<uint64_t> masked_score_limit{kMaskedScoreLimit};
    std::atomic<bool> any_backend{false};
};
static_assert(std::is_trivially_destructible<Split>::value, "Split must outlive exit()");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "the callback must not take a lock");
Split split;

uint64_t elements(const ggml_tensor* tensor) {
    return static_cast<uint64_t>(tensor->ne[0]) * static_cast<uint64_t>(tensor->ne[1]) *
           static_cast<uint64_t>(tensor->ne[2]) * static_cast<uint64_t>(tensor->ne[3]);
}

// The work of a flash attention node, as ggml-vulkan counts it.
uint64_t flash_flops(const ggml_tensor* node) {
    if (node->op != GGML_OP_FLASH_ATTN_EXT) {
        return 0;
    }
    const ggml_tensor* q = node->src[0];
    const ggml_tensor* k = node->src[1];
    const ggml_tensor* v = node->src[2];
    return 2 * static_cast<uint64_t>(q->ne[1]) * static_cast<uint64_t>(q->ne[2]) *
           static_cast<uint64_t>(k->ne[0] + v->ne[0]) * static_cast<uint64_t>(k->ne[1]) *
           static_cast<uint64_t>(q->ne[3]);
}

uint64_t regular_score_work(const ggml_tensor* scores, uint64_t head_width) {
    const uint64_t weight = std::max(4 * head_width, kRegularScoreWeight);
    const uint64_t count  = elements(scores);
    return count <= UINT64_MAX / weight ? count * weight : UINT64_MAX;
}

uint64_t regular_attention_chunk_work(const ggml_tensor* node) {
    if (node->op != GGML_OP_MUL_MAT || std::strcmp(node->name, kRegularValues) != 0) {
        return 0;
    }
    return regular_score_work(node->src[1], node->src[0]->ne[1]);
}

// Vulkan's optimizer can move several score matmuls before the first softmax
// or value matmul. Charge each stage where it runs so those scores count too.
uint64_t regular_attention_work(const ggml_tensor* node) {
    if (node->op == GGML_OP_MUL_MAT && std::strcmp(node->name, kRegularScores) == 0) {
        return regular_score_work(node, node->src[0]->ne[0]) / 4;
    }
    if (node->op == GGML_OP_SOFT_MAX && std::strcmp(node->name, kRegularSoftmax) == 0) {
        // The in-place softmax views the score matmul through its scale and mask.
        return regular_score_work(node, node->view_src->src[0]->ne[0]) / 2;
    }
    return regular_attention_chunk_work(node) / 4;
}

// Upstream's graph evaluator computes the nodes up to and including the one
// for which `ask` returns true as one backend call, then calls again with
// `ask` false, which is where a cut is counted. Cutting after each heavy node
// bounds one command buffer. Keeps no state but its counters, as it runs on
// upstream's threads.
// `data` is null, or the attention work since the last cut of a graph
// that sd_dart_graph_eval_select() chose to bound.
bool split_graph(ggml_tensor* node, bool ask, void* data) {
    if (!ask) {
        split.cuts.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    auto* pending = static_cast<uint64_t*>(data);
    if (pending != nullptr) {
        *pending += flash_flops(node) + regular_attention_work(node);
        const uint64_t bound = split.cut.load(std::memory_order_relaxed);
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

uint64_t sd_dart_attention_piece_flops(bool vulkan) {
    return vulkan || split.any_backend.load() ? split.piece.load() : 0;
}

uint64_t sd_dart_masked_attention_score_limit(bool vulkan) {
    return vulkan || split.any_backend.load() ? split.masked_score_limit.load() : 0;
}

void sd_dart_mark_regular_attention(ggml_tensor* scores, ggml_tensor* probabilities,
                                    ggml_tensor* values, bool vulkan) {
    if ((!vulkan && !split.any_backend.load()) || split.cut.load() == 0) {
        return;
    }
    ggml_set_name(scores, kRegularScores);
    ggml_set_name(probabilities, kRegularSoftmax);
    ggml_set_name(values, kRegularValues);
}

void sd_dart_graph_eval_select(const ggml_cgraph* graph, bool vulkan, uint64_t* pending,
                               sd_graph_eval_callback_t* callback, void** data) {
    // Another owner's callback decides alone.
    if (*callback != nullptr && *callback != split_graph) {
        return;
    }
    const uint64_t bound = vulkan || split.any_backend.load() ? split.cut.load() : 0;
    if (bound != 0) {
        const uint64_t regular_activate = split.regular_activate.load();
        auto* nodes = const_cast<ggml_cgraph*>(graph);
        uint64_t flash_work = 0;
        uint64_t regular_total = 0;
        for (int i = 0; i < ggml_graph_n_nodes(nodes); ++i) {
            const auto* node = ggml_graph_node(nodes, i);
            flash_work += flash_flops(node);
            const uint64_t chunk = regular_attention_chunk_work(node);
            if (flash_work >= bound || chunk >= bound || chunk >= regular_activate - regular_total) {
                *pending  = 0;
                *callback = split_graph;
                *data     = pending;
                return;
            }
            regular_total += chunk;
        }
    }
    // The element rule alone, and only while it has a threshold: any callback
    // costs a graph its fusion.
    if (split.threshold.load() == 0) {
        *callback = nullptr;
    }
    *data = nullptr;
}

void sd_dart_flash_attention_set_bounds(uint64_t piece_flops, uint64_t cut_flops, bool any_backend,
                                        uint64_t regular_activate, uint64_t masked_score_limit) {
    split.piece.store(piece_flops);
    split.cut.store(cut_flops);
    split.regular_activate.store(regular_activate ? regular_activate : kRegularActivateFlops);
    split.masked_score_limit.store(masked_score_limit ? masked_score_limit : kMaskedScoreLimit);
    split.any_backend.store(any_backend);
}

void sd_dart_attention_test_use_defaults(bool any_backend) {
    sd_dart_flash_attention_set_bounds(kPieceFlops, kCutFlops, any_backend);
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
