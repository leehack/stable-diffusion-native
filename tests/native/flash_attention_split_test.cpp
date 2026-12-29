// Checks the bound on flash attention work: queries attended in pieces, cuts by
// the work since the last one, and graphs that keep no callback.
//
// Usage: flash_attention_split_test devices
//        flash_attention_split_test <device>
//
// Prints `OK fused|unfused cuts` on success, where the first word says whether
// the device has a fusion kernel to keep, or `UNSUPPORTED` for a device without
// flash attention, which the runtime never gives such a node.

#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_runner.h"
#include "sd_dart_internal.h"
#include "sd_dart_wrapper.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int64_t kDim = 128, kHeads = 2, kKeys = 32;
// The work of one query row: 2 * heads * (key + value width) * keys.
constexpr uint64_t kRow   = 2 * kHeads * kDim * kKeys;
constexpr uint64_t kNever = UINT64_MAX;

void require(bool condition, const std::string& what) {
    if (!condition) {
        std::fprintf(stderr, "failed: %s\n", what.c_str());
        std::exit(1);
    }
}

struct Built {
    int nodes = 0;
    // Query rows of each flash attention node, in graph order.
    std::vector<int64_t> pieces;
    std::vector<uint64_t> work;
    // Whether RMS norm, multiply and RoPE ran as one kernel.
    bool fused = false;
    std::vector<float> output;
    uint64_t cuts = 0;
};

std::vector<float> pattern(size_t size, float step) {
    std::vector<float> values(size);
    for (size_t i = 0; i < size; ++i)
        values[i] = std::sin(step * static_cast<float>(i));
    return values;
}

struct Runner : GGMLRunner {
    explicit Runner(ggml_backend_t backend)
        : GGMLRunner(backend) {
        set_attention_type(SDAttentionType::FLASH);
    }

    std::string get_desc() override { return "flash_attention_split_test"; }

    // A fusible group feeds the queries, so fusion shows on the same graph.
    Built run(int64_t queries, bool masked = false, bool flash = true) {
        set_attention_type(flash ? SDAttentionType::FLASH : SDAttentionType::DEFAULT);
        const auto x      = pattern(kDim * queries, 0.37f);
        const auto weight = pattern(kDim, 1.1f);
        const auto k      = pattern(kDim * kKeys, 0.71f);
        const auto v      = pattern(kDim * kKeys, 0.53f);
        const auto mask   = std::vector<float>(kKeys * queries, 0.f);
        std::vector<float> pe(2 * 2 * (kDim / 2) * queries);
        for (size_t i = 0; i < pe.size(); i += 4) {
            pe[i] = pe[i + 3] = std::cos(static_cast<float>(i % 97) / 16.f);
            pe[i + 2]         = std::sin(static_cast<float>(i % 97) / 16.f);
            pe[i + 1]         = -pe[i + 2];
        }
        Built built;
        ggml_tensor* norm = nullptr;
        auto graph        = [&] {
            // Far fewer nodes than one-row pieces need.
            ggml_cgraph* gf = new_graph_custom(64);
            auto input      = [&](const std::vector<float>& data, int64_t a, int64_t b, int64_t c, int64_t d) {
                auto tensor = ggml_new_tensor_4d(compute_ctx, GGML_TYPE_F32, a, b, c, d);
                set_backend_tensor_data(tensor, data.data());
                return tensor;
            };
            auto runner_ctx = get_context(gf);
            norm            = ggml_rms_norm(compute_ctx, input(x, kDim, 1, queries, 1), 1e-6f);
            auto mul        = ggml_mul(compute_ctx, norm, input(weight, kDim, 1, 1, 1));
            auto rope       = ggml_ext_rope_apply(&runner_ctx, mul, input(pe, 2, 2, kDim / 2, queries), false);
            auto q          = ggml_reshape_3d(compute_ctx, rope, kDim, queries, 1);
            auto out        = ggml_ext_attention_ext(&runner_ctx, q, input(k, kDim, kKeys, 1, 1), input(v, kDim, kKeys, 1, 1), kHeads,
                                              masked ? input(mask, kKeys, queries, 1, 1) : nullptr, false,
                                              runner_ctx.attn_type);
            ggml_build_forward_expand(gf, out);
            built.nodes = ggml_graph_n_nodes(gf);
            built.pieces.clear();
            built.work.clear();
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor* node = ggml_graph_node(gf, i);
                if (node->op != GGML_OP_FLASH_ATTN_EXT)
                    continue;
                built.pieces.push_back(node->src[0]->ne[1]);
                built.work.push_back(node->src[0]->ne[1] * kRow);
            }
            return gf;
        };
        auto inspect = [&] {
            built.fused = norm->data == nullptr;
            return true;
        };
        const uint64_t cuts = sd_dart_graph_split_cuts();
        auto result         = compute(graph, 2, false, false, inspect);
        require(result.has_value(), "compute");
        built.output = {result->data(), result->data() + result->numel()};
        built.cuts   = sd_dart_graph_split_cuts() - cuts;
        return built;
    }
};

// Within F16 rounding: a GPU may run a node of one row with another kernel.
bool close(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::fabs(a[i] - b[i]) > 1e-3f)
            return false;
    return true;
}

std::string list(const std::vector<int64_t>& values) {
    std::string text;
    for (auto value : values)
        text += " " + std::to_string(value);
    return text;
}

// `rows` of `queries` fit in the bound; `pieces` are the nodes that must result.
void check_pieces(Runner& runner, int64_t queries, uint64_t bound, const std::vector<int64_t>& pieces) {
    const std::string name = std::to_string(queries) + " queries, bound " + std::to_string(bound);
    sd_dart_flash_attention_set_bounds(0, 0, true);
    const Built whole = runner.run(queries);
    require(whole.pieces == std::vector<int64_t>{queries}, name + ": unsplit pieces" + list(whole.pieces));
    sd_dart_flash_attention_set_bounds(bound, 0, true);
    const Built split = runner.run(queries);
    require(split.pieces == pieces, name + ": pieces" + list(split.pieces));
    for (auto work : split.work)
        require(work <= bound || work == kRow, name + ": a piece above the bound");
    require(close(whole.output, split.output), name + ": split output differs");
    if (pieces.size() == 1)
        require(split.nodes == whole.nodes, name + ": nodes added without a split");
}

bool supports_flash_attention(ggml_backend_t backend) {
    ggml_context* ctx = ggml_init({ggml_tensor_overhead() * 8, nullptr, true});
    require(ctx != nullptr, "context");
    auto q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kDim / kHeads, 200, kHeads, 1);
    auto kv = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kDim / kHeads, kKeys, kHeads, 1);
    const bool supported = ggml_backend_supports_op(backend, ggml_flash_attn_ext(ctx, q, kv, kv, nullptr, 1.f, 0.f, 0.f));
    ggml_free(ctx);
    return supported;
}

int check(ggml_backend_t backend) {
    if (!supports_flash_attention(backend)) {
        std::puts("UNSUPPORTED");
        return 0;
    }
    Runner runner(backend);
    // Whole multiples of 64 rows, then an uneven remainder.
    check_pieces(runner, 200, 64 * kRow, {64, 64, 64, 8});
    check_pieces(runner, 200, 100 * kRow, {64, 64, 64, 8});
    check_pieces(runner, 200, 200 * kRow, {200});
    check_pieces(runner, 200, 150 * kRow, {128, 72});
    // A bound below 64 rows, and below one row.
    check_pieces(runner, 90, 40 * kRow, {40, 40, 10});
    check_pieces(runner, 90, kRow - 1, std::vector<int64_t>(90, 1));
    check_pieces(runner, 1, kRow - 1, {1});

    sd_dart_flash_attention_set_bounds(64 * kRow, 0, true);
    require(runner.run(200, true).pieces == std::vector<int64_t>{200}, "masked attention was split");
    require(runner.run(200, false, false).pieces.empty(), "flash off built flash attention");

    const bool vulkan = sd_backend_is(backend, "Vulkan");
    sd_dart_flash_attention_set_bounds(0, 0, true);
    const Built plain        = runner.run(200);
    const Built plain_masked = runner.run(200, true);
    const Built flash_off    = runner.run(200, false, false);

    // Under the bound, or not counted: no callback, the same nodes and fusion.
    auto kept = [&](const Built& built, const Built& reference, const char* what) {
        require(built.nodes == reference.nodes, std::string(what) + ": nodes changed");
        require(built.fused == plain.fused, std::string(what) + ": fusion lost");
        require(built.cuts == 0, std::string(what) + ": cut");
        require(close(built.output, reference.output), std::string(what) + ": output differs");
    };
    sd_dart_flash_attention_set_bounds(200 * kRow, 200 * kRow + 1, true);
    kept(runner.run(200), plain, "small graph");
    sd_dart_flash_attention_set_bounds(64 * kRow, 1, true);
    kept(runner.run(200, false, false), flash_off, "flash off");
    sd_dart_flash_attention_set_bounds(kNever, 1, true);
    kept(runner.run(200, true), plain_masked, "masked");
    if (!vulkan) {
        // The shipped bounds leave every other backend alone, however small.
        sd_dart_flash_attention_set_bounds(1, 1, false);
        kept(runner.run(200), plain, "another backend");
    }

    // Pieces of 64, 64, 64 and 8 rows, cut once the work since the last cut
    // reaches the bound. A callback ends the fusion.
    const struct {
        uint64_t cut, cuts;
    } expected[] = {{1, 4}, {64 * kRow, 3}, {64 * kRow + 1, 2}, {100 * kRow, 1}, {200 * kRow, 1}};
    for (const auto& entry : expected) {
        sd_dart_flash_attention_set_bounds(64 * kRow, entry.cut, true);
        const Built built      = runner.run(200);
        const std::string name = "cut bound " + std::to_string(entry.cut);
        require(built.cuts == entry.cuts, name + ": " + std::to_string(built.cuts) + " cuts");
        require(!built.fused, name + ": fused under a callback");
        require(close(plain.output, built.output), name + ": output differs");
        require(runner.run(200).cuts == entry.cuts, name + ": work carried between graphs");
    }
    if (vulkan) {
        sd_dart_flash_attention_set_bounds(64 * kRow, 64 * kRow, false);
        require(runner.run(200).cuts == 3, "Vulkan was not cut without the override");
    }

    // A registered element rule with a threshold of 0 cuts nothing and costs no
    // graph its fusion.
    sd_dart_flash_attention_set_bounds(200 * kRow, 200 * kRow + 1, true);
    sd_dart_graph_split_set_threshold(1);
    sd_dart_graph_split_install();
    require(runner.run(200).cuts > 4, "element rule did not cut");
    sd_dart_graph_split_set_threshold(0);
    kept(runner.run(200), plain, "element rule off");

    std::printf("OK %s\n", plain.fused ? "fused" : "unfused");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    ggml_backend_load_all();
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s devices | <device>\n", argv[0]);
        return 2;
    }
    if (std::strcmp(argv[1], "devices") == 0) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i)
            std::puts(ggml_backend_dev_name(ggml_backend_dev_get(i)));
        return 0;
    }
    ggml_backend_t backend = std::strcmp(argv[1], "CPU") == 0 ? sd_backend_cpu_init()
                                                              : ggml_backend_init_by_name(argv[1], nullptr);
    require(backend != nullptr, "backend");
    sd_ggml_register_extensions(backend);
    const int status = check(backend);
    ggml_backend_free(backend);
    return status;
}
