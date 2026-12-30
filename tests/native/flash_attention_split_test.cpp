// Exercises query pieces and submission cuts with the runtime backends.

#include "core/compute_workspace.h"
#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_runner.h"
#include "model/diffusion/unet.hpp"
#include "model/vae/auto_encoder_kl.hpp"
#include "sd_dart_internal.h"
#include "sd_dart_wrapper.h"

#include "ggml-alloc.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

constexpr int64_t kDim = 128, kHeads = 2, kKeys = 32;
// The work of one query row: 2 * heads * (key + value width) * keys.
constexpr uint64_t kRow   = 2 * kHeads * kDim * kKeys;

void require(bool condition, const std::string& what) {
    if (!condition) {
        std::fprintf(stderr, "failed: %s\n", what.c_str());
        std::exit(1);
    }
}

struct Built {
    int nodes = 0;
    // Query rows and arithmetic work per attention piece.
    std::vector<int64_t> pieces;
    std::vector<uint64_t> work;
    // Whether RMS norm, multiply and RoPE ran as one kernel.
    bool fused = false;
    bool used_flash = false;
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
    Built run(int64_t queries, int64_t mask_rows = 0, bool flash = true,
              int64_t dim = kDim, int64_t heads = kHeads, int64_t keys = kKeys,
              bool interleave = false) {
        set_attention_type(flash ? SDAttentionType::FLASH : SDAttentionType::DEFAULT);
        const auto x      = pattern(dim * queries, 0.37f);
        const auto weight = pattern(dim, 1.1f);
        const auto k      = pattern(dim * keys, 0.71f);
        const auto v      = pattern(dim * keys, 0.53f);
        auto mask         = pattern(keys * mask_rows, 0.143f);
        for (size_t i = 0; i < mask.size(); ++i) {
            if ((i % keys + i / keys * 3) % 7 == 0) {
                mask[i] = -100.f;
            }
        }
        std::vector<float> pe(2 * 2 * (dim / 2) * queries);
        for (size_t i = 0; i < pe.size(); i += 4) {
            pe[i] = pe[i + 3] = std::cos(static_cast<float>(i % 97) / 16.f);
            pe[i + 2]         = std::sin(static_cast<float>(i % 97) / 16.f);
            pe[i + 1]         = -pe[i + 2];
        }
        Built built;
        ggml_tensor* norm = nullptr;
        auto graph        = [&] {
            ggml_cgraph* gf = new_graph_custom(flash ? 64 : 8192);
            auto input      = [&](const std::vector<float>& data, int64_t a, int64_t b, int64_t c, int64_t d) {
                auto tensor = ggml_new_tensor_4d(compute_ctx, GGML_TYPE_F32, a, b, c, d);
                set_backend_tensor_data(tensor, data.data());
                return tensor;
            };
            auto runner_ctx = get_context(gf);
            norm            = ggml_rms_norm(compute_ctx, input(x, dim, 1, queries, 1), 1e-6f);
            auto mul        = ggml_mul(compute_ctx, norm, input(weight, dim, 1, 1, 1));
            auto rope       = ggml_ext_rope_apply(&runner_ctx, mul, input(pe, 2, 2, dim / 2, queries), false);
            auto q          = ggml_reshape_3d(compute_ctx, rope, dim, queries, 1);
            auto out        = ggml_ext_attention_ext(&runner_ctx, q, input(k, dim, keys, 1, 1), input(v, dim, keys, 1, 1),
                                                      heads, mask_rows ? input(mask, keys, mask_rows, 1, 1) : nullptr,
                                                      false, runner_ctx.attn_type);
            ggml_build_forward_expand(gf, out);
            built.nodes = ggml_graph_n_nodes(gf);
            built.pieces.clear();
            built.work.clear();
            built.used_flash = false;
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor* node = ggml_graph_node(gf, i);
                if (node->op == GGML_OP_FLASH_ATTN_EXT || node->op == GGML_OP_SOFT_MAX) {
                    const bool flash_node = node->op == GGML_OP_FLASH_ATTN_EXT;
                    built.used_flash |= flash_node;
                    const auto rows = flash_node ? node->src[0]->ne[1] : node->ne[1];
                    built.pieces.push_back(rows);
                    built.work.push_back(4 * uint64_t(dim) * keys * rows);
                }
            }
            if (interleave) {
                std::vector<ggml_tensor*> scores;
                std::vector<ggml_tensor*> probabilities;
                for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                    auto* node = ggml_graph_node(gf, i);
                    if (node->op == GGML_OP_SOFT_MAX) {
                        scores.push_back(node->view_src);
                        probabilities.push_back(node);
                    }
                }
                auto* projection = ggml_mul_mat(compute_ctx, q, q);
                auto* plain = ggml_new_graph_custom(compute_ctx, 64, false);
                ggml_build_forward_expand(plain, projection);
                uint64_t pending = 0;
                sd_graph_eval_callback_t callback = nullptr;
                void* data = nullptr;
                sd_dart_graph_eval_select(plain, false, &pending, &callback, &data);
                require(!callback, "non-attention projection installed a callback");

                sd_dart_graph_eval_select(gf, false, &pending, &callback, &data);
                require(callback && data, "interleaved regular graph has no callback");
                require(scores.size() == 5, "interleaved regular pieces");
                require(!callback(projection, true, data) && pending == 0, "projection counted as attention");
                // The Vulkan optimizer can advance independent score matmuls.
                // Four full scores must reach the bound before any softmax.
                for (size_t i = 0; i < 4; ++i) {
                    require(callback(scores[i], true, data) == (i == 3), "interleaved score cut " + std::to_string(i));
                }
                require(!callback(probabilities.front(), true, data) && pending > 0, "softmax work omitted");
            }
            return gf;
        };
        auto inspect = [&] {
            built.fused = norm->data == nullptr;
            return true;
        };
        const uint64_t cuts = sd_dart_graph_split_cuts();
        auto result         = compute(graph, 2, false, false, inspect);
        runner_end();
        require(result.has_value(), "compute");
        built.output = {result->data(), result->data() + result->numel()};
        built.cuts   = sd_dart_graph_split_cuts() - cuts;
        return built;
    }
};

// Within F16 rounding: a GPU may run a node of one row with another kernel.
bool close(const std::vector<float>& a, const std::vector<float>& b, float epsilon = 1e-3f) {
    if (a.empty() || a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!(std::fabs(a[i] - b[i]) <= epsilon))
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

int check_flash(ggml_backend_t backend) {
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

    const bool vulkan = sd_backend_is(backend, "Vulkan");
    sd_dart_flash_attention_set_bounds(0, 0, true);
    const Built plain = runner.run(200);

    // Under the bound, or not counted: no callback, the same nodes and fusion.
    auto kept = [&](const Built& built, const Built& reference, const char* what) {
        require(built.nodes == reference.nodes, std::string(what) + ": nodes changed");
        require(built.fused == plain.fused, std::string(what) + ": fusion lost");
        require(built.cuts == 0, std::string(what) + ": cut");
        require(close(built.output, reference.output), std::string(what) + ": output differs");
    };
    sd_dart_flash_attention_set_bounds(200 * kRow, 200 * kRow + 1, true);
    kept(runner.run(200), plain, "small graph");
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

int check_masked_flash(ggml_backend_t backend, int64_t mask_rows) {
    if (!supports_flash_attention(backend)) {
        std::puts("UNSUPPORTED");
        return 0;
    }
    Runner runner(backend);
    sd_dart_flash_attention_set_bounds(0, 0, true);
    const Built whole = runner.run(200, mask_rows);
    require(whole.used_flash && whole.pieces == std::vector<int64_t>{200}, "unsplit masked flash");
    sd_dart_flash_attention_set_bounds(64 * kRow, 64 * kRow, true);
    const Built split = runner.run(200, mask_rows);
    require(split.used_flash && split.pieces == (std::vector<int64_t>{64, 64, 64, 8}),
            "masked flash pieces" + list(split.pieces));
    require(split.cuts == 3, "masked flash cuts: " + std::to_string(split.cuts));
    require(close(whole.output, split.output), "masked flash output differs");
    if (!sd_backend_is(backend, "Vulkan")) {
        sd_dart_flash_attention_set_bounds(1, 1, false);
        const Built untouched = runner.run(200, mask_rows);
        require(untouched.pieces == whole.pieces && untouched.nodes == whole.nodes && untouched.cuts == 0 &&
                    untouched.fused == whole.fused && untouched.output == whole.output,
                "non-Vulkan masked flash changed");
    }
    std::printf("OK %s\n", whole.fused ? "fused" : "unfused");
    return 0;
}

bool supports_regular_attention(ggml_backend_t backend) {
    auto* ctx = ggml_init({ggml_tensor_overhead() * 8, nullptr, true});
    require(ctx != nullptr, "context");
    auto* q = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 640);
    auto* v = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 640, 512);
    auto* norm = ggml_rms_norm(ctx, q, 1e-6f);
    auto* scores = ggml_mul_mat(ctx, q, norm);
    auto* probabilities = ggml_soft_max_inplace(ctx, scores);
    auto* values = ggml_mul_mat(ctx, v, probabilities);
    bool supported = true;
    for (const auto* node : {norm, scores, probabilities, values}) {
        supported &= ggml_backend_supports_op(backend, node);
    }
    ggml_free(ctx);
    return supported;
}

int check_regular(ggml_backend_t backend) {
    if (!supports_regular_attention(backend)) {
        std::puts("UNSUPPORTED");
        return 0;
    }

    constexpr int64_t heads = 4;
    constexpr uint64_t score_row = kKeys * heads * 256;
    constexpr uint64_t small_score_cap = 64 * kKeys * heads;
    Runner runner(backend);
    const bool vulkan = sd_backend_is(backend, "Vulkan");
    const bool cpu = sd_backend_is(backend, "CPU");
    const float tolerance = cpu ? 1e-5f : 1e-3f;
    for (const int64_t mask_rows : {0, 1, 200}) {
        const auto name = "regular mask rows " + std::to_string(mask_rows);
        sd_dart_flash_attention_set_bounds(0, 0, false);
        const Built whole = runner.run(200, mask_rows, false, kDim, heads);
        require(!whole.used_flash && whole.pieces == std::vector<int64_t>{200}, name + ": reference shape");

        const uint64_t cut = (mask_rows ? 64 : 200) * score_row;
        sd_dart_flash_attention_set_bounds(1, cut, true, 0, small_score_cap);
        const Built split = runner.run(200, mask_rows, false, kDim, heads);
        const auto pieces = mask_rows ? std::vector<int64_t>{64, 64, 64, 8} : std::vector<int64_t>{200};
        require(split.pieces == pieces, name + ": pieces" + list(split.pieces));
        require(split.cuts > 0 && !split.fused, name + ": score work did not cut");
        if (cpu) {
            require(split.cuts == (mask_rows ? 3 : 1), name + ": unexpected cuts");
        }
        require(close(whole.output, split.output, tolerance), name + ": split output differs");

        const uint64_t small_graph_cut = (mask_rows ? 100 : 201) * score_row;
        sd_dart_flash_attention_set_bounds(1, small_graph_cut, true, 0, small_score_cap);
        const Built small = runner.run(200, mask_rows, false, kDim, heads);
        require(small.cuts == 0 && small.fused == whole.fused, name + ": small regular graph lost fusion");

        if (mask_rows != 0) {
            sd_dart_flash_attention_set_bounds(1, small_graph_cut, true, 200 * score_row, small_score_cap);
            const Built total = runner.run(200, mask_rows, false, kDim, heads);
            require(total.cuts > 0 && !total.fused, name + ": regular graph total did not activate cutting");
        }

        if (!vulkan) {
            sd_dart_flash_attention_set_bounds(1, 1, false, 0, small_score_cap);
            const Built untouched = runner.run(200, mask_rows, false, kDim, heads);
            require(untouched.pieces == whole.pieces && untouched.nodes == whole.nodes && untouched.cuts == 0 &&
                        untouched.fused == whole.fused && untouched.output == whole.output,
                    name + ": non-Vulkan graph changed");
        }
    }

    constexpr int64_t vae_width = 512, vae_rows = 640;
    constexpr uint64_t vae_cut = 128 * 4 * vae_width * vae_rows;
    sd_dart_flash_attention_set_bounds(0, 0, false);
    const Built vae_whole = runner.run(vae_rows, 0, false, vae_width, 1, vae_rows);
    sd_dart_flash_attention_set_bounds(1, vae_cut, true);
    const Built vae_cut_only = runner.run(vae_rows, 0, false, vae_width, 1, vae_rows);
    require(vae_cut_only.nodes == vae_whole.nodes && vae_cut_only.pieces == vae_whole.pieces, "VAE graph changed");
    require(vae_cut_only.cuts == 3, "VAE arithmetic work did not cut at each stage");
    require(close(vae_whole.output, vae_cut_only.output, tolerance), "VAE output differs");

    if (cpu) {
        sd_dart_flash_attention_set_bounds(1, 64 * score_row, true, 0, small_score_cap);
        runner.run(264, 1, false, kDim, heads, kKeys, true);
    }
    sd_dart_flash_attention_set_bounds(0, 0, false);
    std::printf("OK %s\n", runner.run(200, 0, false).fused ? "fused" : "unfused");
    return 0;
}

int check_defaults(ggml_backend_t backend) {
    sd_dart_attention_test_use_defaults(true);
    auto* ctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    require(ctx != nullptr, "context");
    auto check = [&](int64_t queries, int64_t keys, int64_t dim, int64_t heads, int64_t mask_rows,
                     SDAttentionType type, int repeats, const std::vector<int64_t>& pieces, int expected_cuts) {
        auto* graph = ggml_new_graph_custom(ctx, 4096, false);
        GGMLRunnerContext runner_ctx{};
        runner_ctx.backend = backend;
        runner_ctx.ggml_ctx = ctx;
        for (int i = 0; i < repeats; ++i) {
            auto* q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, queries, 1);
            auto* k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, keys, 1);
            auto* v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, keys, 1);
            auto* mask = mask_rows ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, keys, mask_rows) : nullptr;
            auto* out = ggml_ext_attention_ext(&runner_ctx, q, k, v, heads, mask, false, type);
            ggml_build_forward_expand(graph, out);
        }

        uint64_t pending = 0;
        sd_graph_eval_callback_t callback = nullptr;
        void* data = nullptr;
        sd_dart_graph_eval_select(graph, false, &pending, &callback, &data);
        const std::string name = "default bounds, " + std::to_string(queries) + " queries, " + std::to_string(repeats) + " blocks";
        require((callback != nullptr) == (expected_cuts != 0), name + ": activation");
        std::vector<int64_t> rows;
        int cuts = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto* node = ggml_graph_node(graph, i);
            if (type == SDAttentionType::FLASH && node->op == GGML_OP_FLASH_ATTN_EXT) {
                rows.push_back(node->src[0]->ne[1]);
            }
            if (type == SDAttentionType::DEFAULT && node->op == GGML_OP_SOFT_MAX) {
                rows.push_back(node->ne[1]);
            }
            cuts += callback && callback(node, true, data);
        }
        std::vector<int64_t> expected;
        for (int i = 0; i < repeats; ++i) {
            expected.insert(expected.end(), pieces.begin(), pieces.end());
        }
        require(rows == expected, name + ": unexpected query pieces");
        require(cuts == expected_cuts, name + ": unexpected cuts " + std::to_string(cuts));
    };

    check(32768, 32768, 128, 2, 0, SDAttentionType::FLASH, 1, {7616, 7616, 7616, 7616, 2304}, 4);
    check(4097, 32768, 128, 4, 1, SDAttentionType::DEFAULT, 1, {4096, 1}, 1);
    check(4097, 32768, 128, 4, 4097, SDAttentionType::DEFAULT, 1, {4096, 1}, 1);
    check(7569, 7569, 512, 1, 0, SDAttentionType::DEFAULT, 1, {7569}, 0);
    check(7744, 7744, 512, 1, 0, SDAttentionType::DEFAULT, 1, {7744}, 1);
    check(4096, 4096, 640, 10, 0, SDAttentionType::DEFAULT, 23, {4096}, 0);
    check(4096, 4096, 640, 10, 0, SDAttentionType::DEFAULT, 24, {4096}, 8);
    ggml_free(ctx);
    return 0;
}

template <typename Model>
struct PlanningModel : Model {
    using Model::Model;

    template <typename Build>
    std::pair<int, std::vector<size_t>> measure(ggml_backend_t backend, bool expect_callback, const Build& build) {
        this->reset_compute_ctx();
        auto* graph = this->get_compute_graph(build);
        uint64_t work = 0;
        void* data = nullptr;
        sd_graph_eval_callback_t callback = nullptr;
        sd_dart_graph_eval_select(graph, sd_backend_is(backend, "Vulkan"), &work, &callback, &data);
        require((callback != nullptr) == expect_callback, "model compute callback");
        std::unordered_set<const ggml_tensor*> weights;
        for (auto* weight = ggml_get_first_tensor(this->params_ctx); weight != nullptr;
             weight = ggml_get_next_tensor(this->params_ctx, weight)) {
            weights.insert(weight);
        }
        const auto external = [&](const ggml_tensor* tensor) {
            return weights.count(tensor) != 0 ? backend : nullptr;
        };
        sd::ComputeWorkspace workspace(backend);
        const auto measurement = workspace.measure(graph, external, [](ggml_backend_sched_t, ggml_cgraph*) {},
                                                   false, false, {});
        std::vector<size_t> bytes;
        for (const auto& buffer : measurement.buffers) {
            bytes.push_back(buffer.bytes);
        }
        require(!bytes.empty() && bytes.front() != 0, "model compute estimate");
        if (sd_backend_is(backend, "Vulkan")) {
            // Plan the full graph on Vulkan buffers even when lavapipe would put
            // multi-GiB tensors on CPU due to its storage buffer range.
            char external_weight = 0;
            for (auto* weight = ggml_get_first_tensor(this->params_ctx); weight != nullptr;
                 weight = ggml_get_next_tensor(this->params_ctx, weight)) {
                weight->data = &external_weight;
            }
            auto* allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            size_t device_bytes = 0;
            ggml_gallocr_reserve_n_size(allocator, graph, nullptr, nullptr, &device_bytes);
            ggml_gallocr_free(allocator);
            require(device_bytes != 0, "Vulkan allocator estimate");
            bytes.push_back(device_bytes);
            for (auto* weight = ggml_get_first_tensor(this->params_ctx); weight != nullptr;
                 weight = ggml_get_next_tensor(this->params_ctx, weight)) {
                weight->data = nullptr;
            }
        }
        return {ggml_graph_n_nodes(graph), bytes};
    }
};

int check_planning(ggml_backend_t backend) {
    const auto block_bytes = ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
    std::printf("%s allocator block bytes: %zu\n", ggml_backend_name(backend), block_bytes);
    auto compare = [&](const char* model, int size, auto& runner, const auto& build) {
        sd_dart_flash_attention_set_bounds(0, 0, false);
        const auto base = runner.measure(backend, false, build);
        sd_dart_attention_test_use_defaults(!sd_backend_is(backend, "Vulkan"));
        const auto head = runner.measure(backend, true, build);
        const std::string name = std::string(model) + " " + std::to_string(size);
        std::printf("%s: nodes %d -> %d\n", name.c_str(), base.first, head.first);
        require(head.first <= base.first, name + ": compute plan grew");
        require(head.second.size() == base.second.size(), name + ": compute backends changed");
        for (size_t i = 0; i < base.second.size(); ++i) {
            const bool device_only = sd_backend_is(backend, "Vulkan") && i + 1 == base.second.size();
            std::printf("  %s %zu bytes: %zu -> %zu\n", device_only ? "Vulkan-only" : "scheduler buffer",
                        i, base.second[i], head.second[i]);
            require(head.second[i] <= base.second[i], name + ": compute buffer grew");
        }
    };

    PlanningModel<AutoEncoderKL> vae(backend, {}, "vae", true);
    for (const int size : {1024, 1280, 1536, 2048, 2656}) {
        const sd::Tensor<float> latent({size / 8, size / 8, 4, 1});
        compare("VAE", size, vae, [&] { return vae.build_graph(latent, true); });
    }

    PlanningModel<UNetModelRunner> unet(backend, {}, "unet");
    const sd::Tensor<float> latent({192, 192, 4, 1}), time({1}), context({768, 77, 1});
    compare("SD1 UNet", 1536, unet, [&] { return unet.build_graph(latent, time, context); });
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    ggml_backend_load_all();
    if (argc != 3 && !(argc == 2 && std::strcmp(argv[1], "devices") == 0)) {
        std::fprintf(stderr, "usage: %s devices | <device> <probe>\n", argv[0]);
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
    const std::string probe = argv[2];
    int status;
    if (probe == "plan") {
        status = check_planning(backend);
    } else if (probe == "defaults") {
        status = check_defaults(backend);
    } else if (probe == "regular") {
        status = check_regular(backend);
    } else if (probe == "flash") {
        status = check_flash(backend);
    } else {
        require(probe == "broadcast" || probe == "per-query", "unknown probe " + probe);
        status = check_masked_flash(backend, probe == "broadcast" ? 1 : 200);
    }
    ggml_backend_free(backend);
    return status;
}
