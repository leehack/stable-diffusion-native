// Runs a graph ggml fuses into one extension kernel with and without a graph
// evaluation callback.
//
// Usage: graph_eval_callback_test devices
//        graph_eval_callback_test run|estimate <device>
//
// Prints `NOT_FUSED` and succeeds on a device with no kernel for the graph.

#include "core/compute_workspace.h"
#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/ggml_runner.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int64_t kDim = 128, kHeads = 4, kTokens = 16;

void require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "failed: %s\n", what);
        std::exit(1);
    }
}

struct Callback {
    int asked   = 0;
    int cuts    = 0;
    bool abort_ = false;
};

// Cuts between the nodes of the fused group.
bool cut_after_mul(ggml_tensor* node, bool ask, void* data) {
    auto& callback = *static_cast<Callback*>(data);
    if (ask) {
        ++callback.asked;
        return node->op == GGML_OP_MUL;
    }
    ++callback.cuts;
    return !callback.abort_;
}

struct Nodes {
    ggml_tensor* norm = nullptr;
    ggml_tensor* mul  = nullptr;
    ggml_tensor* out  = nullptr;
};

Nodes build(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* x, ggml_tensor* weight, ggml_tensor* pe) {
    GGMLRunnerContext runner_ctx;
    runner_ctx.ggml_ctx = ctx;
    runner_ctx.backend  = backend;
    Nodes nodes;
    nodes.norm = ggml_rms_norm(ctx, x, 1e-6f);
    nodes.mul  = ggml_mul(ctx, nodes.norm, weight);
    nodes.out  = ggml_ext_rope_apply(&runner_ctx, nodes.mul, pe, false);
    return nodes;
}

struct Runner : GGMLRunner {
    std::vector<float> x, weight, pe;
    // Whether the last graph left the fused intermediates without memory.
    bool fused = false;

    explicit Runner(ggml_backend_t backend)
        : GGMLRunner(backend), x(kDim * kHeads * kTokens), weight(kDim), pe(2 * 2 * (kDim / 2) * kTokens) {
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = std::sin(static_cast<float>(i));
        for (size_t i = 0; i < weight.size(); ++i)
            weight[i] = 1.f + static_cast<float>(i % 7) / 8.f;
        for (size_t i = 0; i < pe.size(); i += 4) {
            const float angle = static_cast<float>(i % 97) / 16.f;
            pe[i]             = std::cos(angle);
            pe[i + 1]         = -std::sin(angle);
            pe[i + 2]         = std::sin(angle);
            pe[i + 3]         = std::cos(angle);
        }
    }

    std::string get_desc() override { return "graph_eval_callback_test"; }

    std::vector<float> run() {
        Nodes nodes;
        auto graph = [&] {
            ggml_cgraph* gf = new_graph_custom(64);
            auto x_tensor   = ggml_new_tensor_4d(compute_ctx, GGML_TYPE_F32, kDim, kHeads, kTokens, 1);
            auto w_tensor   = ggml_new_tensor_1d(compute_ctx, GGML_TYPE_F32, kDim);
            auto pe_tensor  = ggml_new_tensor_4d(compute_ctx, GGML_TYPE_F32, 2, 2, kDim / 2, kTokens);
            set_backend_tensor_data(x_tensor, x.data());
            set_backend_tensor_data(w_tensor, weight.data());
            set_backend_tensor_data(pe_tensor, pe.data());
            nodes = build(compute_ctx, runtime_backend, x_tensor, w_tensor, pe_tensor);
            ggml_build_forward_expand(gf, nodes.out);
            return gf;
        };
        auto inspect = [&] {
            require((nodes.norm->data == nullptr) == (nodes.mul->data == nullptr), "half a fused group");
            fused = nodes.norm->data == nullptr;
            return true;
        };
        auto result = compute(graph, 2, false, false, inspect);
        if (!result.has_value())
            return {};
        return {result->data(), result->data() + result->numel()};
    }
};

bool close(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::fabs(a[i] - b[i]) > 1e-4f)
            return false;
    return true;
}

int run(ggml_backend_t backend) {
    Runner runner(backend);
    const auto plain = runner.run();
    require(!plain.empty(), "compute without a callback");
    if (!runner.fused) {
        std::puts("NOT_FUSED");
        return 0;
    }

    Callback callback;
    sd_set_backend_eval_callback(cut_after_mul, &callback);
    require(close(plain, runner.run()), "callback output");
    require(!runner.fused, "nodes fused under a callback");
    require(callback.cuts == 1, "cut inside the fused group");

    sd_set_backend_eval_callback(nullptr, nullptr);
    const int asked = callback.asked;
    require(close(plain, runner.run()), "output after removing the callback");
    require(runner.fused, "fusion not restored");
    require(callback.asked == asked, "removed callback still called");

    callback.abort_ = true;
    sd_set_backend_eval_callback(cut_after_mul, &callback);
    require(runner.run().empty(), "aborted compute succeeded");
    require(runner.last_compute_status() == GGML_STATUS_ABORTED, "abort status");
    sd_set_backend_eval_callback(nullptr, nullptr);
    require(close(plain, runner.run()), "output after an abort");
    require(runner.fused, "fusion not restored after an abort");

    callback.abort_ = false;
    sd_set_backend_eval_callback(cut_after_mul, &callback);
    require(close(plain, runner.run()), "callback output on a used scheduler");
    require(!runner.fused, "nodes fused under a callback on a used scheduler");

    Runner fresh(backend);
    require(close(plain, fresh.run()), "callback output on a new scheduler");
    require(!fresh.fused, "nodes fused under a callback on a new scheduler");
    sd_set_backend_eval_callback(nullptr, nullptr);
    std::puts("FUSED");
    return 0;
}

// The memory estimate has to plan the graph the way it will run.
int estimate(ggml_backend_t backend) {
    {
        Runner runner(backend);
        require(!runner.run().empty(), "compute without a callback");
        if (!runner.fused) {
            std::puts("NOT_FUSED");
            return 0;
        }
    }
    ggml_init_params params{16 * 1024 * 1024, nullptr, true};
    ggml_context* ctx = ggml_init(params);
    // Inputs already on the device place the graph there, as a model's weights
    // do, and stay out of the measured buffer, so the intermediates decide its size.
    ggml_context* weight_ctx = ggml_init(params);
    auto x                   = ggml_new_tensor_4d(weight_ctx, GGML_TYPE_F32, kDim, kHeads, kTokens, 1);
    auto weight              = ggml_new_tensor_1d(weight_ctx, GGML_TYPE_F32, kDim);
    ggml_backend_buffer_t weight_buffer = ggml_backend_alloc_ctx_tensors(weight_ctx, backend);
    require(weight_buffer != nullptr, "weight buffer");
    ggml_backend_buffer_set_usage(weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto pe           = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, kDim / 2, kTokens);
    ggml_set_input(pe);
    const Nodes nodes = build(ctx, backend, x, weight, pe);
    ggml_set_output(nodes.out);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, nodes.out);
    {
        sd::ComputeWorkspace workspace(backend);
        const auto external = [&](const ggml_tensor* tensor) -> ggml_backend_t {
            return tensor == x || tensor == weight ? backend : nullptr;
        };
        const auto assign = [](ggml_backend_sched_t, ggml_cgraph*) {};
        auto measure        = [&] {
            const auto measured = workspace.measure(gf, external, assign, true, true, {});
            require(!measured.buffers.empty(), "measure");
            return measured;
        };
        const auto plain = measure();
        Callback callback;
        sd_set_backend_eval_callback(cut_after_mul, &callback);
        const auto unfused = measure();
        std::printf("ESTIMATE %zu %zu\n", plain.buffers[0].bytes, unfused.buffers[0].bytes);
        require(unfused.buffers[0].bytes > plain.buffers[0].bytes, "estimate ignored the callback");
        // Each callback state has its own cached estimate.
        sd_set_backend_eval_callback(nullptr, nullptr);
        require(measure().buffers[0].bytes == plain.buffers[0].bytes, "estimate after removing the callback");
        sd_set_backend_eval_callback(cut_after_mul, &callback);
        require(workspace.prepare(unfused), "prepare");
        require(workspace.allocate(gf, unfused, assign) == sd::AllocStatus::Success, "allocate");
        require(nodes.norm->data != nullptr, "nodes fused under a callback");
        require(workspace.bytes(backend) <= unfused.buffers[0].bytes, "allocation above the estimate");
        require(workspace.segment_end(), "segment end");
        sd_set_backend_eval_callback(nullptr, nullptr);
        std::puts("FUSED");
    }
    ggml_backend_buffer_free(weight_buffer);
    ggml_free(weight_ctx);
    ggml_free(ctx);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    ggml_backend_load_all();
    if (argc == 2 && std::strcmp(argv[1], "devices") == 0) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i)
            std::puts(ggml_backend_dev_name(ggml_backend_dev_get(i)));
        return 0;
    }
    if (argc != 3 || (std::strcmp(argv[1], "run") != 0 && std::strcmp(argv[1], "estimate") != 0)) {
        std::fprintf(stderr, "usage: %s devices | run|estimate <device>\n", argv[0]);
        return 2;
    }
    ggml_backend_t backend = std::strcmp(argv[2], "CPU") == 0 ? sd_backend_cpu_init()
                                                              : ggml_backend_init_by_name(argv[2], nullptr);
    require(backend != nullptr, "backend");
    sd_ggml_register_extensions(backend);
    const int status = std::strcmp(argv[1], "run") == 0 ? run(backend) : estimate(backend);
    ggml_backend_free(backend);
    return status;
}
