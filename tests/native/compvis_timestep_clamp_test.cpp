#include "runtime/denoiser.hpp"

#include <cstdio>
#include <cstdlib>
#include <string_view>

void ggml_abort(const char*, int, const char*, ...) {
    std::abort();
}

void log_printf(sd_log_level_t, const char*, int, const char*, ...) {
    std::abort();
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;

    constexpr float last = TIMESTEPS - 1;
    const struct {
        std::string_view name;
        float timestep;
        float sigma;
    } cases[] = {
        {"below", -2e-5f, 1.0f},
        {"zero", 0.0f, 1.0f},
        {"last", last, 2.0f},
        {"above", std::nextafter(last, std::numeric_limits<float>::infinity()), 2.0f},
    };

    CompVisDenoiser denoiser{};
    denoiser.log_sigmas[1]             = std::log(3.0f);
    denoiser.log_sigmas[TIMESTEPS - 1] = std::log(2.0f);
    for (const auto& test : cases) {
        if (test.name != argv[1]) continue;
        const float sigma = denoiser.t_to_sigma(test.timestep);
        if (std::abs(sigma - test.sigma) <= 1e-6f) return 0;
        std::fprintf(stderr, "t=%.9g: expected sigma %g, got %g\n",
                     test.timestep, test.sigma, sigma);
        return 1;
    }
    return 2;
}
