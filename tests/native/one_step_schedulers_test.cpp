#include "runtime/denoiser.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>

void ggml_abort(const char*, int, const char*, ...) {
    std::abort();
}

void log_printf(sd_log_level_t, const char*, int, const char*, ...) {
    std::abort();
}

bool near_max(float sigma, float sigma_max) {
    float low = sigma_max;
    float high = sigma_max;
    for (int i = 0; i < 4; ++i) {
        low = std::nextafter(low, 0.0f);
        high = std::nextafter(high, std::numeric_limits<float>::infinity());
    }
    return low <= sigma && sigma <= high;
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const std::string_view name = argv[1];
    KarrasScheduler karras;
    ExponentialScheduler exponential;
    GITSScheduler gits;
    SigmaScheduler* scheduler = nullptr;
    if (name == "karras") scheduler = &karras;
    if (name == "exponential") scheduler = &exponential;
    if (name == "gits") scheduler = &gits;
    if (!scheduler) return 2;

    const std::string_view mode = argv[2];
    const struct {
        float min;
        float max;
    } ranges[] = {{1e-7f, 1.0f}, {0.1f, 2.0f}, {0.0292f, 14.6146f}};
    if (mode == "one") {
        for (const auto& [sigma_min, sigma_max] : ranges) {
            const auto one = scheduler->get_sigmas(1, sigma_min, sigma_max, {});
            const auto two = scheduler->get_sigmas(2, sigma_min, sigma_max, {});
            if (one.size() != 2 || two.size() != 3) return 1;
            std::printf("%.*s max=%a one=[%a, %a] two_start=%a\n",
                        static_cast<int>(name.size()), name.data(), sigma_max, one[0], one[1], two[0]);
            if (!std::isfinite(one[0]) || one[1] != 0.0f) return 1;
            if (name != "gits" && !near_max(one[0], sigma_max)) return 1;
            if (name != "exponential" && one[0] != two[0]) return 1;
        }
        if (name == "gits" && !gits.get_sigmas(0, ranges[0].min, ranges[0].max, {}).empty()) return 1;
        return 0;
    }
    if (mode != "multi") return 2;

    for (const auto& [sigma_min, sigma_max] : ranges) {
        for (uint32_t steps = 2; steps <= 1000; ++steps) {
            const auto sigmas = scheduler->get_sigmas(steps, sigma_min, sigma_max, {});
            if (sigmas.size() != steps + 1 || sigmas.back() != 0.0f ||
                !std::all_of(sigmas.begin(), sigmas.end(), [](float sigma) { return std::isfinite(sigma); }))
                return 1;
            if (std::fwrite(sigmas.data(), sizeof(float), sigmas.size(), stdout) != sigmas.size()) return 1;
        }
    }
    return 0;
}
