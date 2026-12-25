#include <cstdio>
#include <filesystem>
#include <string>

#include "model_loader.h"

int main(int argc, char** argv) {
    if (argc != 3 && argc != 5) {
        return 2;
    }

    const std::string family = argv[2];
    const auto expected = family == "sd1" ? VERSION_SD1 : family == "sd2" ? VERSION_SD2 : VERSION_SDXL;
    ModelLoader loader;
    if (!loader.init_from_file(argv[1])) {
        std::fputs("Could not load the Diffusers fixture\n", stderr);
        return 1;
    }
    const auto actual = loader.get_sd_version();
    if (actual != expected) {
        std::fprintf(stderr, "Expected %s family (%d), detected %d\n", argv[2], expected, actual);
        return 1;
    }

    if (argc == 5) {
        const auto dependencies = loader.dependencies();
        bool changed;
        if (!ModelLoader::dependencies_changed(dependencies, changed) || changed) {
            std::fputs("Dependencies changed before the canonical file appeared\n", stderr);
            return 1;
        }
        std::filesystem::copy_file(argv[3], argv[4]);
        if (!ModelLoader::dependencies_changed(dependencies, changed) || !changed) {
            std::fprintf(stderr, "Did not detect the new canonical dependency: %s\n", argv[4]);
            return 1;
        }
    }
    return 0;
}
