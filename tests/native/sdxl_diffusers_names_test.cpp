#include "name_conversion.h"

#include <cstdlib>
#include <iostream>

// The text encoder fixtures never consult the model registry.
const ModelTraits* find_model_traits(SDVersion) {
    std::abort();
}

int main() {
    const struct {
        const char* name;
        SDVersion version;
    } families[] = {
        {"SD1", VERSION_SD1},
        {"SD2", VERSION_SD2},
        {"SDXL", VERSION_SDXL},
        {"SDXL inpaint", VERSION_SDXL_INPAINT},
        {"SDXL pix2pix", VERSION_SDXL_PIX2PIX},
        {"SDXL SSD1B", VERSION_SDXL_SSD1B},
        {"SDXL Vega", VERSION_SDXL_VEGA},
    };
    for (const auto& family : families) {
        for (const char* prefix : {"text_encoder.", "te.1.", "te.2.", "text_encoder.2."}) {
            const auto input = std::string(prefix) + "text_model.encoder.layers.0.weight";
            std::cout << family.name << '\t' << prefix << '\t'
                      << convert_tensor_name(input, family.version) << '\n';
        }
    }
}
