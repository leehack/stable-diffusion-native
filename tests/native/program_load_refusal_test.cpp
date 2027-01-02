// What a program run reports after a refused load. Links
// src/sd_dart_program_files.cpp against stand-ins for upstream's loader.
#include "sd_dart_internal.h"

#include <cstdio>
#include <cstdlib>

#include "core/util.h"
#include "dgl/models/component_sources.h"
#include "model_io/gguf_io.h"
#include "model_loader.h"

#define CHECK(condition)                                        \
    do {                                                        \
        if (!(condition)) {                                     \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
            std::exit(1);                                       \
        }                                                       \
    } while (0)

ModelLoader::ModelLoader() {}
ModelLoader::Dependencies ModelLoader::dependencies(bool) const { return {}; }
bool ModelLoader::read_file_stamp(const std::string&, FileStamp&, bool) { return false; }
std::string ModelLoader::file_path(FileId) const { std::abort(); }
bool is_gguf_file(const std::string&) { std::abort(); }
void log_printf(sd_log_level_t, const char*, int, const char*, ...) { std::abort(); }
bool starts_with(const std::string& str, const std::string& start) { return str.rfind(start, 0) == 0; }
bool ends_with(const std::string& str, const std::string& end) {
    return str.size() >= end.size() && str.compare(str.size() - end.size(), end.size(), end) == 0;
}
extern "C" bool ggml_is_quantized(ggml_type) { return false; }
namespace sd::dgl::models {
bool init_component_loader(ModelLoader&, const ModelLoadParams&, ModelComponent, SDVersion&, const WeightSources&,
                           FamilyProbeCache*) {
    return false;
}
}  // namespace sd::dgl::models

int main() {
    ModelLoader empty;
    {
        const SdDartCheckedLoads loads;
        CHECK(!sd_dart_check_loaded_weights(empty, false).empty());
        CHECK(!loads.refusal().empty());
    }
    // The next run on this thread has refused nothing, so its failures keep
    // their own status.
    const SdDartCheckedLoads loads;
    CHECK(loads.refusal().empty());
}
