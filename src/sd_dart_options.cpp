#include "sd_dart_internal.h"

#include "api/options.h"

bool sd_dart_options_are_cpu_only(const sd_opt_t* options, bool upscaler) {
    try {
        sd::OptConfig config;
        return sd::api::resolve(options, upscaler ? sd::api::Upscaler : sd::api::Context, config) == SD_STATUS_OK &&
               sd_dart_backend_is_explicit_cpu(config.context.backend, config.context.params_backend);
    } catch (...) {
        return false;
    }
}
