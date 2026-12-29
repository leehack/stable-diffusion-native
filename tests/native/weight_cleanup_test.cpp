// Frees a WeightTransfer whose staged upload is waited for on a lost device.
// No public call reaches that wait on a driver whose weights already sit in
// Vulkan host memory. Run under tests/native/device_lost_layer.cpp.

#include "ggml.h"
#include "sd_dart_wrapper.h"
#include "weights/weight_transfer.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(condition)                                                                        \
    do {                                                                                        \
        if (!(condition)) {                                                                     \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #condition); \
            std::_Exit(1);                                                                      \
        }                                                                                       \
    } while (0)

int main() {
    sd_dart_log_enable();
    ggml_backend_reg_t vulkan = ggml_backend_reg_by_name("Vulkan");
    CHECK(vulkan != nullptr && ggml_backend_reg_dev_count(vulkan) > 0);
    ggml_backend_t backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(vulkan, 0), nullptr);
    CHECK(backend != nullptr);

    ggml_context* context = ggml_init({2 * ggml_tensor_overhead(), nullptr, true});
    ggml_tensor* source = ggml_new_tensor_1d(context, GGML_TYPE_F32, 1024);
    ggml_tensor* destination = ggml_new_tensor_1d(context, GGML_TYPE_F32, 1024);
    alignas(64) float values[1024] = {};
    source->data             = values;
    ggml_backend_buffer_t host = ggml_backend_cpu_buffer_from_ptr(values, sizeof(values));
    source->buffer = host;
    ggml_backend_buffer_t device = ggml_backend_alloc_buffer(backend, ggml_nbytes(destination));
    CHECK(host != nullptr && device != nullptr);
    CHECK(ggml_backend_tensor_alloc(device, destination, ggml_backend_buffer_get_base(device)) == GGML_STATUS_SUCCESS);

    {
        sd::weights::WeightTransfer transfers;
        sd::weights::PendingTransfer pending;
        pending.queue = transfers.queue_for(backend);
        CHECK(pending.queue != nullptr);
        transfers.submit(pending, {{source, nullptr, destination}});
        CHECK(pending.event != nullptr);
        CHECK(setenv("SD_TEST_DEVICE_LOST", "fence:1", 1) == 0);
    }
    CHECK(std::getenv("SD_TEST_DEVICE_LOST_HIT") != nullptr);
    CHECK(sd_dart_gpu_device_lost());

    ggml_backend_buffer_free(device);
    ggml_backend_buffer_free(host);
    ggml_backend_free(backend);
    ggml_free(context);
    return 0;
}
