#include "model_io/gguf_reader_ext.h"

#include <cstdio>
#include <cstdlib>
#include <new>

// The probe's own files are under 1 KiB, so only a count taken from the file
// without a check can ask for more than this.
constexpr size_t kAllocationLimit = 1024 * 1024;
static size_t refused_bytes = 0;

void* operator new(size_t size) {
    if (size > kAllocationLimit) {
        refused_bytes = size;
        throw std::bad_alloc();
    }
    if (void* memory = std::malloc(size)) return memory;
    throw std::bad_alloc();
}
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, size_t) noexcept { std::free(memory); }

void log_printf(sd_log_level_t level, const char*, int, const char* format, ...) {
    if (level != SD_LOG_ERROR) return;
    va_list args;
    va_start(args, format);
    std::vprintf(format, args);
    va_end(args);
    std::printf("\n");
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    GGUFReader reader;
    try {
        if (!reader.load(argv[1])) return 1;
    } catch (const std::exception& error) {
        std::printf("escaped: %s, refused allocation of %zu bytes\n", error.what(), refused_bytes);
        return 3;
    }
    for (const auto& tensor : reader.tensors()) {
        std::printf("%s type=%d offset=%zu shape=", tensor.name.c_str(),
                    static_cast<int>(tensor.type), tensor.offset);
        for (int64_t size : tensor.shape) std::printf("%lld,", static_cast<long long>(size));
        std::printf("\n");
    }
    std::printf("data=%zu wide=%d\n", reader.data_offset(), reader.has_tensors_beyond_ggml_limits());
}
