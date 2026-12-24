#include "sd_dart_wrapper.h"
#include "sd_dart_internal.h"

#include <atomic>
#include <cstring>
#include <thread>
#include <type_traits>

#ifdef SD_DART_UPSCALER_PROGRESS_TEST
void sd_dart_upscaler_progress_before_recheck_for_test();
#endif

namespace {

// A power of two. Report n lives in reports[n % kSlots] until report
// n + kSlots replaces it.
constexpr uint64_t kSlots = 4096;
// Report n is safe to copy while the newest report is at most n + kKept - 1:
// the reporter starts on report n + kSlots only after publishing the one
// before it.
constexpr uint64_t kKept = kSlots - 1;
// How often one read starts over because the reporter overtook it.
constexpr int kRestarts = 4;

struct Report {
    std::atomic<uint64_t> upscaler_id{0};
    std::atomic<int32_t> completed{0};
    std::atomic<int32_t> total{0};
};

struct Recorder {
    // The newest report whose slot is completely written.
    std::atomic<uint64_t> sequence{0};
    Report reports[kSlots];
    std::atomic_flag writing = ATOMIC_FLAG_INIT;
};

// Never destroyed: a thread can still report progress after exit() has run
// static destructors.
static_assert(std::is_trivially_destructible<Recorder>::value, "Recorder must outlive exit()");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "reading must not take a lock");
Recorder recorder;

}  // namespace

void sd_dart_upscaler_progress_record(const sd_generation_progress_t* progress, void* data) {
    if (std::strcmp(progress->stage, "tiling") != 0) {
        return;
    }
    const auto id = reinterpret_cast<uintptr_t>(data);
    // Readers never wait on this flag.
    while (recorder.writing.test_and_set()) {
        std::this_thread::yield();
    }
    const uint64_t next = recorder.sequence.load() + 1;
    Report& report      = recorder.reports[next % kSlots];
    report.upscaler_id.store(id);
    report.completed.store(static_cast<int32_t>(progress->completed));
    report.total.store(static_cast<int32_t>(progress->total));
    recorder.sequence.store(next);
    recorder.writing.clear();
}

size_t sd_dart_upscaler_progress_read_v1(uint64_t after,
                             sd_dart_upscaler_progress_t* reports,
                             size_t capacity,
                             uint64_t* latest) {
    if (reports == nullptr) capacity = 0;
    uint64_t newest = recorder.sequence.load();
    uint64_t next   = after + 1;
    size_t count    = 0;
    int restarts    = 0;
    while (after < newest && count < capacity && next <= newest && restarts < kRestarts) {
        if (count == 0) {
            const uint64_t oldest = newest < kKept ? 1 : newest - kKept + 1;
            if (next < oldest) {
                next = oldest;
            }
        }
        sd_dart_upscaler_progress_t& copy = reports[count];
        const Report& report     = recorder.reports[next % kSlots];
        copy.sequence            = next;
        copy.upscaler_id         = report.upscaler_id.load();
        copy.completed           = report.completed.load();
        copy.total               = report.total.load();
#ifdef SD_DART_UPSCALER_PROGRESS_TEST
        sd_dart_upscaler_progress_before_recheck_for_test();
#endif
        newest                   = recorder.sequence.load();
        if (newest - next >= kKept) {
            // The slot may have been rewritten during the copy. Reports
            // already copied stay; a read that has none starts over.
            if (count > 0) {
                break;
            }
            restarts++;
            continue;
        }
        count++;
        next++;
    }
    if (latest != nullptr) {
        *latest = newest;
    }
    return count;
}
