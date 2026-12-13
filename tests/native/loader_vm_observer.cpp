#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <pthread.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>

static bool from_library(void* caller) {
    Dl_info info;
    return dladdr(caller, &info) != 0 && info.dli_fname != nullptr &&
           std::strstr(info.dli_fname, "libstable-diffusion") != nullptr;
}

// Test-only dyld interposition. An unrelated allocation can reuse a freed
// address before the region query runs. Tag scratch and serialize tagged
// allocations with the release check so the query tracks the original mapping.
struct ScratchMapping {
    vm_address_t address;
    vm_size_t size;
};
static constexpr int scratch_tag = VM_MEMORY_APPLICATION_SPECIFIC_1;
static ScratchMapping mappings[2048];
static std::mutex mapping_mutex;
static size_t allocations = 0, releases = 0, unmapped = 0;
static bool forced_address_reuse = false;

static kern_return_t observed_vm_allocate(vm_map_t task, vm_address_t* address,
                                          vm_size_t size, int flags) {
    if (pthread_main_np() != 0 || !from_library(__builtin_return_address(0))) {
        return vm_allocate(task, address, size, flags);
    }

    std::lock_guard<std::mutex> lock(mapping_mutex);
    VM_SET_FLAGS_ALIAS(flags, scratch_tag);
    const auto result = vm_allocate(task, address, size, flags);
    if (result == KERN_SUCCESS) {
        if (allocations >= sizeof(mappings) / sizeof(mappings[0])) std::abort();
        mappings[allocations++] = {*address, size};
    }
    return result;
}

static bool scratch_unmapped(vm_map_t task, mach_vm_address_t address, mach_vm_size_t size) {
    const auto end = address + size;
    while (address < end) {
        mach_vm_address_t region = address;
        mach_vm_size_t region_size = 0;
        vm_region_extended_info_data_t info;
        mach_msg_type_number_t count = VM_REGION_EXTENDED_INFO_COUNT;
        mach_port_t object = MACH_PORT_NULL;
        const auto status = mach_vm_region(task, &region, &region_size, VM_REGION_EXTENDED_INFO,
                                           reinterpret_cast<vm_region_info_t>(&info), &count, &object);
        if (object != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), object);
        if (status == KERN_INVALID_ADDRESS) return true;
        if (status != KERN_SUCCESS) return false;
        if (region >= end) return true;
        if (info.user_tag == scratch_tag) return false;
        const auto next = region + region_size;
        if (next <= address) return false;
        address = next;
    }
    return true;
}

static kern_return_t observed_vm_deallocate(vm_map_t task, vm_address_t address, vm_size_t size) {
    std::lock_guard<std::mutex> lock(mapping_mutex);
    ScratchMapping* mapping = nullptr;
    for (size_t i = 0; i < allocations; ++i) {
        if (mappings[i].address == address && mappings[i].size == size) {
            mapping = &mappings[i];
            break;
        }
    }
    if (mapping && scratch_unmapped(task, address, size)) std::abort();
    const auto result = vm_deallocate(task, address, size);
    if (mapping && result == KERN_SUCCESS) {
        mapping->address = 0;
        ++releases;

        bool replaced = false;
        if (!forced_address_reuse && std::getenv("SD_TEST_VM_FORCE_ADDRESS_REUSE") != nullptr) {
            mach_vm_address_t replacement = address;
            // The fixed allocation fails if another mapping won the race.
            replaced = mach_vm_allocate(task, &replacement, size, VM_FLAGS_FIXED) == KERN_SUCCESS;
            if (replaced && replacement != address) std::abort();
            forced_address_reuse = replaced;
        }
        if (scratch_unmapped(task, address, size)) ++unmapped;
        if (replaced && mach_vm_deallocate(task, address, size) != KERN_SUCCESS) std::abort();
    }
    return result;
}

__attribute__((used, section("__DATA,__interpose")))
static const struct { const void* replacement; const void* original; } interpose[] = {
    {reinterpret_cast<const void*>(observed_vm_allocate), reinterpret_cast<const void*>(vm_allocate)},
    {reinterpret_cast<const void*>(observed_vm_deallocate), reinterpret_cast<const void*>(vm_deallocate)},
};

extern "C" void sd_test_vm_report() {
    std::lock_guard<std::mutex> lock(mapping_mutex);
    size_t live = 0;
    for (size_t i = 0; i < allocations; ++i) {
        if (mappings[i].address != 0) ++live;
    }
    std::printf("VM_SCRATCH %zu %zu %zu %zu\n", allocations, releases, unmapped, live);
    if (forced_address_reuse) std::puts("VM_SCRATCH_ADDRESS_REUSED");
}
