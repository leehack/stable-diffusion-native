#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dlfcn.h>
#import <objc/runtime.h>

#include "sd_dart_wrapper.h"

static BOOL (*originalSupportsFamily)(id, SEL, MTLGPUFamily);

static BOOL supportsFamilyWithBf16(id device, SEL selector, MTLGPUFamily family) {
    // Paravirtual GPUs report Apple5. Exercise the BF16 lookup as on a physical GPU.
    return family == MTLGPUFamilyApple6 ||
           originalSupportsFamily(device, selector, family);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        bool bf16 = false;
        bool require_precompiled = false;
        for (int i = 2; i < argc; ++i) {
            if (strcmp(argv[i], "--bf16") == 0) {
                bf16 = true;
            } else if (strcmp(argv[i], "--require-precompiled") == 0) {
                require_precompiled = true;
            } else {
                fprintf(stderr, "Unknown option: %s\n", argv[i]);
                return 2;
            }
        }
        if (argc < 2) {
            fprintf(stderr, "usage: %s <libstable-diffusion.dylib> [--bf16] [--require-precompiled]\n", argv[0]);
            return 2;
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            fprintf(stderr, "No Metal device available\n");
            return 3;
        }
        if (bf16) {
            Method method = class_getInstanceMethod(object_getClass(device), @selector(supportsFamily:));
            if (method == NULL) {
                fprintf(stderr, "Metal device does not implement supportsFamily:\n");
                return 2;
            }
            originalSupportsFamily = (BOOL (*)(id, SEL, MTLGPUFamily))
                method_setImplementation(method, (IMP) supportsFamilyWithBf16);
        }
        void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (library == NULL) {
            fprintf(stderr, "%s\n", dlerror());
            return 2;
        }
        __typeof__(&sd_list_devices) list_devices = dlsym(library, "sd_list_devices");
        __typeof__(&sd_dart_log_enable) log_enable = dlsym(library, "sd_dart_log_enable");
        __typeof__(&sd_dart_log_set_level) log_set_level = dlsym(library, "sd_dart_log_set_level");
        __typeof__(&sd_dart_log_read) log_read = dlsym(library, "sd_dart_log_read");
        if (!list_devices || !log_enable || !log_set_level || !log_read) {
            fprintf(stderr, "Missing device list or log recorder API\n");
            return 2;
        }

        log_enable();
        log_set_level(SD_LOG_DEBUG);
        char devices[4096] = {0};
        const NSTimeInterval start = NSProcessInfo.processInfo.systemUptime;
        const size_t length = list_devices(devices, sizeof(devices));
        printf("sd_list_devices: %.3f sec on %s, OS %s\n%s\n",
               NSProcessInfo.processInfo.systemUptime - start, device.name.UTF8String,
               NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String, devices);

        bool bfloat = false;
        bool precompiled = false;
        bool compiled_source = false;
        char line[4096];
        uint64_t sequence = 0;
        while ((sequence = log_read(sequence, line, sizeof(line), NULL, NULL)) != 0) {
            puts(line);
            bfloat |= strstr(line, "has bfloat") && strstr(line, "= true");
            precompiled |= strstr(line, "loaded precompiled embedded metallib in") != NULL;
            compiled_source |= strstr(line, "compiled '") != NULL ||
                               strstr(line, "libraries from embedded data in") != NULL;
        }
        if (length >= sizeof(devices) || strstr(devices, "MTL0\t") == NULL) {
            fprintf(stderr, "Metal backend MTL0 did not initialize\n");
            return 1;
        }
        if (bf16 && !bfloat) {
            fprintf(stderr, "BF16 capability was not enabled\n");
            return 1;
        }
        if (require_precompiled && (!precompiled || compiled_source)) {
            fprintf(stderr, "Metal did not initialize from the precompiled library\n");
            return 1;
        }
        return 0;
    }
}
