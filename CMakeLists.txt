cmake_minimum_required(VERSION 3.18)
project(stable_diffusion_native LANGUAGES C CXX)

if(WIN32 AND MSVC)
    # The PE linker version has only major and minor fields.
    file(TO_CMAKE_PATH "${CMAKE_CXX_COMPILER}" sd_msvc_compiler)
    if(NOT sd_msvc_compiler MATCHES "/VC/Tools/MSVC/([0-9]+[.][0-9]+[.][0-9]+([.][0-9]+)?)/bin/")
        message(FATAL_ERROR "Cannot determine the MSVC toolset version from ${CMAKE_CXX_COMPILER}")
    endif()
    file(WRITE "${CMAKE_BINARY_DIR}/sd_native_msvc_toolset.txt" "${CMAKE_MATCH_1}\n")
endif()

set(SD_NATIVE_UPSTREAM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stable-diffusion.cpp")
if(NOT EXISTS "${SD_NATIVE_UPSTREAM_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "Missing submodule: third_party/stable-diffusion.cpp. "
        "Run: git submodule update --init --recursive")
endif()

# Windows builds run close to the 260-character path limit. Keep the upstream
# build directory short, and move ggml's nested Vulkan shader generator build
# from ggml/src/ggml-vulkan/vulkan-shaders-gen-prefix to ep.
define_property(DIRECTORY PROPERTY EP_PREFIX INHERITED
    BRIEF_DOCS "ExternalProject prefix"
    FULL_DOCS "ExternalProject prefix, inherited by the upstream directories")
set_property(DIRECTORY PROPERTY EP_PREFIX "${CMAKE_BINARY_DIR}/ep")
add_subdirectory("${SD_NATIVE_UPSTREAM_DIR}" sd)

# Fixes the pinned upstream lacks (patches/README.md). Each patch is applied to
# build-tree copies of the upstream sources it changes, and the library
# compiles the copies, so the submodule stays pristine. Configuring fails when
# a patch no longer applies or changes nothing. A patch's sources belong to
# one target: stable-diffusion unless TARGET names another, such as ggml-base.
find_package(Git REQUIRED)
file(WRITE "${CMAKE_BINARY_DIR}/sd_native_applied_patches.txt" "")
function(sd_native_carry_patch patch)
    cmake_parse_arguments(PARSE_ARGV 1 carry "" "TARGET" "")
    if(NOT carry_TARGET)
        set(carry_TARGET stable-diffusion)
    endif()
    set(carry_paths ${carry_UNPARSED_ARGUMENTS})
    get_filename_component(name "${patch}" NAME_WE)
    set(patched_root "${CMAKE_BINARY_DIR}/patched")
    set(patched_dir "${patched_root}/${name}")
    file(REMOVE_RECURSE "${patched_dir}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/patches/${patch}")
    get_target_property(target_dir ${carry_TARGET} SOURCE_DIR)
    get_target_property(target_sources ${carry_TARGET} SOURCES)
    set(sources)
    foreach(source IN LISTS target_sources)
        if(NOT source MATCHES "^\\$<")
            get_filename_component(source "${source}" ABSOLUTE BASE_DIR "${target_dir}")
        endif()
        list(APPEND sources "${source}")
    endforeach()
    foreach(path IN LISTS carry_paths)
        set(upstream_file "${SD_NATIVE_UPSTREAM_DIR}/${path}")
        string(MD5 source_key "${upstream_file}")
        get_property(current_source GLOBAL PROPERTY "SD_NATIVE_PATCHED_${source_key}")
        if(NOT current_source)
            set(current_source "${upstream_file}")
        endif()
        if(NOT "${current_source}" IN_LIST sources)
            message(FATAL_ERROR "patches/${patch}: ${path} is not a ${carry_TARGET} source")
        endif()
        file(READ "${current_source}" text)
        # A Windows checkout can convert upstream's line endings; patches use LF.
        string(REPLACE "\r\n" "\n" text "${text}")
        file(WRITE "${patched_dir}/${path}" "${text}")
    endforeach()

    # The build tree can sit inside this repository's checkout, where git apply
    # would skip every path outside it and still succeed.
    get_filename_component(ceiling "${patched_root}" REALPATH)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env "GIT_CEILING_DIRECTORIES=${ceiling}"
                "${GIT_EXECUTABLE}" apply --verbose "${CMAKE_CURRENT_SOURCE_DIR}/patches/${patch}"
        WORKING_DIRECTORY "${patched_dir}"
        RESULT_VARIABLE result
        OUTPUT_VARIABLE output
        ERROR_VARIABLE output)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "patches/${patch} does not apply to the pinned upstream:\n${output}")
    endif()

    foreach(path IN LISTS carry_paths)
        set(upstream_file "${SD_NATIVE_UPSTREAM_DIR}/${path}")
        string(MD5 source_key "${upstream_file}")
        get_property(current_source GLOBAL PROPERTY "SD_NATIVE_PATCHED_${source_key}")
        if(NOT current_source)
            set(current_source "${upstream_file}")
        endif()
        set(patched_file "${patched_dir}/${path}")
        file(READ "${current_source}" original)
        string(REPLACE "\r\n" "\n" original "${original}")
        file(READ "${patched_file}" patched)
        if(original STREQUAL patched)
            message(FATAL_ERROR "patches/${patch} left ${path} unchanged:\n${output}")
        endif()
        list(REMOVE_ITEM sources "${current_source}")
        list(APPEND sources "${patched_file}")
        set_property(GLOBAL PROPERTY "SD_NATIVE_PATCHED_${source_key}" "${patched_file}")
        # All translation units must see the same declaration of a patched
        # type, including translation units this patch does not replace.
        if(path MATCHES "^src/(.+[.]h(pp)?)$")
            set(header "${patched_root}/include/${CMAKE_MATCH_1}")
            if(EXISTS "${header}")
                file(READ "${header}" previous_header)
            endif()
            if(NOT previous_header STREQUAL patched)
                file(WRITE "${header}" "${patched}")
            endif()
            unset(previous_header)
            set_property(GLOBAL APPEND PROPERTY SD_NATIVE_PATCHED_HEADERS "${header}")
            get_target_property(pch_headers ${carry_TARGET} PRECOMPILE_HEADERS)
            if(pch_headers)
                string(REPLACE "${upstream_file}>" "${header}>" pch_headers "${pch_headers}")
                set_property(TARGET ${carry_TARGET} PROPERTY PRECOMPILE_HEADERS "${pch_headers}")
            endif()
        endif()
        # Quoted includes in the copy must still find the upstream files next to it.
        get_filename_component(upstream_file_dir "${upstream_file}" DIRECTORY)
        set_source_files_properties("${patched_file}" TARGET_DIRECTORY ${carry_TARGET}
            PROPERTIES INCLUDE_DIRECTORIES "${upstream_file_dir}")
    endforeach()
    set_property(TARGET ${carry_TARGET} PROPERTY SOURCES ${sources})
    file(APPEND "${CMAKE_BINARY_DIR}/sd_native_applied_patches.txt" "${patch}\n")
    message(STATUS "Carrying patches/${patch}")
endfunction()

file(GLOB_RECURSE previous_patched_headers "${CMAKE_BINARY_DIR}/patched/include/*")
sd_native_carry_patch(pickle_line_span.patch src/model_io/pickle_io.cpp)
sd_native_carry_patch(torch_zip_entry_lookup.patch src/model_io/torch_zip_io.cpp)
sd_native_carry_patch(fp8_metal_f16_load.patch src/model_manager.cpp)
sd_native_carry_patch(loader_scratch_vm_allocate.patch src/model_loader.cpp)
sd_native_carry_patch(ctx_prepare_components_v2.patch src/api/generation_program.cpp)
sd_native_carry_patch(upscaler_wrapper_hooks_v1.patch src/api/upscaler.cpp)
sd_native_carry_patch(mosr_layer_validation.patch src/model/upscaler/mosr.hpp)
sd_native_carry_patch(upscaler_detection_bounds.patch src/model/upscaler/mosr.hpp
    src/model/upscaler/esrgan.hpp src/model/upscaler/scale.cpp)
sd_native_carry_patch(ays_model_family.patch src/dgl/bindings/components.cpp)
sd_native_carry_patch(sdxl_diffusers_text_encoder_names.patch src/name_conversion.cpp)
sd_native_carry_patch(sdxl_openclip_text_projection.patch src/model_loader_files.cpp src/model_loader.cpp src/convert.cpp)
sd_native_carry_patch(diffusers_fp16_variant.patch src/model_loader.cpp)
sd_native_carry_patch(loader_worker_catch.patch src/model_loader.cpp)
sd_native_carry_patch(metal_mmap_alignment.patch src/model_loader.cpp)
sd_native_carry_patch(compvis_timestep_clamp.patch src/runtime/denoiser.hpp)
sd_native_carry_patch(one_step_schedulers.patch src/runtime/denoiser.hpp)
sd_native_carry_patch(gguf_tensor_info_bounds.patch src/model_io/gguf_reader_ext.h src/model_io/gguf_io.cpp)
sd_native_carry_patch(intrinsic_tiny_decoder_policy.patch src/api/generation.cpp src/api/api.cpp)
sd_native_carry_patch(lora_merge_fp8_refusal.patch src/dgl/models/model_runtime.cpp src/dgl/models/lora.h src/dgl/models/lora.cpp)
sd_native_carry_patch(lora_required_v2.patch src/api/generation.cpp src/api/generation_program.cpp
    src/dgl/models/lora.h src/dgl/models/lora.cpp src/dgl/models/model_base.h
    src/model/adapter/lora.hpp src/model/adapter/lora_merge.cpp)
sd_native_carry_patch(lora_variant_cache_bound.patch src/api/api.cpp src/api/generation.cpp src/api/generation.h)
sd_native_carry_patch(ctx_run_program_v1.patch src/api/generation_program.cpp
    src/dgl/models/ip_adapter.cpp src/dgl/models/vision_encoder.cpp src/model_io/safetensors_io.cpp)
sd_native_carry_patch(eval_callback_before_alloc.patch src/core/compute_workspace.cpp src/core/execution_engine.cpp)
sd_native_carry_patch(flash_attention_split.patch src/core/compute_workspace.cpp src/core/compute_workspace.h
    src/core/ggml_extend.cpp src/core/ggml_runner.cpp)
sd_native_carry_patch(adapter_weight_types.patch src/core/ggml_runner.cpp)
sd_native_carry_patch(weight_cleanup_device_lost.patch
    src/weights/weight_transfer.cpp src/weights/prefetch_job.cpp)
sd_native_carry_patch(residency_cleanup_device_lost.patch src/weights/residency.cpp)
sd_native_carry_patch(ggml_ext_cleanup_device_lost.patch TARGET ggml-base ggml/src/ggml-ext.cpp)
if(APPLE)
    # Preserve the original source and log line numbers in non-Apple binaries.
    sd_native_carry_patch(auto_fit_disk_fallback.patch src/dgl/run_plan.cpp)
endif()
get_property(patched_headers GLOBAL PROPERTY SD_NATIVE_PATCHED_HEADERS)
foreach(previous_header IN LISTS previous_patched_headers)
    if(NOT previous_header IN_LIST patched_headers)
        file(REMOVE "${previous_header}")
    endif()
endforeach()
target_include_directories(stable-diffusion BEFORE PRIVATE "${CMAKE_BINARY_DIR}/patched/include")
if(TARGET ggml-metal)
    sd_native_carry_patch(ggml_metal_embedded_metallib.patch TARGET ggml-metal ggml/src/ggml-metal/ggml-metal-device.m)
    option(SD_NATIVE_EMBED_METALLIB "Embed precompiled Metal libraries" ON)
    if(SD_NATIVE_EMBED_METALLIB)
        include(cmake/MetalPrecompiledLibrary.cmake)
        sd_native_configure_precompiled_metal()
    endif()
endif()

# ggml compiles each Vulkan shader through its own generator command, which
# names the submodule's file. A patched shader gets its own generator run on
# the build-tree copy, and that output replaces upstream's in ggml-vulkan.
function(sd_native_carry_shader_patch patch)
    set(shader_subdir ggml/src/ggml-vulkan/vulkan-shaders)
    set(paths)
    foreach(shader IN LISTS ARGN)
        list(APPEND paths "${shader_subdir}/${shader}")
    endforeach()
    sd_native_carry_patch(${patch} TARGET ggml-vulkan ${paths})
    get_filename_component(name "${patch}" NAME_WE)
    set(shader_dir "${CMAKE_BINARY_DIR}/patched/${name}/${shader_subdir}")
    # glslc resolves a shader's quoted includes next to it.
    file(GLOB includes "${SD_NATIVE_UPSTREAM_DIR}/${shader_subdir}/*.glsl")
    file(COPY ${includes} DESTINATION "${shader_dir}")
    get_target_property(binary_dir ggml-vulkan BINARY_DIR)
    get_target_property(sources ggml-vulkan SOURCES)
    set(generator "${CMAKE_BINARY_DIR}/$<CONFIG>/vulkan-shaders-gen")
    if(CMAKE_HOST_WIN32)
        string(APPEND generator ".exe")
    endif()
    set(generated)
    foreach(shader IN LISTS ARGN)
        set(upstream_cpp "${binary_dir}/${shader}.cpp")
        if(NOT "${upstream_cpp}" IN_LIST sources)
            message(FATAL_ERROR "patches/${patch}: ggml-vulkan does not generate ${shader}.cpp")
        endif()
        set(patched_cpp "${shader_dir}/${shader}.cpp")
        add_custom_command(
            OUTPUT "${patched_cpp}"
            COMMAND "${generator}"
                --glslc "${Vulkan_GLSLC_EXECUTABLE}"
                --source "${shader_dir}/${shader}"
                --output-dir "${binary_dir}/vulkan-shaders.spv"
                --target-hpp "${binary_dir}/ggml-vulkan-shaders.hpp"
                --target-cpp "${patched_cpp}"
            DEPENDS "${shader_dir}/${shader}" vulkan-shaders-gen
            COMMENT "Generate vulkan shaders for patched ${shader}"
            VERBATIM)
        list(REMOVE_ITEM sources "${upstream_cpp}")
        list(APPEND sources "${patched_cpp}")
        list(APPEND generated "${patched_cpp}")
        set_source_files_properties("${shader_dir}/${shader}" TARGET_DIRECTORY ggml-vulkan
            PROPERTIES HEADER_FILE_ONLY TRUE)
        set_source_files_properties("${patched_cpp}" TARGET_DIRECTORY ggml-vulkan
            PROPERTIES GENERATED TRUE)
    endforeach()
    # A custom command only reaches targets of its own directory.
    add_custom_target(sd_native_${name} DEPENDS ${generated})
    add_dependencies(ggml-vulkan sd_native_${name})
    set_property(TARGET ggml-vulkan PROPERTY SOURCES ${sources})
endfunction()
if(TARGET ggml-vulkan)
    sd_native_carry_shader_patch(ggml_vulkan_fp16_zero.patch tri.comp diag.comp)
    sd_native_carry_patch(vulkan_cleanup_device_lost.patch TARGET ggml-vulkan
        ggml/src/ggml-vulkan/ggml-vulkan.cpp)
endif()

# Wrapper exports are compiled into the upstream library target, so they share
# its SD_API export macro and reach upstream without patching it.
target_sources(stable-diffusion PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sd_dart_decoder_policy.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sd_dart_device.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sd_dart_exit.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sd_dart_graph_split.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sd_dart_internal.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sd_dart_log.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sd_dart_options.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sd_dart_preview.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sd_dart_program.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sd_dart_program_files.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sd_dart_upscaler_progress.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sd_dart_wrapper.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/sd_dart_wrapper.h")
target_include_directories(stable-diffusion PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_DL_LIBS)
    target_link_libraries(stable-diffusion PRIVATE ${CMAKE_DL_LIBS})
endif()

# sd_dart_gpu_device_count() tells a build without a GPU backend from one
# whose backend found no device, which ggml's registry cannot.
set(SD_DART_GPU_BACKEND 0)
foreach(backend CUDA HIPBLAS METAL VULKAN OPENCL SYCL MUSA)
    if(SD_${backend})
        set(SD_DART_GPU_BACKEND 1)
    endif()
endforeach()
if(SD_METAL)
    set(SD_DART_METAL 1)
else()
    set(SD_DART_METAL 0)
endif()
target_compile_definitions(stable-diffusion PRIVATE
    SD_DART_GPU_BACKEND=${SD_DART_GPU_BACKEND}
    SD_DART_METAL=${SD_DART_METAL})

# tools/build.py checks these: a missing definition falls back to 0 in the
# sources and would drop the Metal guard without a build error.
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/sd_dart_definitions-$<CONFIG>.txt"
    CONTENT "$<JOIN:$<TARGET_PROPERTY:stable-diffusion,COMPILE_DEFINITIONS>,\n>\n")

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin" OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_package(Threads REQUIRED)
    # The probes use the runtime's compiled loader without exporting its C++ API.
    add_executable(sd_projection_mmap_test EXCLUDE_FROM_ALL
        tests/native/sdxl_projection_mmap_test.cpp
        $<TARGET_OBJECTS:stable-diffusion>)
    add_executable(sd_metal_mmap_alignment_test EXCLUDE_FROM_ALL
        tests/native/metal_mmap_alignment_test.cpp
        $<TARGET_OBJECTS:stable-diffusion>)
    add_executable(sd_diffusers_fp16_variant_test EXCLUDE_FROM_ALL
        tests/native/diffusers_fp16_variant_test.cpp
        $<TARGET_OBJECTS:stable-diffusion>)
    add_executable(sd_loader_worker_test EXCLUDE_FROM_ALL
        tests/native/loader_worker_test.cpp
        $<TARGET_OBJECTS:stable-diffusion>)
    foreach(probe sd_projection_mmap_test sd_metal_mmap_alignment_test sd_diffusers_fp16_variant_test sd_loader_worker_test)
        target_include_directories(${probe} PRIVATE
            "$<TARGET_PROPERTY:stable-diffusion,INCLUDE_DIRECTORIES>")
        target_compile_definitions(${probe} PRIVATE
            "$<TARGET_PROPERTY:stable-diffusion,COMPILE_DEFINITIONS>")
        target_compile_features(${probe} PRIVATE cxx_std_17)
        target_link_libraries(${probe} PRIVATE ggml Threads::Threads onig sd-utf8proc zip)
        set_target_properties(${probe} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    endforeach()
    target_include_directories(sd_loader_worker_test PRIVATE "${SD_NATIVE_UPSTREAM_DIR}/ggml/src")
endif()

# Probes of the runtime's compiled internals, built by their tests.
find_package(Threads)
foreach(probe graph_eval_callback_test flash_attention_split_test weight_cleanup_test adapter_weight_types_test)
    add_executable(sd_${probe} EXCLUDE_FROM_ALL tests/native/${probe}.cpp $<TARGET_OBJECTS:stable-diffusion>)
    target_include_directories(sd_${probe} PRIVATE "$<TARGET_PROPERTY:stable-diffusion,INCLUDE_DIRECTORIES>")
    target_compile_definitions(sd_${probe} PRIVATE "$<TARGET_PROPERTY:stable-diffusion,COMPILE_DEFINITIONS>")
    target_compile_features(sd_${probe} PRIVATE cxx_std_17)
    target_link_libraries(sd_${probe} PRIVATE "$<TARGET_PROPERTY:stable-diffusion,LINK_LIBRARIES>" zip)
    set_target_properties(sd_${probe} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/bin>")
endforeach()
