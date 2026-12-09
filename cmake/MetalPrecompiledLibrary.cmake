function(sd_native_embed_metallib kind filename section target_os language)
    cmake_parse_arguments(METAL "" "" "SOURCES;DEFINITIONS" ${ARGN})
    file(MAKE_DIRECTORY "${metal_output}/air/${kind}")
    set(air_files)
    foreach(source IN LISTS METAL_SOURCES)
        get_filename_component(name "${source}" NAME_WE)
        set(air "${metal_output}/air/${kind}/${name}.air")
        add_custom_command(
            OUTPUT "${air}"
            COMMAND xcrun -sdk "${metal_sdk}" metal -O3 "-mtargetos=${target_os}" "-std=${language}"
                -DGGML_METAL_HAS_BF16=1 ${METAL_DEFINITIONS}
                -I "${metal_source}/kernels" -I "${metal_source}" -I "${metal_source}/.."
                -c "${metal_source}/${source}" -o "${air}"
            DEPENDS "${metal_source}/${source}" ${metal_headers}
            COMMENT "Compiling ${source} for ${filename}"
            VERBATIM)
        list(APPEND air_files "${air}")
    endforeach()
    set(library "${metal_output}/${filename}")
    add_custom_command(
        OUTPUT "${library}"
        COMMAND xcrun -sdk "${metal_sdk}" metallib ${air_files} -o "${library}"
        DEPENDS ${air_files}
        COMMENT "Linking ${filename}"
        VERBATIM)

    set(asm "${metal_output}/sd_dart_metallib_${kind}.s")
    set(symbol "_sd_dart_metallib_${kind}")
    file(GENERATE OUTPUT "${asm}" CONTENT
        ".section __DATA,${section}\n.p2align 4\n.globl ${symbol}_start\n${symbol}_start:\n.incbin \"${library}\"\n.globl ${symbol}_end\n${symbol}_end:\n")
    set_source_files_properties("${asm}" TARGET_DIRECTORY ggml-metal PROPERTIES OBJECT_DEPENDS "${library}")
    # ggml-metal is declared in a subdirectory, so it needs a target dependency.
    add_custom_target(sd_native_metallib_${kind} DEPENDS "${library}")
    add_dependencies(ggml-metal sd_native_metallib_${kind})
    target_sources(ggml-metal PRIVATE "${asm}")
endfunction()

function(sd_native_configure_precompiled_metal)
    if(NOT GGML_METAL_EMBED_LIBRARY)
        message(FATAL_ERROR "SD_NATIVE_EMBED_METALLIB requires GGML_METAL_EMBED_LIBRARY for the source fallback")
    endif()

    string(TOLOWER "${CMAKE_OSX_SYSROOT}" sysroot)
    if(sysroot MATCHES "iphonesimulator")
        set(metal_sdk iphonesimulator)
        set(default_os ios17.0-simulator)
        set(tensor_os ios26.0-simulator)
    elseif(sysroot MATCHES "iphoneos")
        set(metal_sdk iphoneos)
        set(default_os ios17.0)
        set(tensor_os ios26.0)
    elseif(sysroot MATCHES "macosx" OR (NOT sysroot AND CMAKE_SYSTEM_NAME STREQUAL "Darwin"))
        set(metal_sdk macosx)
        set(default_os macos14.0)
        set(tensor_os macos26.0)
    else()
        message(FATAL_ERROR "Unsupported Metal SDK: ${CMAKE_OSX_SYSROOT}")
    endif()
    execute_process(COMMAND xcrun -sdk "${metal_sdk}" metal --version
        RESULT_VARIABLE probe_result ERROR_VARIABLE probe_error OUTPUT_QUIET)
    if(NOT probe_result STREQUAL "0")
        message(FATAL_ERROR "Metal compiler for ${metal_sdk} unavailable. Run xcodebuild -downloadComponent MetalToolchain.\n${probe_error}")
    endif()
    execute_process(COMMAND xcrun -sdk "${metal_sdk}" --show-sdk-version
        RESULT_VARIABLE sdk_result OUTPUT_VARIABLE sdk_version OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT sdk_result STREQUAL "0" OR NOT sdk_version MATCHES "^[0-9]+(\\.[0-9]+)+$")
        message(FATAL_ERROR "Cannot determine SDK version for ${metal_sdk}")
    endif()

    set(arch "${CMAKE_OSX_ARCHITECTURES}")
    if(NOT arch)
        set(arch "${CMAKE_SYSTEM_PROCESSOR}")
    endif()
    if(NOT arch MATCHES "^(arm64|x86_64)$")
        message(FATAL_ERROR "Build precompiled Metal separately for each Apple architecture: ${arch}")
    endif()

    set(metal_source "${SD_NATIVE_UPSTREAM_DIR}/ggml/src/ggml-metal")
    set(metal_output "${CMAKE_BINARY_DIR}/sd_metallib")
    set(kernel_manifest "${metal_source}/CMakeLists.txt")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${kernel_manifest}")
    file(READ "${kernel_manifest}" upstream)
    string(REGEX MATCH "set\\(METALLIB_KERNEL_SOURCES[ \t\r\n]+([^)]*)\\)" kernel_list "${upstream}")
    string(REGEX MATCHALL "[^ \t\r\n]+" kernels "${CMAKE_MATCH_1}")
    file(GLOB kernel_files CONFIGURE_DEPENDS RELATIVE "${metal_source}" "${metal_source}/kernels/*.metal")
    list(REMOVE_ITEM kernel_files kernels/fa_common.metal kernels/fa_vec_common.metal)
    list(SORT kernels)
    list(SORT kernel_files)
    if(NOT kernels OR NOT kernels STREQUAL kernel_files)
        message(FATAL_ERROR "ggml Metal kernel sources differ from METALLIB_KERNEL_SOURCES")
    endif()
    list(LENGTH kernels kernel_count)
    set(metal_headers
        "${metal_source}/../ggml-common.h"
        "${metal_source}/ggml-metal-impl.h"
        "${metal_source}/kernels/common.h"
        "${metal_source}/kernels/dequantize.h"
        "${metal_source}/kernels/quantize.h"
        "${metal_source}/kernels/fa_common.metal"
        "${metal_source}/kernels/fa_vec_common.metal")

    sd_native_embed_metallib(default default.metallib __sd_metallib "${default_os}" metal3.1 SOURCES ${kernels})
    target_compile_definitions(ggml-metal PRIVATE SD_DART_METAL_PRECOMPILED=1)
    set(tensor 0)
    set(tensor_os_json null)
    if(sdk_version VERSION_GREATER_EQUAL 26.0 AND arch STREQUAL "arm64")
        sd_native_embed_metallib(tensor ggml-tensor.metallib __sd_metal_tens "${tensor_os}" metal4.0
            SOURCES kernels/mul_mm.metal kernels/fa_tensor.metal DEFINITIONS -DGGML_METAL_HAS_TENSOR=1)
        target_compile_definitions(ggml-metal PRIVATE SD_DART_METAL_PRECOMPILED_TENSOR=1)
        set(tensor 1)
        set(tensor_os_json "\"${tensor_os}\"")
    endif()
    target_compile_definitions(stable-diffusion PRIVATE
        SD_DART_METAL_PRECOMPILED=1 SD_DART_METAL_PRECOMPILED_TENSOR=${tensor})
    file(GENERATE OUTPUT "${metal_output}/metadata.json" CONTENT
        "{\n  \"sdk\": \"${metal_sdk}\",\n  \"sdkVersion\": \"${sdk_version}\",\n  \"kernelCount\": ${kernel_count},\n  \"defaultTargetOS\": \"${default_os}\",\n  \"defaultLanguage\": \"metal3.1\",\n  \"tensorTargetOS\": ${tensor_os_json}\n}\n")
endfunction()
