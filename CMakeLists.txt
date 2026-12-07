cmake_minimum_required(VERSION 3.24)

# Select GPU backend and architecture before project() so CMake does not fail auto-detection on Windows.
set(GEMMUL8_BACKEND "HIP" CACHE STRING "GPU backend: HIP or CUDA")
set_property(CACHE GEMMUL8_BACKEND PROPERTY STRINGS HIP CUDA)
string(TOUPPER "${GEMMUL8_BACKEND}" GEMMUL8_BACKEND)
set(GEMMUL8_GPU_ARCH "gfx1201" CACHE STRING "Target GPU architecture (e.g. gfx1201, gfx942 for HIP; 89, 90 for CUDA)")

if(GEMMUL8_BACKEND STREQUAL "HIP")
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
        set(CMAKE_HIP_ARCHITECTURES "${GEMMUL8_GPU_ARCH}")
    endif()
    project(GEMMul8 LANGUAGES CXX HIP)
    set(GEMMUL8_SRC_EXT "hip")
elseif(GEMMUL8_BACKEND STREQUAL "CUDA")
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES "${GEMMUL8_GPU_ARCH}")
    endif()
    project(GEMMul8 LANGUAGES CXX CUDA)
    set(GEMMUL8_SRC_EXT "cu")
else()
    message(FATAL_ERROR "GEMMUL8_BACKEND must be HIP or CUDA (got '${GEMMUL8_BACKEND}')")
endif()

# Options
set(GEMMUL8_OPS "gemm" CACHE STRING "Operations to build: 'all' or semicolon-separated subset (gemm;symm;syrk;syr2k;syrkx;hemm;herk;her2k;herkx;trmm;trsm;trtrmm)")
option(GEMMUL8_BUILD_INT8 "Build Ozaki-II INT8 backend" ON)
option(GEMMUL8_BUILD_FP8 "Build Ozaki-II FP8 backend" ON)
option(GEMMUL8_PROFILE "Enable internal phase profiling timers" OFF)
option(GEMMUL8_BUILD_SAMPLES "Build sample executables" ON)
option(GEMMUL8_BUILD_BENCHMARK "Build RX 9070 / HIP-CUDA GEMMul8 benchmark executable" ON)

if(NOT GEMMUL8_BUILD_INT8 AND NOT GEMMUL8_BUILD_FP8)
    message(FATAL_ERROR "At least one of GEMMUL8_BUILD_INT8 or GEMMUL8_BUILD_FP8 must be ON")
endif()

set(GEMMUL8_ALL_OPS gemm symm syrk syr2k syrkx hemm herk her2k herkx trmm trsm trtrmm)
if(GEMMUL8_OPS STREQUAL "all" OR GEMMUL8_OPS STREQUAL "ALL")
    set(GEMMUL8_ACTIVE_OPS ${GEMMUL8_ALL_OPS})
else()
    string(REPLACE " " ";" GEMMUL8_ACTIVE_OPS "${GEMMUL8_OPS}")
    string(REPLACE "," ";" GEMMUL8_ACTIVE_OPS "${GEMMUL8_ACTIVE_OPS}")
    list(REMOVE_DUPLICATES GEMMUL8_ACTIVE_OPS)
    foreach(_op IN LISTS GEMMUL8_ACTIVE_OPS)
        if(NOT "${_op}" IN_LIST GEMMUL8_ALL_OPS)
            message(FATAL_ERROR "Unknown GEMMUL8_OPS entry: '${_op}'. Valid: all or ${GEMMUL8_ALL_OPS}")
        endif()
    endforeach()
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(GEMMUL8_BACKEND STREQUAL "HIP")
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    set(CMAKE_HIP_ARCHITECTURES "${GEMMUL8_GPU_ARCH}")
    find_package(hip REQUIRED)
    find_package(hipblas REQUIRED)
    find_package(hipblaslt REQUIRED)
elseif(GEMMUL8_BACKEND STREQUAL "CUDA")
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_ARCHITECTURES "${GEMMUL8_GPU_ARCH}")
    find_package(CUDAToolkit REQUIRED)
endif()

set(GEMMUL8_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_inst")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/gemmul8_instantiations.cmake")
gemmul8_generate_sources(GEMMUL8_LIB_SOURCES)

list(LENGTH GEMMUL8_LIB_SOURCES GEMMUL8_TU_COUNT)
message(STATUS "GEMMul8 backend      : ${GEMMUL8_BACKEND}")
message(STATUS "GEMMul8 GPU arch     : ${GEMMUL8_GPU_ARCH}")
message(STATUS "GEMMul8 ops          : ${GEMMUL8_ACTIVE_OPS}")
message(STATUS "GEMMul8 INT8 / FP8   : ${GEMMUL8_BUILD_INT8} / ${GEMMUL8_BUILD_FP8}")
message(STATUS "GEMMul8 TUs          : ${GEMMUL8_TU_COUNT}")

add_library(gemmul8 STATIC ${GEMMUL8_LIB_SOURCES})
add_library(GEMMul8::gemmul8 ALIAS gemmul8)

target_include_directories(gemmul8
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# Build configuration macros (mirror make/selection.mk)
target_compile_definitions(gemmul8 PRIVATE
    GEMMUL8_BUILD_INT8=$<BOOL:${GEMMUL8_BUILD_INT8}>
    GEMMUL8_BUILD_FP8=$<BOOL:${GEMMUL8_BUILD_FP8}>
    GEMMul8_PROFILE=$<BOOL:${GEMMUL8_PROFILE}>
    GPU_ARCH=${GEMMUL8_GPU_ARCH}
)
foreach(_op IN LISTS GEMMUL8_ALL_OPS)
    if("${_op}" IN_LIST GEMMUL8_ACTIVE_OPS)
        target_compile_definitions(gemmul8 PRIVATE GEMMUL8_BUILD_OP_${_op}=1)
    else()
        target_compile_definitions(gemmul8 PRIVATE GEMMUL8_BUILD_OP_${_op}=0)
    endif()
endforeach()

if(GEMMUL8_BACKEND STREQUAL "HIP")
    target_compile_definitions(gemmul8
        PUBLIC
            __HIP_PLATFORM_AMD__
        PRIVATE
            OCML_BASIC_ROUNDED_OPERATIONS
            NOMINMAX
    )
    target_compile_options(gemmul8 PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffp-contract=off -fconstexpr-steps=4194304 -Wno-unused-result -Wno-unused-command-line-argument -Wno-unused-value>
    )
    target_link_libraries(gemmul8 PUBLIC
        hip::host
        roc::hipblas
        roc::hipblaslt
    )
elseif(GEMMUL8_BACKEND STREQUAL "CUDA")
    target_compile_definitions(gemmul8 PRIVATE NOMINMAX)
    target_compile_options(gemmul8 PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --diag-suppress=177 --diag-suppress=186>
    )
    target_link_libraries(gemmul8 PUBLIC
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
    )
endif()

# Helper to add HIP/CUDA executables from .cu sources seamlessly on Windows/Linux
function(gemmul8_add_gpu_executable target_name src_file)
    if(GEMMUL8_BACKEND STREQUAL "HIP")
        set_source_files_properties("${src_file}" PROPERTIES LANGUAGE HIP)
    endif()
    add_executable(${target_name} "${src_file}")
    target_link_libraries(${target_name} PRIVATE gemmul8)
    target_include_directories(${target_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    if(GEMMUL8_BACKEND STREQUAL "HIP")
        target_compile_definitions(${target_name} PRIVATE GPU_ARCH=${GEMMUL8_GPU_ARCH} NOMINMAX)
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-result -Wno-unused-command-line-argument -Wno-unused-value>
        )
    else()
        target_compile_definitions(${target_name} PRIVATE GPU_ARCH=${GEMMUL8_GPU_ARCH} NOMINMAX)
    endif()
endfunction()

if(GEMMUL8_BUILD_SAMPLES AND "gemm" IN_LIST GEMMUL8_ACTIVE_OPS)
    if(GEMMUL8_BUILD_INT8 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/sample/dgemm_cuBLAS_int8.cu")
        gemmul8_add_gpu_executable(sample_dgemm_int8 "${CMAKE_CURRENT_SOURCE_DIR}/sample/dgemm_cuBLAS_int8.cu")
    endif()
    if(GEMMUL8_BUILD_FP8 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/sample/dgemm_cuBLASLt_fp8.cu")
        gemmul8_add_gpu_executable(sample_dgemm_fp8 "${CMAKE_CURRENT_SOURCE_DIR}/sample/dgemm_cuBLASLt_fp8.cu")
    endif()
endif()

if(GEMMUL8_BUILD_BENCHMARK AND "gemm" IN_LIST GEMMUL8_ACTIVE_OPS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/bench_rx9070.cu")
    gemmul8_add_gpu_executable(bench_rx9070 "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/bench_rx9070.cu")
endif()
