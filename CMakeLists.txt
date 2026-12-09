cmake_minimum_required(VERSION 3.20)
project(practical_matmul LANGUAGES CXX)

find_path(LEVEL_ZERO_INCLUDE_DIR NAMES level_zero/ze_api.h REQUIRED)
find_library(LEVEL_ZERO_LIBRARY NAMES ze_loader REQUIRED)
find_program(OCLOC_EXECUTABLE NAMES ocloc REQUIRED)
find_library(OCLOC_LIBRARY NAMES ocloc)
find_library(IGC_LIBRARY NAMES igc libigc.so.2)
find_library(IGC_FRONTEND_LIBRARY NAMES igdfcl libigdfcl.so.2)
find_library(OPENCL_CLANG_LIBRARY NAMES opencl-clang)
file(GLOB PLATFORM_SOURCES CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
    src/*.cpp include/gemm/*.hpp kernels/*.cl)
list(APPEND PLATFORM_SOURCES CMakeLists.txt benchmarks/shapes.csv)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${PLATFORM_SOURCES})
foreach(source IN LISTS PLATFORM_SOURCES)
    file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${source}" source_sha)
    string(APPEND platform_manifest "${source}:${source_sha}\n")
endforeach()
string(SHA256 GEMM_SOURCE_SHA "${platform_manifest}")
find_package(Git QUIET)
set(GEMM_REVISION "unknown")
set(GEMM_TREE "unknown")
if(GIT_FOUND)
    execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        OUTPUT_VARIABLE GEMM_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE)
    execute_process(COMMAND "${GIT_EXECUTABLE}" status --porcelain
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        OUTPUT_VARIABLE GEMM_STATUS)
    set(GEMM_TREE "clean")
    if(GEMM_STATUS)
        set(GEMM_TREE "dirty")
    endif()
endif()

add_executable(gemm src/main.cpp src/runtime.cpp src/compiler.cpp src/common.cpp src/reference.cpp src/plan.cpp src/benchmark.cpp src/optimizer.cpp)
target_compile_features(gemm PRIVATE cxx_std_20)
target_include_directories(gemm PRIVATE include "${LEVEL_ZERO_INCLUDE_DIR}")
target_link_libraries(gemm PRIVATE "${LEVEL_ZERO_LIBRARY}")
target_compile_options(gemm PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
target_compile_definitions(gemm PRIVATE
    GEMM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    GEMM_CACHE_DIR="${CMAKE_CURRENT_BINARY_DIR}/kernel-cache"
    GEMM_OCLOC="${OCLOC_EXECUTABLE}"
    GEMM_OCLOC_LIBRARY="${OCLOC_LIBRARY}"
    GEMM_IGC_LIBRARY="${IGC_LIBRARY}"
    GEMM_IGC_FRONTEND_LIBRARY="${IGC_FRONTEND_LIBRARY}"
    GEMM_OPENCL_CLANG_LIBRARY="${OPENCL_CLANG_LIBRARY}"
    GEMM_SOURCE_SHA="${GEMM_SOURCE_SHA}"
    GEMM_REVISION="${GEMM_REVISION}"
    GEMM_TREE="${GEMM_TREE}"
    GEMM_BUILD_TYPE="$<CONFIG>")
include(CTest)
if(BUILD_TESTING)
    add_test(NAME cpu-core COMMAND gemm selftest)
    set_tests_properties(cpu-core PROPERTIES LABELS cpu)
    add_test(NAME gpu-probe COMMAND gemm probe --skip-unavailable)
    add_test(NAME gpu-vector-add COMMAND gemm smoke --skip-unavailable)
    add_test(NAME gpu-naive-smoke COMMAND gemm bench --suite smoke --algorithm naive
        --repeats 10 --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    foreach(tile IN ITEMS 8 16 32)
        add_test(NAME gpu-tiled-${tile}-smoke COMMAND gemm bench --suite smoke --algorithm tiled
            --tile ${tile} --repeats 10 --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    endforeach()
    add_test(NAME gpu-tune-and-replay-tails COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/tune_replay.sh"
        "$<TARGET_FILE:gemm>" "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(gpu-probe gpu-vector-add gpu-naive-smoke gpu-tiled-8-smoke
        gpu-tiled-16-smoke gpu-tiled-32-smoke gpu-tune-and-replay-tails PROPERTIES
        LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 45)
endif()
