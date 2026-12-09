cmake_minimum_required(VERSION 3.20)
project(practical_matmul LANGUAGES CXX)

find_path(LEVEL_ZERO_INCLUDE_DIR NAMES level_zero/ze_api.h REQUIRED)
find_library(LEVEL_ZERO_LIBRARY NAMES ze_loader REQUIRED)
include(CheckCXXSymbolExists)
include(CMakePushCheckState)
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_INCLUDES "${LEVEL_ZERO_INCLUDE_DIR}")
set(CMAKE_REQUIRED_LIBRARIES "${LEVEL_ZERO_LIBRARY}")
check_cxx_symbol_exists(zeCommandListImmediateAppendCommandListsWithParameters
    "level_zero/ze_api.h" GEMM_HAS_IMMEDIATE_SUBMIT)
cmake_pop_check_state()
find_program(OCLOC_EXECUTABLE NAMES ocloc REQUIRED)
find_library(OCLOC_LIBRARY NAMES ocloc)
find_library(IGC_LIBRARY NAMES igc libigc.so.2)
find_library(IGC_FRONTEND_LIBRARY NAMES igdfcl libigdfcl.so.2)
find_library(OPENCL_CLANG_LIBRARY NAMES opencl-clang)
file(GLOB PLATFORM_SOURCES CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
    src/*.cpp include/gemm/*.hpp kernels/*.cl baselines/*.cpp baselines/*.hpp baselines/CMakeLists.txt
    pytorch/*.cpp pytorch/CMakeLists.txt)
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

add_library(gemm_core STATIC src/runtime.cpp src/compiler.cpp src/common.cpp
    src/reference.cpp src/plan.cpp src/blas.cpp src/level12.cpp src/benchmark.cpp src/optimizer.cpp src/autoresearch.cpp)
target_compile_features(gemm_core PUBLIC cxx_std_20)
target_include_directories(gemm_core PUBLIC include "${LEVEL_ZERO_INCLUDE_DIR}")
target_link_libraries(gemm_core PUBLIC "${LEVEL_ZERO_LIBRARY}")
if(GEMM_HAS_IMMEDIATE_SUBMIT)
    target_compile_definitions(gemm_core PRIVATE GEMM_HAS_IMMEDIATE_SUBMIT)
endif()
# Keep the reference reduction ordered with both GCC and the optional Intel host compiler.
target_compile_options(gemm_core PRIVATE -Wall -Wextra -Wpedantic
    -fno-fast-math -ffp-contract=off)
target_compile_definitions(gemm_core PUBLIC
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
add_executable(gemm src/main.cpp)
target_compile_options(gemm PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
target_link_libraries(gemm PRIVATE gemm_core)

include(CTest)
option(GEMM_BUILD_BASELINES "Build optional oneMKL and oneDNN GPU comparisons" OFF)
if(GEMM_BUILD_BASELINES)
    add_subdirectory(baselines)
endif()

option(GEMM_BUILD_TORCH_XPU "Build an opt-in operator for the installed PyTorch XPU" OFF)
if(GEMM_BUILD_TORCH_XPU)
    add_subdirectory(pytorch)
endif()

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
    add_test(NAME gpu-block-io-tails COMMAND gemm bench --algorithm block_io
        --shape 23,32,19 --tile 8 --repeats 10 --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    add_test(NAME gpu-block-io-store-tails COMMAND gemm bench --algorithm block_io_store
        --shape 17,31,19 --shape 19,17,20 --shape 20,20,20 --repeats 10
        --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    add_test(NAME gpu-advanced-pipeline COMMAND gemm bench --algorithm block_advanced --schedule pipeline
        --shape 19,17,23 --shape 23,32,19 --shape 31,47,33 --repeats 10
        --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    add_test(NAME gpu-advanced-prefetch COMMAND gemm bench --algorithm block_advanced --schedule prefetch_two
        --shape 31,97,33 --tile 32 --repeats 10 --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    add_test(NAME gpu-split-k COMMAND gemm bench --algorithm split_k --shape 1,17,64 --shape 3,103,35
        --repeats 10 --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    add_test(NAME gpu-shared COMMAND gemm bench --algorithm block_advanced --schedule pipeline
        --shape 19,17,23 --memory shared --repeats 10 --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    add_test(NAME gpu-xmx-probe COMMAND gemm xmx-probe --skip-unavailable)
    add_test(NAME gpu-strassen-packed COMMAND gemm bench --algorithm strassen
        --shape 2,2,2 --shape 34,34,34 --repeats 10
        --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    add_test(NAME gpu-strassen-batched-replay COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/strassen_replay.sh"
        "$<TARGET_FILE:gemm>" "${CMAKE_CURRENT_BINARY_DIR}")
    foreach(plan IN ITEMS strassen_grouped strassen_vector)
        add_test(NAME gpu-${plan} COMMAND gemm bench --algorithm ${plan}
            --shape 34,34,34 --shape 128,128,128 --repeats 10
            --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    endforeach()
    foreach(plan IN ITEMS strassen_fused strassen_hybrid strassen_local strassen_local_packed)
        add_test(NAME gpu-${plan} COMMAND gemm bench --algorithm ${plan}
            --shape 66,72,80 --repeats 10
            --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    endforeach()
    add_test(NAME gpu-winograd-tails COMMAND gemm bench --algorithm winograd
        --shape 1,1,1 --shape 35,67,19 --shape 65,64,64 --repeats 10
        --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    add_test(NAME gpu-grouped-order-tails COMMAND gemm bench --algorithm block_advanced --geometry 2,8,2
        --row-group 4 --shape 161,33,95 --repeats 10
        --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    foreach(plan IN ITEMS pass_middle2 pass_middle4 split_coeff2 split_coeff4)
        add_test(NAME gpu-${plan} COMMAND gemm bench --algorithm ${plan}
            --shape 1,1,1 --shape 17,35,19 --repeats 10
            --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
        set_tests_properties(gpu-${plan} PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 45)
    endforeach()
    add_test(NAME gpu-pass_middle2_local COMMAND gemm bench --algorithm pass_middle2_local
        --geometry 2,8,2 --tile 32 --schedule pipeline --shape 35,96,48 --shape 17,32,16
        --repeats 10 --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    add_test(NAME gpu-split_coeff2_local COMMAND gemm bench --algorithm split_coeff2_local
        --geometry 2,4,1 --tile 16 --schedule prefetch --row-group 4 --shape 35,64,48 --shape 67,96,80
        --repeats 10 --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    add_test(NAME gpu-strassen-grouped-order COMMAND gemm bench --algorithm strassen_grouped
        --geometry 3,4,1 --tile 16 --row-group 4 --shape 130,130,130
        --repeats 10 --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    foreach(plan IN ITEMS strassen_panel strassen_panel_batch winograd_panel_batch)
        add_test(NAME gpu-${plan} COMMAND gemm bench --algorithm ${plan}
            --shape 130,70,82 --shape 160,64,96 --panel-rows 13 --geometry 2,8,2 --tile 16
            --row-group 4 --plane-pad-lines 1 --repeats 10
            --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
        set_tests_properties(gpu-${plan} PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 45)
    endforeach()
    add_test(NAME gpu-strassen-panel-grid COMMAND gemm bench --algorithm strassen_panel_grid
        --shape 130,96,158 --shape 160,64,192 --panel-rows 21 --panel-cols 33 --geometry 2,8,2 --tile 16
        --row-group 4 --repeats 10 --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    add_test(NAME gpu-strassen-panel-block-io COMMAND gemm bench --algorithm strassen_panel_block_io
        --shape 130,64,96 --shape 160,96,64 --panel-rows 21 --geometry 2,8,2 --tile 16
        --plane-pad-lines 4 --repeats 10 --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    set_tests_properties(gpu-strassen-panel-grid gpu-strassen-panel-block-io
        PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 45)
    foreach(plan IN ITEMS packed_fp32 xmx_bf16x6 xmx_fp16x3)
        add_test(NAME gpu-${plan} COMMAND gemm bench --algorithm ${plan}
            --shape 33,35,49 --shape 64,64,64 --geometry 2,8,2
            --pitch-pad-lines 1 --row-group 4 --repeats 10
            --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
        set_tests_properties(gpu-${plan} PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 45)
    endforeach()
    add_test(NAME gpu-packed-b-fp32 COMMAND gemm bench --algorithm packed_b_fp32
        --shape 33,48,49 --geometry 2,8,2 --pitch-pad-lines 1 --repeats 10
        --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    set_tests_properties(gpu-packed-b-fp32 PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 45)
    add_test(NAME gpu-xmx-guarded COMMAND gemm bench --algorithm xmx_fp16x3_guarded
        --shape 35,67,49 --shape 64,128,64 --geometry 2,8,2 --stress-operand-range --repeats 10
        --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    add_test(NAME gpu-xmx-tileguard COMMAND gemm bench --algorithm xmx_fp16x3_tileguard
        --shape 35,67,49 --shape 64,128,64 --shape 9,8208,32 --geometry 2,16,2 --pitch-pad-lines 1 --row-group 4
        --stress-localized-range --repeats 10 --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    add_test(NAME gpu-xmx-tileguard-io COMMAND gemm bench --algorithm xmx_fp16x3_tileguard_io
        --shape 35,67,49 --shape 35,68,49 --shape 35,67,52 --shape 4,5,4 --shape 7,3,16 --geometry 2,8,2
        --stress-localized-range --repeats 10 --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    set_tests_properties(gpu-xmx-guarded gpu-xmx-tileguard gpu-xmx-tileguard-io
        PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 45)
    set_tests_properties(gpu-pass_middle2_local gpu-split_coeff2_local gpu-strassen-grouped-order
        PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 45)
    add_test(NAME gpu-autoresearch COMMAND gemm tune --adaptive --shape 64,64,64
        --max-candidates 12 --budget-seconds 25 --repeats 10 --validation-seed 6381
        --save-plan "${CMAKE_CURRENT_BINARY_DIR}/ctest-adaptive.plan"
        --feedback "${CMAKE_CURRENT_BINARY_DIR}/ctest-tuning.jsonl"
        --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable)
    set_tests_properties(gpu-strassen-packed gpu-strassen-batched-replay gpu-probe gpu-vector-add gpu-naive-smoke gpu-tiled-8-smoke
        gpu-strassen_grouped gpu-strassen_vector gpu-strassen_fused gpu-strassen_hybrid gpu-strassen_local
        gpu-strassen_local_packed gpu-winograd-tails gpu-grouped-order-tails gpu-autoresearch
        gpu-block-io-tails gpu-block-io-store-tails gpu-advanced-pipeline gpu-advanced-prefetch
        gpu-split-k gpu-shared gpu-xmx-probe gpu-tiled-16-smoke gpu-tiled-32-smoke gpu-tune-and-replay-tails PROPERTIES
        LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 45)
endif()
