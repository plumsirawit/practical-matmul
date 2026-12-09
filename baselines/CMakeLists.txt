if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(FATAL_ERROR "GEMM_BUILD_BASELINES uses Intel's SYCL C++ compiler (icpx). Use a separate build directory.")
endif()

find_package(MKL CONFIG QUIET HINTS /opt/intel/oneapi/mkl/latest)
find_package(dnnl 3.11 CONFIG QUIET)
add_executable(gemm-compare compare.cpp)
target_link_libraries(gemm-compare PRIVATE gemm_core)
target_compile_options(gemm-compare PRIVATE -fsycl -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
target_link_options(gemm-compare PRIVATE -fsycl)

if(TARGET MKL::MKL_SYCL::BLAS)
    target_link_libraries(gemm-compare PRIVATE MKL::MKL_SYCL::BLAS)
    target_compile_definitions(gemm-compare PRIVATE GEMM_HAS_ONEMKL=1 GEMM_MKL_VERSION="${MKL_VERSION}")
    set(has_mkl TRUE)
else()
    message(STATUS "oneMKL baseline unavailable: oneMKL SYCL BLAS CMake target was not found")
endif()

if(TARGET DNNL::dnnl AND DNNL_GPU_RUNTIME MATCHES "^(SYCL|DPCPP)$" AND DNNL_GPU_VENDOR STREQUAL "INTEL")
    target_link_libraries(gemm-compare PRIVATE DNNL::dnnl)
    target_compile_definitions(gemm-compare PRIVATE GEMM_HAS_ONEDNN=1)
    set(has_dnnl TRUE)
else()
    message(STATUS "oneDNN baseline unavailable: an Intel GPU oneDNN build with the SYCL runtime is required")
endif()

if(has_mkl)
    add_executable(blas-level12-compare level12_compare.cpp)
    target_link_libraries(blas-level12-compare PRIVATE gemm_core MKL::MKL_SYCL::BLAS)
    target_compile_options(blas-level12-compare PRIVATE -fsycl -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
    target_link_options(blas-level12-compare PRIVATE -fsycl)
    if(has_dnnl)
        target_link_libraries(blas-level12-compare PRIVATE DNNL::dnnl)
        target_compile_definitions(blas-level12-compare PRIVATE GEMM_HAS_ONEDNN=1)
    endif()
endif()

if(BUILD_TESTING AND (has_mkl OR has_dnnl))
    set(requirement)
    if(has_mkl AND has_dnnl)
        set(requirement --require-all)
    endif()
    add_test(NAME gpu-external-baselines COMMAND gemm-compare --suite smoke --repeats 10
        --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable ${requirement})
    add_test(NAME gpu-fused-transfer-baselines COMMAND gemm-compare --suite smoke --repeats 10
        --fused-raw-transfers --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl" --skip-unavailable ${requirement})
    set_tests_properties(gpu-external-baselines gpu-fused-transfer-baselines PROPERTIES LABELS gpu
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 90 ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:gpu")
    if(GEMM_HAS_IMMEDIATE_SUBMIT)
        add_test(NAME gpu-immediate-transfer-baselines COMMAND gemm-compare --suite smoke --repeats 10
            --immediate-raw-submit --fused-raw-transfers --results "${CMAKE_CURRENT_BINARY_DIR}/ctest.jsonl"
            --skip-unavailable ${requirement})
        set_tests_properties(gpu-immediate-transfer-baselines PROPERTIES LABELS gpu
            SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 90 ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=level_zero:gpu")
    endif()
endif()
