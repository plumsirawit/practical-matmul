if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(FATAL_ERROR "The PyTorch XPU adapter requires the matching Intel SYCL compiler (icpx).")
endif()

find_package(Python3 COMPONENTS Interpreter REQUIRED)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
            "import pathlib, torch; print(pathlib.Path(torch.__file__).parent); print(int(torch.compiled_with_cxx11_abi()))"
    RESULT_VARIABLE probe_status OUTPUT_VARIABLE probe_output ERROR_VARIABLE probe_error
    OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT probe_status EQUAL 0)
    message(FATAL_ERROR "Could not import PyTorch with ${Python3_EXECUTABLE}: ${probe_error}")
endif()
string(REPLACE "\n" ";" probe_output "${probe_output}")
list(GET probe_output 0 torch_root)
list(GET probe_output 1 torch_cxx11_abi)
find_path(torch_include torch/library.h PATHS "${torch_root}/include" NO_DEFAULT_PATH REQUIRED)
foreach(lib torch_cpu c10 torch_xpu c10_xpu)
    find_library(${lib}_library NAMES ${lib} PATHS "${torch_root}/lib" NO_DEFAULT_PATH REQUIRED)
endforeach()

set_target_properties(gemm_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(practical_matmul_xpu MODULE xpu_operator.cpp)
target_include_directories(practical_matmul_xpu SYSTEM PRIVATE "${torch_include}")
target_compile_options(practical_matmul_xpu PRIVATE -fsycl -Wall -Wextra -Wpedantic)
target_link_options(practical_matmul_xpu PRIVATE -fsycl)
# gemm_core passes std::string across this boundary.
target_compile_definitions(gemm_core PUBLIC _GLIBCXX_USE_CXX11_ABI=${torch_cxx11_abi})
target_link_libraries(practical_matmul_xpu PRIVATE gemm_core "${torch_cpu_library}" "${c10_library}"
    "${torch_xpu_library}" "${c10_xpu_library}")

add_executable(tune-prepared tune_prepared.cpp)
target_compile_options(tune-prepared PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(tune-prepared PRIVATE gemm_core)
