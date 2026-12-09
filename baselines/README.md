# External GPU GEMM baselines

`gemm-compare` measures the raw Level Zero naive kernel, an optional saved optimizer plan, Intel oneMKL SYCL BLAS, and standalone oneDNN GPU MatMul. Both libraries use the same Intel GPU through a SYCL Level Zero queue. The comparator queries the queue's native Level Zero device and matches its type, PCI vendor and device ID, and UUID against the device selected by the core. The regular `gemm` executable builds without either library or SYCL.

oneMKL uses row-major SGEMM with no transposition, alpha 1, beta 0, and explicit `compute_mode::standard`. oneDNN binds contiguous `ab` FP32 inputs and output to its MatMul primitive with strict floating-point and accumulation modes and a preallocated, user-managed scratchpad. Any work the library needs with those descriptors stays inside the measured call. The default comparison treats missing backends as unavailable and `--require-all` makes that condition a test failure. [oneMKL compute modes](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-dpcpp/2025-1/compute-modes.html) · [oneDNN build options](https://uxlfoundation.github.io/oneDNN/dev_guide_build_options.html)

## Local build

First check the CMake package and library runtime. The tested system `onednn 3.11.3-1` exports `DNNL_GPU_RUNTIME=NONE`. Any Intel GPU SYCL build of oneDNN 3.11 or newer can be provided through `dnnl_DIR`. The measurements used an isolated build of the same release, configured as follows.

```sh
mkdir -p build-onednn
curl --fail --location --output build-onednn/oneDNN-v3.11.3.tar.gz \
  https://codeload.github.com/uxlfoundation/oneDNN/tar.gz/refs/tags/v3.11.3
printf '%s  %s\n' 7293a85e146c2710dcf4f7257fdebb91020004cf1627c8de684b814c2498c81a \
  build-onednn/oneDNN-v3.11.3.tar.gz | sha256sum -c
tar -xzf build-onednn/oneDNN-v3.11.3.tar.gz -C build-onednn
cmake -S build-onednn/oneDNN-3.11.3 -B build-onednn/sycl -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/opt/intel/oneapi/compiler/latest/bin/icx \
  -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/latest/bin/icpx \
  -DCMAKE_INSTALL_PREFIX="$PWD/build-onednn/install" \
  -DDNNL_GPU_RUNTIME=SYCL -DDNNL_GPU_VENDOR=INTEL -DDNNL_CPU_RUNTIME=NONE \
  -DDNNL_ENABLE_WORKLOAD=INFERENCE -DDNNL_ENABLE_PRIMITIVE=MATMUL \
  -DDNNL_ENABLE_PRIMITIVE_GPU_ISA=XE2 -DONEDNN_BUILD_GRAPH=OFF \
  -DDNNL_BUILD_TESTS=OFF -DDNNL_BUILD_EXAMPLES=OFF
cmake --build build-onednn/sycl --parallel 3
cmake --install build-onednn/sycl

cmake -S . -B build-baselines -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/latest/bin/icpx \
  -DGEMM_BUILD_BASELINES=ON -DMKL_THREADING=sequential \
  -Ddnnl_DIR="$PWD/build-onednn/install/lib/cmake/dnnl"
cmake --build build-baselines --parallel 2
ctest --test-dir build-baselines -R gpu-external-baselines --output-on-failure
```

The install prefix is inside the workspace. Adjust the compiler paths and set `MKL_DIR` if the Intel kit is elsewhere. The printed CMake configuration and the result records identify which optional backends were available.

## Measure

The predeclared comparison uses the four quick shapes from Milestone 2, with `513,257,519` as the stretch target for a 10% improvement over the fastest external median. The raw Level Zero optimized choices are frozen to the saved plans from quick run A. For `512,512,512` the saved choice is naive, so one series represents both.

```bash
mapfile -t saved < <(jq -r 'select(.stage == "selection") | .selection.saved_plan' \
  results/milestone-2-quick-a.jsonl)
for round in 1 2 3; do
    args=()
    for offset in "${!saved[@]}"; do
        i=$(( (offset + round - 1) % ${#saved[@]} ))
        args+=(--plan "${saved[i]}")
    done
    ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0 timeout -k 5s 120s \
      ./build-baselines/baselines/gemm-compare "${args[@]}" --require-all \
      --warmups 10 --repeats 100 --round "$round" --results results/milestone-3.jsonl
done
```

The executable checks every output on the original six held-out cases and the separate performance input. All methods use explicit device allocations and pinned host staging. Each timing round shuffles and interleaves the methods. The resident timer starts before the runtime or library call and stops after completion. The end-to-end timer includes upload, execution, and download, with each phase synchronized. Setup, reference generation, staging into pinned buffers, and verification are outside both timers. Native setup and oneDNN primitive creation are logged separately. First-use library initialization can appear in validation timings before warmup. The primary comparison includes each API's host submission and synchronization overhead.

Use library verbose flags only in a separate diagnostic run. The tested benchmarks use quiet execution. Each JSONL row preserves the method, version, backend, raw timings, correctness, and hardware and power snapshots. `--shape N,M,P` and `--suite smoke` also support a comparison against the naive kernel alone. The scripts and command examples use a process timeout because the external SYCL queue wait has no timeout argument.

Use one or more `--reference-plan PATH` options to interleave saved plans for a comparison shape. The first distinct reference is labeled `level-zero-previous`, followed by `level-zero-reference-2` and subsequent numbers. Identical compiled plans share a series. The native device memory budget includes the scratch buffers of all live plans. The default device and host caps are 512 MiB each and can be set with `--gpu-limit-mib` and `--host-limit-mib`. [Classical and Strassen matched comparison](../results/milestone-5/README.md)

For a comparison of optimized kernels under sustained load, pass `--no-naive` with a saved optimized `--plan` for each shape. This keeps the interleaved vendor and raw Level Zero comparison and removes the high-duration naive series from the workload. The JSONL records expose `naive_included`.

Use `--compare-shared` to interleave the selected raw Level Zero plan with the same plan using shared allocations. The shared row reports resident measurements and leaves copy-based end-to-end fields empty. [Milestone 4 matched comparison](../results/milestone-4/README.md)

Use `--fused-raw-transfers` to submit the Level Zero upload, execution, and download as one reusable command list. This changes the native end-to-end path only. The resident measurements still use a compute-only list, and the vendor methods still time synchronized phases. `--performance-pattern localized-range`, `operand-range`, and `coherent-rounding` select a non-default input for the performance samples after the normal held-out checks. [XMX and submission experiments](../results/autoresearch/2026-12-09/README.md)

`--immediate-raw-submit` appends the same closed command lists through the Level Zero immediate API and synchronizes the immediate list. It requires a Level Zero 1.16 or newer driver and a loader exposing the append API. `--onednn-fpmath tf32` and `--onednn-fpmath any` opt into oneDNN's conversion policies. Both preserve strict accumulation and the same reference checks. [oneDNN floating-point math modes](https://uxlfoundation.github.io/oneDNN/v3.11/group_dnnl_api_fpmath_mode.html)

`blas-level12-compare` uses the same GPU identity checks for oneMKL Level 1 and Level 2 and oneDNN GEMV via strict FP32 MatMul. Pass `--structured` after the output path, seed, and repeat count to compare GER, SYMV, TRMV, and TRSV with oneMKL. [Replay commands and laptop results](../pytorch/LEVEL12.md)
