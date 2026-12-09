# Intel Arc GEMM Autoresearch

**Project specification for Codex — v0.1, 9 December 2026**

## 1. Objective

Build a small, reproducible research platform for discovering fast matrix multiplication implementations on one specific laptop GPU. The long-term research object is a C++ optimization engine

\[
E:(N,M,P)\longmapsto A_{N,M,P},
\]

where the output is a compiled GPU execution plan that computes `Z = X Y` for arbitrary admissible inputs `X ∈ R^(N×M)` and `Y ∈ R^(M×P)`. Optimize measured execution latency subject to correctness, a memory budget, and a bounded search budget. Compilation and tuning costs are recorded separately from steady-state execution.

The initial objective is **not** to invent a new GPU driver. Own the optimizer, kernel generation, execution planning, allocation policy, benchmarking, and eventually the algebraic algorithms, while reusing the Intel driver/compiler infrastructure through the Level Zero API. The production execution path must use raw Level Zero calls, not SYCL, OpenCL host APIs, Triton, PyTorch, or a prebuilt GEMM library. OpenCL C is acceptable as a *kernel source language* compiled offline to a Level Zero-compatible module.

For v0.1, GEMM means FP32, row-major, contiguous, non-transposed `C = A B` (equivalently alpha=1, beta=0), with FP32 outputs. General alpha/beta, leading dimensions, batched GEMM, other precisions and sparse formats are later extensions. Keep the distinction between this restricted GEMM and full BLAS GEMM explicit.

## 2. Target environment (reported by project owner)

| Property | Reported value |
|---|---|
| OS | CachyOS Linux, x86-64 |
| Kernel | `7.3.7-2-cachyos` |
| GPU | Intel Core Ultra 200V Series Arc Graphics 130V/140V (Lunar Lake) |
| PCI ID | `8086:64a0`, revision `04` |
| PCI address | `00:02.0` |
| Subsystem | Lenovo `17aa:2339` |
| Kernel driver | `xe` |
| Render node | `/dev/dri/renderD128` (reported accessible) |
| Level Zero loader | `/usr/lib/libze_loader.so` and `.so.1` |
| Intel Level Zero driver | `/usr/lib/libze_intel_gpu.so` and `.so.1` |
| Intel Graphics Compiler | `/usr/lib/libigc.so` and `.so.2` |
| Tools on PATH | `ocloc`, `clinfo`, `clang`, `cmake` |
| OpenCL loaders | system and oneAPI paths both present; not needed for host execution |
| `sycl-ls` | not reported on PATH; not a requirement |

Important: this is an integrated GPU with shared physical system memory, not a discrete GPU with an independent 16 GiB VRAM pool. Do not infer an exact GPU SKU, XMX throughput, memory capacity, supported subgroup sizes, or usable allocation budget from the PCI marketing name. Query the actual device and record the results. Level Zero device allocations and host/shared allocations can still have different placement, caching and access behavior even with unified physical memory.

All performance conclusions are specific to this laptop, driver/compiler version, power state and benchmark. Do not generalize to datacenters. Do not modify kernel drivers, issue direct DRM ioctls, alter firmware, require root, overclock, or change power settings automatically.

## 3. First task for Codex: inspect the environment

Inspect the existing repository before creating or overwriting files. Check dependencies without assuming that an installed shared library implies that the development headers are present. Use the existing toolchain where possible.

```sh
lspci -nnk | grep -EA4 'VGA|3D|Display'
uname -r
ls -l /dev/dri/
ldconfig -p | grep -E 'ze_loader|ze_intel|libigc|OpenCL'
command -v ocloc clang cmake c++
cmake --version
c++ --version
ocloc --help
# On Arch-derived distributions, inspect installed package ownership:
pacman -Qo /usr/lib/libze_loader.so /usr/bin/ocloc
# Check candidate header location; CMake should also support custom paths.
test -f /usr/include/level_zero/ze_api.h && echo 'Level Zero headers found'
```

Check `ocloc` help and its device-target discovery commands (as supported by the installed version), rather than hard-coding an unverified Lunar Lake target alias. Determine whether it can emit a native device binary or SPIR-V compatible with the installed driver. A typical native compilation flow is `ocloc compile -file <kernel.cl> -device <verified-target> -output <name>`; confirm actual options and output filenames locally. If choosing SPIR-V, use a supported OpenCL C → SPIR-V toolchain (possibly `ocloc`, or Clang plus a compatible translator); do not assume ordinary Clang alone emits usable SPIR-V. Document the working exact command in the repository.

Build a minimal C++ device probe linking the installed `ze_loader`. Enumerate drivers and devices with `zeInit`, `zeDriverGet`, `zeDeviceGet`, `zeDeviceGetProperties` and select the intended Intel GPU by vendor/device ID where possible. Record device name, UUID, driver/API versions, compute and memory properties, module capabilities, queue groups, supported subgroup sizes, maximum workgroup size, shared local memory limits, timestamp properties and maximum allocation size. Prefer explicit device selection; do not silently choose a CPU or unrelated accelerator. Probe optional features before using them.

If dependencies are missing, report them and give installation instructions appropriate to the actual package versions. Do not install or upgrade system packages without the owner's approval.

## 4. Architecture

```text
C++ optimization engine E
    |  shape, dtype, hardware properties, search budget
    v
Candidate generator / kernel source generator
    |  algorithm + tile/launch/layout parameters
    v
Module compiler and on-disk cache (ocloc / IGC / Level Zero)
    |  native binary or SPIR-V, metadata
    v
Execution plan A
    |  buffers, scratch, dispatches, dependencies
    v
C++ Level Zero runtime
    |  allocation, submission, synchronization, profiling
    v
Intel GPU (xe driver)
    ^
Benchmark + independent correctness verifier + experiment log
    |  pass/fail, latency, error, scratch usage, compile/search cost
    +----------------------------> E
```

Use C++20 and CMake. All high-level orchestration, candidate generation, autotuning, CPU references and the benchmark runner should be C++ initially. A shell script for development is acceptable; Python is not required. Prefer the standard library; keep dependencies minimal. Use RAII, checked return codes with readable error context, explicit ownership, and deterministic resource destruction. Do not let exceptions escape destructors. No need for a custom IR language or JIT infrastructure in the first milestone.

Suggested repository structure (adapt if a repository already exists):

```text
.
├── PROJECT.md
├── README.md
├── CMakeLists.txt
├── include/gemm/
│   ├── device.hpp
│   ├── runtime.hpp
│   ├── compiler.hpp
│   ├── plan.hpp
│   ├── optimizer.hpp
│   └── benchmark.hpp
├── src/
│   ├── device.cpp
│   ├── runtime.cpp
│   ├── compiler.cpp
│   ├── plan.cpp
│   ├── optimizer.cpp
│   ├── reference.cpp
│   ├── benchmark.cpp
│   └── main.cpp
├── kernels/
│   ├── vector_add.cl
│   ├── naive_gemm.cl
│   └── tiled_gemm.cl
├── tests/
├── benchmarks/
│   └── shapes.csv
└── results/                     # generated logs; do not commit large binaries
```

### 4.1. Proposed abstractions

These are illustrative signatures, not a rigid API contract. Adapt them to avoid circular ownership and excessive boilerplate.

```cpp
struct Shape { uint32_t n, m, p; };
struct Candidate {
    std::string algorithm;       // naive, tiled, later strassen, ...
    uint32_t tile_n, tile_m, tile_p;
    uint32_t group_x, group_y;
    // More parameters as implemented: vector width, unroll, recursion, ...
};
struct SearchBudget {
    size_t max_candidates;
    std::chrono::seconds max_wall_time;
    size_t max_scratch_bytes;
};
// Owns compiled modules and a reusable execution schedule.
// May contain multiple kernels, scratch buffers, and dependency edges.
class ExecutionPlan;
class Runtime;
class Optimizer {
public:
    ExecutionPlan compile(Shape shape, SearchBudget budget);
};
```

Represent execution plans as an ordered list of dispatches initially, with explicit dependencies and scratch requirements. E may select an algorithm family, compile variants and choose the fastest verified candidate. Later, support a DAG and concurrent scheduling. The shape-specialized plan may use compile-time constants for dimensions, tile sizes, strides and tail handling, but it must never specialize to the actual input matrix values. Do not recompile, allocate or tune inside timed execution unless reporting a separately labeled cold-start metric.

### 4.2. Level Zero runtime

Use `<level_zero/ze_api.h>` and link `ze_loader`. Implement:

- Device discovery and explicit selection; context and compute queue creation, choosing the actual compute queue group ordinal and valid index.
- Device allocations with `zeMemAllocDevice`; use host allocation or ordinary host staging as supported. Also expose a separate shared-allocation experiment (`zeMemAllocShared`) later. Track scratch size and free buffers after all work completes.
- Module loading through `zeModuleCreate` with the appropriate `ZE_MODULE_FORMAT_IL_SPIRV` or `ZE_MODULE_FORMAT_NATIVE`. Capture and report module build logs, including failures. Destroy the build-log handle when appropriate.
- Kernel creation, argument setting, validated workgroup size and dispatch group count (`ceil_div`); avoid confusing work-item count with workgroup count. Check all products/byte counts for overflow.
- Command lists, barriers/events and queue submission. Begin with one compute queue and sequential execution, explicit memory ordering, and `zeCommandQueueSynchronize`; do not introduce multiple queues until correctness is stable.
- Timestamp events for profiling (see section 6), event reset/reuse only after completion, and bounded waits/error handling. Release command lists, kernels, modules, events, allocations, queue and context in valid order.
- Reusable buffers and command lists for steady state. Track which parts of submission preparation occur outside vs inside timing; compare like with like.

### 4.3. Compiler and cache

Start with fixed `.cl` kernel files and configurable `#define`s or generated source. Invoke the installed compiler using safely constructed process arguments, not shell interpolation of arbitrary strings. Capture exit code, logs and output. Use a private build/cache directory and temporary files, with atomic publication of successfully built artifacts.

Cache keys should include kernel source content, shape, specialization parameters, compilation flags, compiler version, target device identity and relevant driver/module format version. Treat a cache miss/build failure as a recorded candidate outcome; do not replace a failed build with an unrelated binary. Distinguish offline compile time, module creation/build time, cache-hit status and total search time.

## 5. Benchmark contract and correctness

For each shape, generate deterministic testcases before tuning. Keep tuning data separate from final validation data. The benchmark/verifier and test configuration should be protected from optimizer modifications; if an AI agent is later allowed to generate candidate code, do not expose final test seeds to that agent. Random testing is not a formal proof of correctness.

```text
for each shape s = (N, M, P):
    prepare reproducible tuning inputs and independent CPU references
    E searches legal candidates using only the tuning inputs
    reject any candidate that fails correctness or resource constraints
    A = E's selected compiled execution plan
    prepare independent validation inputs and references
    allocate persistent GPU inputs, output, and scratch
    warm up A (untimed, with synchronization)
    for each validation testcase:
        upload X, Y and ensure upload completed
        time the complete GPU-resident execution plan A
        synchronize and record latency
        download Z outside the primary timer
        verify Z against independent W outside the timer
        reject A if verification fails
    report raw samples, summary, metadata and compile/search costs
```

Do not time CPU reference computation, random number generation, allocation, uploading/downloading or verification in the primary metric. Keep a second end-to-end metric that explicitly includes the required upload, execution, synchronization and download, but excludes verification. Preallocated buffers are allowed in both steady-state modes. Record whether allocation/transfer copies are actual operations or shared-memory accesses.

### Correctness requirements

- Generate inputs with a documented deterministic PRNG and seed; use separate seed ranges for tuning, held-out validation, and performance data. Use small integer-valued FP32 inputs (e.g. -2 to 2) where exact representability is guaranteed for classical multiplication under the tested bounds, and compare exactly to an int64 CPU reference converted to FP32. Do not assume arbitrary recursive intermediates are exact; verify their bounds or report numerical failures.
- For general FP32 inputs, accumulate a separate CPU reference in FP64 (no candidate code reuse), with deterministic reduction order. Test random dense inputs, zeros, identity-like inputs, signed values, cancellation, rectangular shapes, and dimensions not divisible by workgroup/tile sizes. Include multiple independent inputs per shape. Initially restrict inputs to finite, moderate magnitudes and no NaN/Inf; explicitly document domain.
- Freeze a numerical acceptance policy before tuning. For bounded random inputs, an example starting criterion is per-entry `abs(Z-W) <= 1e-5 + 1e-5 * sum_k abs(X_ik*Y_kj)` using FP64 scale accumulation. This is a proposed project tolerance, not a universal IEEE or BLAS guarantee; validate its suitability for the specified workloads and revise only as a documented benchmark version change, never to admit a failing candidate. Record maximum absolute error and maximum scaled error; reject nonfinite outputs for the finite test domain. Report stricter numerical diagnostics if useful. For near-zero sums the cancellation-aware bound matters.
- Keep compiler flags fixed and documented (no relaxed math or lower-precision multiplication by default); verify exact and floating modes separately. If permitting fast-math or lower precision later, label as separate numerical contract and compare with equivalent baselines.
- Initialize/poison the output before correctness runs so missed writes are visible. Ensure initialization is outside timed compute when used only for verification; if a plan needs zeroing, include that zeroing inside the plan timing. Test repeated runs with changed inputs and reused buffers. No cached outputs, test-specific code, CPU fallback disguised as GPU compute, or approximate results outside tolerance.
- Large shapes make CPU references expensive. Generate/cache references once per seed/shape, use a trustworthy CPU BLAS if available with a sufficiently accurate reference mode, and document any reduced sample counts. Full reference checks are required for acceptance of reported results; randomized projections may supplement but not replace them. Do not benchmark unnecessarily large workloads before the smoke tests pass.

## 6. Measurement methodology

**Primary metric:** median elapsed GPU-resident plan latency, using host `std::chrono::steady_clock` around submission and completion synchronization, with already-resident input and preallocated output/scratch. Include all dispatches, barriers, transformations, scratch initialization and dependencies required to produce the final matrix. This gives a comparable complete-plan latency even when future algorithms contain many kernels. Define and keep command-list preparation policy fixed across candidates; include per-invocation preparation if required to run the plan. Reusable setup may be excluded if truly reusable.

**Secondary metrics:** GPU kernel event durations; device timeline plan span where supported and correctly measured; end-to-end latency; optional batched throughput for very small shapes. Do not sum overlapping kernel durations as if they were elapsed plan latency. Single-kernel timestamps omit submission overhead and are not interchangeable with the primary metric.

Use `ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP`, attach events to launches, synchronize before `zeEventQueryKernelTimestamp`, and convert counter deltas using the actual reported properties. Handle wraparound with `kernelTimestampValidBits` and avoid undefined 64-bit shifts. With `ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2` the `timerResolution` value is a frequency in Hz; older property versions have different documented semantics. Read the installed header/spec and test conversion. Report both context-active vs global-wall device timestamps clearly if collected. Keep profiling overhead consistent or measure profiling separately; verify timestamp duration against host elapsed time as a sanity check, not as exact equality.

Defaults (configurable, log actual settings): 5 untimed warmups, at least 10 measured repetitions per final candidate for ordinary shapes (prefer 30 for meaningful distributions), at least 3 independent inputs for final correctness, median/p10/p90/min and raw latency samples. Increase repeats when latency is noisy; separately label throughput batching for short kernels. Tune with cheaper preliminary samples, then remeasure finalists interleaved in randomized order to reduce winner's curse and temperature/frequency bias. Use bounded search time and repeat complete runs before claiming a speedup. Do not silently drop slow samples.

On this integrated laptop GPU, record AC/battery status if available, power profile, thermal state/frequencies when accessible without privilege, background load, date, kernel/driver/compiler version and git revision. Run on AC and an otherwise idle machine when practical; do not automatically manipulate power settings. Record that host and GPU contend for memory bandwidth. Avoid sustained runaway workloads; allow cancellation and bounded candidate timeouts, stop on device loss or allocation failures, and do not repeatedly retry a wedged driver.

Report effective classical-equivalent throughput as `2*N*M*P / seconds / 1e9` GFLOP/s. For Strassen or other fast algorithms, label it **effective GEMM throughput**, not actual operations executed. Report speedup as `baseline_median / candidate_median` with identical shape, datatype, output semantics, memory mode and timing boundary. Do not claim statistical significance from a single run.

## 7. Candidate algorithms and research progression

### Milestone 0 — Device and vector-add smoke test

Create CMake build, device probe, and a real GPU vector-add kernel. Verify results, check error paths and run a timestamp test if supported. Confirm hardware execution on the intended device. Document exact compilation and execution steps. If hardware is unavailable to the coding agent, implement/build host tests and clearly mark GPU tests not run; never fabricate performance numbers.

### Milestone 1 — Naive GEMM and harness

A work-item computes one output, with bounds checks for nonmultiple dimensions. Map adjacent x work-items to adjacent output columns for contiguous row-major stores and B reads. Use checked sizes for host buffers and sufficiently wide device index arithmetic. Example kernel (adjust argument ABI and specialization as necessary):

```c
__kernel void gemm_naive(__global const float *X,
                         __global const float *Y,
                         __global float *Z,
                         const uint N, const uint M, const uint P) {
    const size_t j = get_global_id(0);
    const size_t i = get_global_id(1);
    if (i >= N || j >= P) return;
    float sum = 0.0f;
    for (uint k = 0; k < M; ++k)
        sum += X[i * (size_t)M + k] * Y[(size_t)k * P + j];
    Z[i * (size_t)P + j] = sum;
}
```

Establish reference verification, fixed seeds, benchmark timing and raw logs. Use the naive kernel as the first internal baseline, not as a serious state-of-the-art comparator.

### Milestone 2 — Tiled GEMM and optimizer E

Implement one or more tiled classical kernels with cooperative loads into workgroup-local memory, barriers and register accumulation. Handle tails by guarded loads and zero padding; all work-items must participate in barriers even when their output index is out of range. Initially use legal square tiles (e.g. 8 and 16) and test 32 only if hardware limits and workgroup resources permit; later decouple output tile and workgroup size. Validate local-memory bytes, group sizes, subgroup restrictions and compiler resource failures. Compare global memory coalescing, tile dimensions, work-per-thread, unrolling and optional transposition (include transposition cost unless it is part of a separately defined reusable-input experiment).

Implement deterministic grid/random search in C++: enumerate legal candidate parameters, build/cache modules, correctness-screen each candidate, benchmark viable candidates, revalidate and remeasure finalists, and select the best measured valid plan. Provide a fallback to the verified naive implementation if no optimized candidate passes; log the fallback. Bound candidate count, time and memory; preserve best-so-far results. Start with a small search space rather than LLM-generated arbitrary code.

### Milestone 3 — External performance baseline

Attempt a separate optional Intel-optimized GPU GEMM baseline using the available oneMKL/oneMath backend or another appropriate Intel GPU BLAS implementation. A SYCL-based comparison harness is allowed **only** for this external baseline, not for the project's own execution path. Verify it really runs on the same Intel GPU, does not fall back to CPU, uses equivalent FP32 numerical mode, and includes comparable timing boundaries. Row/column layout adapters or transpositions must be accounted for. If a compatible library/toolchain is missing, mark baseline unavailable; do not silently substitute a CPU benchmark or assert a speedup over an unmeasured library.

Initial research goal: demonstrate repeatable speedup over our naive baseline. Stretch: beat the external optimized GPU baseline by at least 10% on a predeclared shape/precision/workload with equivalent correctness; no promise that this is feasible.

### Milestone 4 — Advanced classical kernels (after MVP)

Investigate register blocking, vector loads, subgroup shuffles, prefetching, double buffering, layout optimization, and matrix hardware instructions/XMX where actually supported by this GPU and kernel compiler. Query capabilities and inspect generated code where possible. Keep FP32 vs FP16/BF16/TF32-style or other reduced-precision experiments separate. Investigate GPU shared/system-memory behavior and cache residency; use profiling tools if supported rather than assuming direct control of hardware caches. The runtime can control layout, traffic, local memory, scratch and scheduling, but hardware caches are not arbitrary software-managed buffers.

### Milestone 5 — Strassen and algebraic execution plans (after MVP)

For even square sizes, implement a one-level block Strassen plan with seven ordinary GEMMs and the required additions/subtractions/recombination, using the same verified tiled leaf. Include all operations and temporary traffic in plan timing. Start with sequential scheduling and bounded reusable scratch. Compare against the best classical plan at matched precision. Then extend to recursive depth selection, odd/rectangular tails, memory lifetime analysis, fused input transforms, fused output accumulation, and possibly concurrent branches. Avoid races from multiple writers to the same output tile. Track numerical error and peak memory as first-class metrics.

Later represent bilinear algorithms by coefficient tensors `U,V,W` and a lowering pass to additions, leaf multiplications and recombination. An independent exact small-size tensor-identity checker can validate a proposed bilinear decomposition algebraically, distinct from the numerical GPU correctness tests. This opens the way to mathematical algorithm discovery, not just kernel tuning. Do not implement speculative asymptotic fast multiplication algorithms in v0.1.

### Milestone 6 — AI autoresearch (after stable harness)

Expose a narrow candidate interface to an agent: candidate configuration or kernel files, bounded compile/run, structured results, and immutable benchmark contract. Use process isolation/resource limits appropriate to untrusted candidates; GPU device access is not a security sandbox. Avoid unrestricted code execution on the host, uncontrolled generated subprocesses and allowing the agent to modify the evaluator or reference outputs. Preserve git diffs and experiment lineage. Use algorithmic search first; consider an LLM proposing kernel/source changes only after reliable baseline experiments. No model training is required for the MVP.

## 8. Initial workload suite

Use a quick suite during development, then a larger predeclared research suite. Here `M` is the reduction dimension and `P` the output column count (not BLAS's conventional variable naming).

| N | M | P | Purpose | Suite |
|---:|---:|---:|---|---|
| 1 | 1 | 1 | Scalar and launch correctness | smoke |
| 3 | 5 | 7 | Irregular rectangular | smoke |
| 17 | 31 | 19 | Partial workgroups and tiles | smoke |
| 64 | 64 | 64 | Small square | smoke |
| 128 | 128 | 128 | Small GEMM / launch cost | quick |
| 256 | 256 | 256 | Small tuning workload | quick |
| 512 | 512 | 512 | Medium square | quick |
| 513 | 257 | 519 | Tile tails | quick |
| 1024 | 1024 | 1024 | Medium square | research |
| 2048 | 2048 | 2048 | Large square | research |
| 4096 | 4096 | 4096 | Recursive algorithm crossover | research |
| 4096 | 256 | 4096 | Short reduction dimension | research |
| 128 | 4096 | 4096 | Skinny output | research |
| 1 | 4096 | 4096 | Matrix-vector-like | research |
| 1000 | 1300 | 1700 | Nonmultiple rectangular | research |
| 8192 | 8192 | 8192 | Optional stress workload | opt-in |

Three FP32 matrices require `4*(N*M + M*P + N*P)` bytes, excluding references, staging and scratch. At 4096 square this is 192 MiB and at 8192 square it is 768 MiB. CPU reference cost grows cubically; large suites are opt-in. Set a conservative configurable memory limit (initial suggestion: 512 MiB of GPU buffers/scratch for the quick suite, subject to actual queried limits and free system memory); do not infer 16 GiB usable from marketing. Reject over-budget candidates before allocation. Also guard host/reference allocations and avoid storing all large cases simultaneously.

## 9. Command-line interface and reproducibility

Proposed interface (adapt implementation, document final commands):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/gemm probe
./build/gemm smoke
./build/gemm bench --shape 512,512,512 --algorithm naive --repeats 30
./build/gemm tune --shape 512,512,512 --max-candidates 12 --budget-seconds 120
./build/gemm bench --suite quick --algorithm best --results results/quick.jsonl
```

Use separate CTest labels for CPU-only vs GPU-dependent tests; report GPU tests skipped when device is unavailable and fail explicit smoke/benchmark commands rather than silently falling back. Support `--help`, deterministic seed, repeat count, candidate/search budget, scratch limit, compiler path, device selection and result path. Provide meaningful exit status for failures. Compile in Release for benchmarking and keep debug/sanitizer builds for CPU-side tests. Never claim GPU correctness or performance based solely on a successful host build.

Store one JSONL record per candidate/shape/run, with schema version, timestamp, git revision, shape, dtype/layout, GPU ID and relevant versions, algorithm/parameters, compile flags/cache key, seed or seed identifier, correctness status/error diagnostics, timing mode and raw samples, latency statistics, scratch/peak requested allocation bytes, effective throughput, compilation/search duration, and failure reason. Retain failed candidates for analysis. Include a run identifier and separate tuning vs validation stage. Store final selected plan configuration so it can be reproduced without retuning (subject to environment/cache compatibility).

## 10. MVP definition of done and instructions for Codex

The first implementation pass should aim for milestones 0–2, not the entire research roadmap.

1. Inspect existing code and toolchain; summarize what is actually installed and choose the simplest verified module compilation path.
2. Implement the device probe and real vector-add smoke test using Level Zero, then build and test before adding GEMM.
3. Implement naive FP32 GEMM, independent CPU reference, irregular-shape tests and a repeatable benchmark. Validate results before optimizing.
4. Implement a simple tiled kernel and a small deterministic C++ optimizer `E`; save the winning configuration and all candidate results.
5. Provide README build/run instructions, limitations, exact commands actually tested, and a small example result log if measured on the real GPU. Do not invent results.

Acceptance criteria:

- CMake builds the C++ code with the installed Level Zero SDK and verified kernel compiler path.
- The probe identifies the specified Intel GPU and does not accidentally use a different device.
- Vector-add and naive/tiled GEMM pass smoke and quick correctness tests, including irregular dimensions, signed inputs and repeated executions with new inputs.
- Candidate failures are rejected and reported; the optimizer returns a valid compiled plan or explicit failure/fallback.
- The timed region obeys the benchmark contract and includes full plan execution; raw samples and correctness outcomes are recorded.
- A fixed shape can be rerun with the saved plan, and results are reproducible within documented hardware variability.
- No root access, driver changes, CUDA, AMD, distributed compute, SYCL host dependency in the core, or external cloud services are required.

Stop at the smallest working, tested implementation. If execution is blocked by unavailable headers, driver features, compiler incompatibility or GPU access, report the exact blocker, commands and errors, and leave a clean runnable setup rather than expanding scope. A measured speedup is a research outcome, not a condition for honestly completing the initial infrastructure.

## 11. References and scope decisions

- Level Zero specification and programming guide: https://oneapi-src.github.io/level-zero-spec/level-zero/latest/core/PROG.html (consult the version matching installed headers; for example https://oneapi-src.github.io/level-zero-spec/level-zero/1.22.20/core/PROG.html for timestamp semantics).
- Level Zero loader and headers: https://github.com/oneapi-src/level-zero
- Intel compute runtime and `ocloc`: https://github.com/intel/compute-runtime
- Intel Graphics Compiler: https://github.com/intel/intel-graphics-compiler
- Intel PTI-GPU profiling examples: https://github.com/intel/pti-gpu and https://github.com/intel/pti-gpu/blob/master/chapters/device_activity_tracing/LevelZero.md
- Parallel Strassen communication research (later): https://arxiv.org/abs/1202.3173

The C++20 standard, FP32 initial contract, latency objective, suite, memory/search limits, candidate parameters and milestone order are proposed defaults, not measured hardware facts or requirements explicitly specified by the owner. They can be adjusted transparently before baselines are established. The hardware identification is from the owner's command output; actual device capabilities, available headers, exact compiler invocation and performance remain to be verified on the laptop.
