# Intel Arc GEMM research platform

C++20 implementation of milestones 0–2 in [PROJECT.md](PROJECT.md). The compiler uses OpenCL C as its kernel language and `ocloc` to produce native Intel binaries. The host side uses raw Level Zero for allocation, transfers, submission, synchronization, and profiling.

The operation is contiguous, row-major FP32 `C = A B`. Shape arguments are `N,M,P`, with inputs `N×M` and `M×P` and output `N×P`. The implementation targets finite, moderate inputs. The validated domain uses values in approximately `[-2,2]` and includes signed integers, dense FP32, zero and rectangular identity left operands, and cancellation. The exact test requires `4*M <= 2^24`. General BLAS alpha/beta, strides, transposition, batched GEMM, and other precisions are outside the current API.

## Build and run

Use a C++20 compiler, CMake 3.20 or newer, Intel's `ocloc`, Level Zero headers and loader, and an Intel GPU render node accessible to your account. On the tested CachyOS installation the relevant packages are `intel-compute-runtime`, `intel-graphics-compiler`, `level-zero-headers`, and `level-zero-loader`. CMake accepts `-DLEVEL_ZERO_INCLUDE_DIR=...`, `-DLEVEL_ZERO_LIBRARY=...`, and `-DOCLOC_EXECUTABLE=...` for custom paths.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/gemm probe
./build/gemm smoke
```

The default GPU selector is Intel PCI ID `8086:64a0`. Use `--device HEX_ID` and, for duplicate IDs, `--uuid HEX_UUID`. CTest exposes `cpu` and `gpu` labels. GPU tests skip when the device cannot be enumerated, and explicit GPU commands fail in that situation. The workspace sandbox used for development hid `/dev/dri`; hardware tests ran as the regular user in the host environment with the existing render node exposed.

```sh
./build/gemm bench --suite smoke --algorithm naive --results results/naive-smoke.jsonl
./build/gemm bench --suite quick --algorithm tiled --tile 16 --unroll 4 --results results/tiled-16-quick.jsonl
./build/gemm tune --shape 513,257,519 --max-candidates 12 --budget-seconds 120 \
    --results results/tune-tails.jsonl --save-plan results/tails.plan
./build/gemm bench --plan results/tails.plan --results results/replay-tails.jsonl
./build/gemm bench --suite quick --algorithm best --repeats 30 --results results/quick.jsonl
```

`--algorithm best` runs the optimizer for every requested shape. It saves a uniquely named plan per shape alongside the JSONL in a `plans/` directory unless a single-shape `--save-plan` path is supplied. Replay checks the device, driver, compiler, target, and cache key, then benchmarks the fixed configuration. A missing cache entry can be rebuilt if the manifest still matches. Results append to `results/experiments.jsonl` by default. See `gemm --help` for seed, repetition, budget, cache, and timestamp controls.

The [shape CSV](benchmarks/shapes.csv) also defines `research` and `opt-in` suites. Those suites can be expensive due to full CPU references. Default limits are 512 MiB each for device buffers and host staging plus references, with an additional check against half of reported `MemAvailable` and the device's per-allocation limit. Some large shapes require deliberately raising the limits. The classical kernels use zero application-managed global scratch. Their per-workgroup SLM and compiler-reported private and spill allocations are logged separately.

## Verified compiler path

The installed `ocloc ids lnl-m` reports `20.4.4`, and the Level Zero IP-version extension reports its packed decimal value `83951620`. The tested native command for vector-add is

```sh
mkdir -p build/manual-kernels
ocloc compile -file kernels/vector_add.cl -device 83951620 -64 --format zebin \
    -exclude_ir -output vector_add -output_no_suffix -out_dir build/manual-kernels \
    -options '-cl-std=CL1.2'
```

This produces `vector_add.bin` and a separate intermediate `vector_add.spv`. The runner loads the binary via `zeModuleCreate` with `ZE_MODULE_FORMAT_NATIVE`. On this installation, `-device 0x64a0` resolved to `lnl-a0` and failed as a native-only module. With embedded IR the driver warned that it had recompiled the binary. The exact IP target worked with embedded IR excluded and an empty build log. The bring-up log also records successful explicit SPIR-V module loading as a diagnostic. [Compiler and loader bring-up](results/milestone-0.log)

The C++ compiler wrapper uses direct process arguments, captures output, and publishes complete native artifacts atomically in an owner-only cache. The manifest includes source, shape, launch choice, options, compiler version and installed compiler file identities, and device and driver compatibility properties. GEMM uses `-cl-std=CL1.2` with shape and tile defines. OpenCL C default FP contraction is permitted, with no relaxed-math or reduced-precision options.

## Verification and measurement

- SplitMix64 generates deterministic inputs from the logged seed. Tuning, held-out validation, performance, and measurement order use disjoint seed counters. The search first screens on signed integers and dense FP32. Finalists undergo six held-out checks and a separate dense performance-data check.
- A full CPU reference uses int64 for the exact case and FP64 accumulation for the FP32 cases, in fixed reduction order. Exact outputs must match. The FP32 contract is `abs(error) <= 1e-5 + 1e-5 * sum(abs(a*b))` per output. Every correctness run poisons C and checks every output. JSONL retains absolute and scaled error maxima and nonfinite counts.
- The primary sample is steady-clock time from submitting a reusable closed command list through queue synchronization. The command list includes every dispatch and its ordering barrier. Allocations, copies, correctness checks, and compilation are outside this boundary. End-to-end samples cover upload, execution, and download with three synchronized submissions and preallocated pinned host staging. Separate timestamp launches report global and context time for single kernels and a device timeline for Strassen plans.
- The default is five warmups and 30 samples. Raw samples, median, p10, p90, and minimum are retained. Candidates are naive `16×8` and tiled `8×8`, `16×16`, or `32×32` at unroll 1 or 4 where legal. The optimizer uses up to five preliminary samples, then interleaves the top three tiled candidates and the naive baseline in deterministic shuffled order on tuning data. It selects by tuning rank subject to independent validation, with a verified naive fallback. Final validation timing is measured separately, and can rank candidates differently.
- Search time covers tuning references, candidate builds, screening, and ranking. The deadline is checked between operations, compiler subprocesses can be terminated, and already-submitted GPU work has a bounded synchronization wait. A timeout can retain a candidate that completed screening before the deadline. Required held-out verification, final measurements, and saving the plan occur after the search phase. Device loss or allocation failure stops execution.

See [measured results](results/README.md) for the hardware configuration, validation results, and repeated timings.

## External GPU baselines

Milestone 3 adds an optional `gemm-compare` executable for Intel oneMKL and oneDNN. [Build and benchmark instructions](baselines/README.md) · [Measured comparison](results/milestone-3.md)

## Register-blocking exploration

The opt-in `tune --explore-register-tiles` grid adds register tiles and Intel subgroup block I/O. [Kernel analysis, matched measurements, and replay commands](results/exploration/README.md)

## Milestone 4 advanced classical kernels

`tune --advanced-tiles` explores wider operand tiles, hardware prefetch, register double buffering, GRF allocation, and split-K for skinny shapes. `bench --memory shared` runs a separate shared-allocation experiment, and `xmx-probe` verifies a mixed-precision matrix instruction. [Milestone 4 findings and reproduction commands](results/milestone-4/README.md)

## Milestone 5 one-level Strassen

`bench --algorithm strassen` runs seven classical half-order GEMMs and all input transforms and output recombination in one raw Level Zero submission. `strassen_batched` reuses operand workspace in two sequential batches. Both are opt-in for positive even squares and accept an existing classical half-order `--leaf-plan`. [Benchmarks, numerical limits, and replay commands](results/milestone-5/README.md)

The follow-up benchmarks grouped scheduling, vectorized transforms, the Winograd schedule with odd and rectangular tails, and block I/O kernels that fuse input formation or output recombination. [Advanced one-level experiments](results/milestone-5/advanced/README.md)

## Algorithmic research on polynomial packing

`bench --algorithm pass_middle2` and `pass_middle4` lower a finite selected-coefficient construction from Pass to ordinary FP32 GEMM leaves. The matched `split_coeff2` and `split_coeff4` plans use the same leaves with direct reduction slices. [Derivation, finite size accounting, and GPU results](results/algo/polynomial-packing/README.md)

`pass_middle2_local` and `split_coeff2_local` assign the two products to sibling subgroups and combine their results in shared local memory in one raw Level Zero dispatch. The experiment compares register allocation, row-band traversal, and the effect of removing global scratch. [Fusion and locality results](results/algo/polynomial-packing/local-fusion/README.md)

The panel Strassen and Winograd plans still use seven half-order products. The panel search varies operand lifetime, launch grouping, padding between packed planes, and transform I/O. [Panel schedules, resource guard, and matched results](results/algo/strassen-panels/README.md)

## Milestone 6 autoresearch pilot

`tune --adaptive` searches trusted classical configurations using measured feedback. A follow-up can submit a bounded `--recipe-file`, and `--feedback` exports tuning observations for the proposer. The evaluator checks finalists against independent FP32 references before saving replayable plans. [Pilot results, recipe format, and replay](results/milestone-6/README.md)

## Intel Arc XMX and submission experiments

The opt-in packed plans compare native FP32 packing with XMX matrix instructions that split FP32 operands into FP16 or BF16 components. The guarded FP16 plans can use native FP32 FMA for wider inputs. Replayable plans and matched oneDNN and oneMKL runs cover resident GEMM and a single-submit host-to-host path. [Results, numerical checks, and reproduction commands](results/autoresearch/2026-12-09/README.md)

An optional local PyTorch operator replays the guarded 1024³ and 2048³ plans directly on PyTorch XPU tensor allocations. [Build, usage, and PyTorch benchmarks](pytorch/README.md)

The BLAS research stage adds native FP32 strided and batched GEMM plus prepared XMX weights for linear layers. It measures individual operators and a two-layer MLP against the installed PyTorch. [BLAS coverage, tuning, and results](pytorch/BLAS.md)
