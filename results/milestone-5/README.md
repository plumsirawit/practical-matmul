# Milestone 5 one-level Strassen

The follow-up covers vectorized transforms, grouped products, Winograd, fused block loads, and a shared-local-memory epilogue. [Advanced one-level experiments](advanced/README.md)

**Neither Strassen schedule beat tuned classical Level Zero, oneMKL, or oneDNN at any tested order from 256 through 2048.** Packed Strassen came closest at 2048, where its resident latency was 17–18% higher than the tuned classical plan across three matched rounds. Its batched counterpart used 24 MiB less scratch at that order. [Matched results](matched.jsonl) · [Standalone measurements](standalone.jsonl)

## Matched GPU comparison

Three processes benchmarked the two Strassen plans, tuned classical Level Zero, the project's naive kernel, Intel oneMKL, and oneDNN in strict FP32 mode. Each shape used the same inputs and seed for every method, with five warmups and 30 samples per method and timing boundary. Sample order was shuffled and interleaved within a shape. The classical plans and the smaller leaves came from Milestone 4. The full-order 2048 plan completed the 119-candidate classical search in this run. [Matched samples](matched.jsonl) · [Classical search at 2048](tune-classic-2048.jsonl) · [Milestone 4 plans](../milestone-4/)

Resident latency in microseconds, reported as the median of the three process medians.

| Square order | Classical Level Zero | Packed Strassen | Batched Strassen | oneMKL | oneDNN |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 33.37 | 62.09 | 58.72 | **29.07** | 29.30 |
| 512 | **90.64** | 164.57 | 152.98 | 94.73 | 92.42 |
| 1024 | **594.56** | 820.26 | 888.83 | 611.43 | 608.13 |
| 2048 | 4439.74 | 5203.75 | 5430.16 | **4380.60** | 4384.07 |

End-to-end latency in microseconds, with the same aggregation.

| Square order | Classical Level Zero | Packed Strassen | Batched Strassen | oneMKL | oneDNN |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | **60.73** | 86.67 | 85.18 | 80.90 | 79.77 |
| 512 | 164.67 | 237.50 | 227.33 | 165.44 | **163.70** |
| 1024 | **843.07** | 1065.53 | 1129.52 | 849.90 | 849.72 |
| 2048 | 5440.50 | 6224.05 | 6380.41 | **5352.86** | 5361.55 |

All 504 full-matrix checks passed on the standard `fp32-v1` cases and performance inputs, and 4,320 timing samples were retained. The largest observed error was 0.036 of its allowed bound. The Intel Arc `8086:64a0` ran Level Zero 1.18 on 9 December 2026, with oneMKL 2026.2 and oneDNN 3.11.3 on the same device. The machine used the performance platform profile on battery. CPU package snapshots ranged from 57 to 84 °C. [Environment, timing, and verification records](matched.jsonl)

## Execution plans

An even square of order `n` is split into four quadrants of order `h = n/2`. A device kernel constructs contiguous operands for the seven standard Strassen products. The plan dispatches the same compiled classical GEMM at order `h` for each product, then a device kernel recombines the results. All arithmetic uses FP32. The C++ runtime records the sequential operations and ordering barriers in a single reusable Level Zero command list. Each product has a disjoint output block and recombination is the sole writer of the final output. [Input transforms and recombination](../../kernels/strassen.cl) · [Numerical analysis](https://epubs.siam.org/doi/10.1137/1.9780898718027.ch23)

| Schedule | Input formation | Dispatches | Workspace in `h×h` blocks |
| --- | --- | ---: | ---: |
| Packed | All seven operand pairs in one pass | 9 | 21 |
| Batched | Pack four pairs, compute their products, then reuse the operand space for the final three | 10 | 15 |

Each block begins on a 64-byte boundary. The workspace is one bounded device allocation reused across calls. Batched uses **28.6% less scratch** and revisits the source matrices for its second pack. Both schedules retain all seven products until recombination. Their leaf arithmetic is seven-eighths of a full-order classical GEMM. Smaller dispatches, transform traffic and synchronization determine how much of that reduction translates into elapsed time.

Resident samples include the complete command list through queue synchronization. End-to-end samples add synchronized upload and download with preallocated pinned staging. Compile, setup, and CPU validation are measured separately. A separate instrumented launch uses device global timestamps to partition the sequential plan into input formation, products, and recombination, including their barriers. Timestamp insertion changes the command list, so resident measurements are the primary comparison. [Level Zero command list API](https://oneapi-src.github.io/level-zero-spec/level-zero/1.18.31/core/api/apis/command_list.html) · [Standalone timing and phase records](standalone.jsonl)

At order 2048 the packed plan spent about **4.27 ms** on the seven product intervals and **1.24 ms** on input formation and output recombination in the instrumented runs. The batched plan spent **3.91 ms** and **1.49 ms** in those intervals. The transform phases alone accounted for about 23% and 28% of the profiled spans. The data show why reducing the nominal GEMM work by 12.5% is insufficient on its own. [Device timestamp samples](standalone.jsonl)

| Square order | Packed scratch (MiB) | Batched scratch (MiB) |
| ---: | ---: | ---: |
| 256 | 1.3125 | 0.9375 |
| 512 | 5.25 | 3.75 |
| 1024 | 21 | 15 |
| 2048 | 84 | 60 |

At 2048 adding the A, B, and C device allocations and pinned staging brings peak requested Level Zero buffer memory to 180 MiB for packed, 156 MiB for batched, and 96 MiB for classical. These sums count the application-requested buffers. [Allocation records](standalone.jsonl) · [Classical reference](tune-classic-2048.jsonl)

## Numerical stress test

The optional `--stress-zeros` test sets the upper-left quadrant of A and the lower-left quadrant of B to zero. The original dot products contributing to the upper-left output quadrant then consist entirely of zero terms. The acceptance bound for those outputs is the absolute floor of `1e-5` because their sum of absolute products is zero. Strassen reconstructs the same outputs through sums and differences of larger intermediate products, so this case tests cancellation absent from the direct evaluation. [Reference generator and tolerance](../../src/reference.cpp) · [Stress results](numeric-stress.jsonl)

Both Strassen schedules produced the same error metrics and exceeded the unchanged FP32 tolerance at every tested size. All four tuned classical controls passed. The first failing index was inside the structurally zero quadrant at each size. The benchmark exposes both Strassen schedules as explicit experiments. These accuracy failures rule out automatic selection under the current contract. [Per-case errors and first failing indices](numeric-stress.jsonl)

| Square order | Failing outputs per Strassen schedule | Worst error relative to its bound | Failing classical outputs |
| ---: | ---: | ---: | ---: |
| 256 | 4 | 1.38× | 0 |
| 512 | 1,226 | 2.67× | 0 |
| 1024 | 40,628 | 5.53× | 0 |
| 2048 | 457,953 | 13.73× | 0 |

The core build passed 17 tests and the optional vendor build passed 18. GPU bring-up covered order 2, partial tiles at order 34, saved-plan replay, odd-order rejection, and rejection below the scratch limit. [Core tests](ctest-core.log) · [Tests with vendor baselines](ctest.log) · [Bring-up](bringup.log)

## Reproduce

Build the raw Level Zero executable and the optional vendor comparison. A saved Strassen plan stores the schedule, classical leaf configuration, and a key derived from the leaf and transform compilation keys. Replay checks the target, device, driver, compiler, and key. The default Strassen scratch cap is 256 MiB subject to the device and system memory limits. Use `--scratch-limit-bytes` to set it explicitly. [Core build](../../README.md) · [Vendor build](../../baselines/README.md)

```sh
ctest --test-dir build-baselines --output-on-failure

./build/gemm tune --shape 2048,2048,2048 --advanced-tiles --max-candidates 119 \
  --budget-seconds 180 --repeats 30 --save-plan build/classic-2048.plan \
  --results build/tune-classic-2048.jsonl

for algorithm in strassen strassen_batched; do
  ./build/gemm bench --algorithm "$algorithm" --shape 1024,1024,1024 \
    --leaf-plan results/milestone-4/square.plan --save-plan "build/$algorithm.plan" \
    --warmups 5 --repeats 30 --results build/strassen-standalone.jsonl
done

./build/gemm bench --plan results/milestone-5/packed-1024.plan \
  --stress-zeros --repeats 10 --results build/strassen-stress.jsonl
```

`gemm-compare` uses the first reference as `level-zero-previous` and the second as `level-zero-reference-2`. The selected row is the packed plan. The command below replays the matched comparison and rotates shape order across processes.

```bash
m4=results/milestone-4
m5=results/milestone-5
orders=(256 512 1024 2048)
classical=("$m4/medium.plan" "$m4/square.plan" "$m4/large.plan" "$m5/classic-2048.plan")
for round in 1 2 3; do
  args=()
  for offset in "${!orders[@]}"; do
    i=$(( (offset + round - 1) % ${#orders[@]} ))
    n=${orders[i]}
    args+=(--plan "$m5/packed-$n.plan" --reference-plan "${classical[i]}"
           --reference-plan "$m5/batched-$n.plan")
  done
  ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0 timeout -k 5s 180s \
    ./build-baselines/baselines/gemm-compare "${args[@]}" --require-all \
    --warmups 5 --repeats 30 --seed 20261209 --round "$round" --results build/strassen-matched.jsonl
done
```
