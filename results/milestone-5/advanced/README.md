# One-level algebraic GEMM experiments

**Tuned classical Level Zero ran faster than every algebraic plan in all three matched rounds at each tested shape.** Input fusion improved on the original packed Strassen by 19% at 512. At 2048, the closest plan was Winograd at 5.22 ms versus 4.58 ms for tuned classical and 4.44 ms for oneDNN. [Matched results](matched.jsonl)

All variants use FP32 and exactly seven half-size products. The C++ runtime lowers fixed block-addition schedules to OpenCL C and submits the resulting native modules through raw Level Zero. The integer coefficient checker verifies every coefficient of every ordered pair of input blocks against the classical block GEMM tensor at build time. [Original Milestone 5 report](../README.md) · [Transforms and exact checker](../../../include/gemm/algebra.hpp) · [Winograd's block decomposition](https://doi.org/10.1016/j.jsc.2016.07.004)

## What the plans change

| Plan | Dispatches | Global barriers | Scratch blocks on a square | Execution |
| --- | ---: | ---: | ---: | --- |
| `strassen` | 9 | 9 | 21 | Original sequential pack, products, and recombination |
| `strassen_grouped` | 9 | 3 | 21 | Removes the fences between independent product launches and lets Level Zero reorder them |
| `strassen_vector` | 9 | 3 | 21 | Adds vector-4 packing and recombination on aligned dimensions |
| `winograd` | 9 | 3 | 21 | Uses Winograd's factored schedule with 15 block additions, vector-4 transforms where aligned, and virtual zero padding for odd or rectangular shapes |
| `strassen_fused` | 2 | 2 | 7 | Uses subgroup block loads to form operands in registers and one Z dispatch for all products |
| `strassen_hybrid` | 3 | 3 | 17 | Materializes only the ten sums or differences, loads four singleton quadrants from the original matrices, and dispatches all products together |
| `strassen_local` | 1 | 1 | 0 | Forms operands in registers and exchanges seven product tiles through shared local memory before storing four output quadrants |
| `strassen_local_packed` | 2 | 2 | 10 | Combines selective packing with the local epilogue to avoid materializing the seven products |

The grouped lists keep a barrier after packing and after the last product. Products read immutable operands and write disjoint blocks. The local epilogue gives each workgroup its own output tile. The seven subgroups associated with it write disjoint local tiles, synchronize within that workgroup, then distribute recombination across lanes. The global barrier counts exclude the local synchronization and the extra barriers in timestamp runs. [Level Zero command-list semantics](https://oneapi-src.github.io/level-zero-spec/level-zero/1.11/core/PROG.html) · [Subgroup kernel and local epilogue](../../../kernels/strassen_fused.cl) · [Fused-update research](https://jianyuhuang.com/papers/sc16.pdf)

Winograd pads each half extent separately with guarded reads in the input transform and crops output writes. For the odd rectangular case `513,257,519`, the seven leaves are all `257,129,260`. The shapes with direct subgroup reads require even `N` and `M` and `P` divisible by eight. The 64-byte block alignment keeps the original advanced kernel compatible with the contiguous scratch layouts.

## Measurement

The matched comparison uses oneMKL and oneDNN on the same Intel Arc GPU, plus the saved best classical Level Zero plan for every shape. The original packed Strassen plan is included on the squares. Each process interleaves methods within a shape and measures one closed command-list submission through synchronization, plus a separate end-to-end boundary with upload and download. The standard verification suite and tolerance are the same across all methods. Independent structural-zero cases put the zero-support block in each of the four output quadrants.

The table gives the median of three process medians in microseconds. Each process used seven warmups and 30 measurements per method and timing boundary. Shape order rotated across processes. All 861 standard full-matrix checks passed, and 7,380 timing samples were retained. The Intel Arc `8086:64a0` ran on battery in the performance platform profile, with CPU package snapshots of 69–78 °C. [Matched timing and environment records](matched.jsonl)

| Plan | Resident 512 | Resident 1024 | Resident 2048 | End-to-end 2048 |
| --- | ---: | ---: | ---: | ---: |
| Tuned classical Level Zero | 98.92 | **595.81** | 4576.45 | **5395.76** |
| Packed Strassen | 171.13 | 817.03 | 5248.03 | 6207.57 |
| Grouped Strassen | 168.29 | 804.43 | 5237.82 | 6277.78 |
| Vectorized Strassen | 167.81 | 810.71 | 5264.30 | 6185.61 |
| Winograd | 166.85 | 804.73 | 5219.84 | 6192.03 |
| Fused inputs | 138.08 | 803.07 | 6515.14 | 7245.48 |
| Selective packing | 159.19 | 790.02 | 5724.12 | 6628.79 |
| Workgroup-local, zero global scratch | 142.10 | 969.48 | 30080.05 | 30811.49 |
| Workgroup-local, selective packing | 149.68 | 794.48 | 25043.03 | 25865.40 |
| oneMKL | 94.95 | 608.73 | 4449.24 | 5403.78 |
| oneDNN | **93.54** | 607.87 | **4440.65** | 5407.67 |

At 1024, selective packing cut scratch from 21 MiB to 17 MiB and reduced the original packed plan's median by 3.3%. At 2048 it reduced input formation from 0.85 ms to 0.68 ms relative to grouped Strassen, while the product interval rose from 3.91 ms to 4.52 ms. Grouped barriers, vectorized transforms, and the Winograd schedule all finished within 1% of the original packed resident median at 2048. The odd rectangle `513,257,519` took 152.84 µs with Winograd, 82.42 µs with classical Level Zero, and 74.10 µs with oneDNN. [Matched rounds](matched.jsonl) · [Device phase timings](standalone.jsonl)

For the four combined-product variants, 24 screening trials at 1024 used a separate seed. The best verified resident median for each variant fixed its geometry and schedule for the comparison. Grouped, vectorized, and square Winograd plans used the existing tuned half-order classical kernels. The odd rectangular Winograd case used its own 119-candidate half-shape search. [Geometry sweep and resource reports](geometry.jsonl) · [Odd half-shape search](tune-odd-leaf.jsonl)

Register allocation had a large effect on the fused variants. In the same single-dispatch geometry with double-buffered loads, requesting 256 GRFs reduced spills from 2,560 bytes to zero and reduced the 1024 screen median from 2.12 ms to 1.01 ms. For the two-dispatch fused kernel at a fixed 32-element K tile with prefetch, the 256-GRF mode removed 1,536 spill bytes and reduced the median from 2.30 ms to 1.43 ms. The comparison uses the best screened geometry for each plan, so these screen times are separate from the matched results. [Geometry and GRF pairs](geometry.jsonl)

At 2048, the local epilogue saved the seven product buffers. The selective variant used 40 MiB of global scratch and 14 KiB of shared local memory per workgroup. Its fused product and epilogue nevertheless rose from 0.66 ms at 1024 to 23.72 ms at 2048. Both binaries reported zero spills and emitted the same static counts of 2D loads, local memory messages, and multiply-adds. [Device phases and allocation counts](standalone.jsonl) · [Native ISA inspection](native-isa.log)

Trimming `N`, `M`, `P`, or all three from 2048 to 2032 produced resident latencies from 24.66 to 25.19 ms with the same workgroup geometry. An alternate 2048 geometry with one row subgroup and double buffering took 47.43 ms. The slowdown persisted with non-power-of-two row pitches and its cause remains unresolved. [Nearby-dimension and geometry calibration](pitch-probe.jsonl)

## Numerical accuracy

The maximum scaled error in the standard matched cases was 0.0544 of the existing acceptance bound. On the four structural-zero cases at 1024, classical produced the correct zero blocks throughout. Standard Strassen's two-term output expressions passed their respective zero-support cases. Winograd's upper-left output is a direct sum of two ordinary products, so the original upper-left test passed. Moving the structurally zero block to the lower-left or lower-right exposed Winograd cancellation. [Matched verification](matched.jsonl) · [Structural-zero verification](numeric-stress.jsonl)

| Structurally zero quadrant | Failing classical outputs | Failing packed Strassen outputs | Failing Winograd outputs |
| --- | ---: | ---: | ---: |
| Upper left | 0 | 40,628 | 0 |
| Upper right | 0 | 0 | 0 |
| Lower left | 0 | 0 | 74,345 |
| Lower right | 0 | 41,111 | 53,805 |

Winograd's worst scaled error was 9.16 times its allowed bound in the lower-left case. The six new variants using standard Strassen arithmetic each reproduced the 40,628 upper-left failures, with the same 5.53× worst scaled error. These results and the matched wall times favor the classical plans for the current FP32 contract. The seven new plans are available as explicit research benchmarks. [Per-output acceptance summaries](numeric-stress.jsonl)

The core suite passed 24 tests and the build with vendor baselines passed 25. These runs include native GPU tests for grouped products, vector and scalar paths, fused and selective packing, both local epilogues, and odd rectangular Winograd. [Core CTest runs](ctest-core.log) · [Vendor-enabled CTest runs](ctest-vendors.log)

## Replay

Run from the repository root with both builds configured. `--geometry` specifies subgroups along the output rows, rows per work-item, and columns per work-item. A compatible half-size `--leaf-plan` can supply the classical geometry instead.

```sh
ctest --test-dir build --output-on-failure
ctest --test-dir build-baselines --output-on-failure

./build/gemm bench --algorithm strassen_local --shape 1024,1024,1024 \
  --geometry 1,8,2 --tile 16 --schedule pipeline --grf 256 --scratch-limit-bytes 0 \
  --repeats 30 --results build/local-strassen.jsonl

./build/gemm tune --shape 257,129,260 --advanced-tiles --max-candidates 119 \
  --budget-seconds 90 --repeats 20 --save-plan build/odd-leaf.plan --results build/odd-leaf.jsonl
./build/gemm bench --algorithm winograd --shape 513,257,519 --leaf-plan build/odd-leaf.plan \
  --repeats 30 --results build/odd-winograd.jsonl

./build/gemm bench --plan results/milestone-5/advanced/winograd-1024.plan \
  --stress-quadrant 21 --repeats 8 --results build/winograd-stress21.jsonl
```

The last command reproduces the lower-left validation failure and returns exit code 1.

```bash
m5=results/milestone-5
out="$m5/advanced"
refs=(--reference-plan "$m5/packed-2048.plan")
for alg in strassen_grouped strassen_vector winograd strassen_fused strassen_hybrid strassen_local strassen_local_packed; do
  refs+=(--reference-plan "$out/$alg-2048.plan")
done
ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0 timeout -k 5s 180s \
  ./build-baselines/baselines/gemm-compare --plan "$m5/classic-2048.plan" "${refs[@]}" \
  --require-all --gpu-limit-mib 768 --warmups 7 --repeats 30 --seed 20261209 \
  --round 1 --results build/advanced-2048-matched.jsonl
```
