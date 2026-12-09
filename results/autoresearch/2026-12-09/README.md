# Intel Arc GEMM autoresearch

The main speedup came from using the GPU's XMX matrix instructions for FP32 inputs. The guarded three-product plan achieved median resident times of 0.402 ms at 1024³ and 2.791 ms at 2048³ in the first matched campaign. Strict-FP32 oneDNN took 0.598 ms and 4.421 ms. A separate Level Zero change combined host-to-device upload, computation, and device-to-host download in one command-list submission. [Matched resident and transfer samples](matched-full.jsonl)

## What was screened

The existing raw vector kernel remained the classical control. The C++ sweep measures verified candidates in interleaved pairs against that control. The first pass covers full FP32 operand packing, B-only packing, FP32 row-pitch skew, SIMD16 matrix instruction geometries, prefetch, and register budgets. For each family, the second pass changes one axis around its measured leader. The search logs retain failed trials, raw samples, and the geometry chosen for each replay plan. [C++ search](sweep.cpp) · [512 screen](512/screening.jsonl) · [Ragged screen](ragged/screening.jsonl) · [1024 screen](1024/screening.jsonl) · [2048 screen](2048/screening.jsonl)

- **FP32 packing** keeps the existing multiply-accumulate arithmetic. It aligns the internal rows, optionally skews their pitches by 64-byte units, and times packing inside every GEMM. Both-operand packing and B-only packing cost more than the incumbent in the regular square measurements.
- **Six-product BF16** splits each input into three components and retains product terms through second order in the BF16 rounding error. It uses separate FP32 accumulators for the leading product and its corrections. The tested six-product geometry was slower than the native FP32 control on the squares.
- **Three-product FP16** packs each input into a leading FP16 value and a scaled FP16 residual. The XMX kernel computes the leading product and the two cross terms, with separate FP32 accumulators. The plan discards the residual-by-residual product. Intel hardware reads the packed B rows as pairs of K elements for each output column. [Intel matrix intrinsic ABI](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroup_matrix_multiply_accumulate.html) · [Multiword matrix multiplication analysis](https://nhigham.com/wp-content/uploads/2023/02/fhlm23.pdf)
- **Range guarding** checks input magnitudes during FP16 packing. The whole-GEMM guard sends inputs above 16 in magnitude, nonfinite inputs, and reductions longer than 8192 to native FP32 FMA. The tile guard records eight-row A flags and sixteen-column B flags. Each output tile selects the fallback using its own operand flags. [Guarded calculation](../../../kernels/xmx_guarded_gemm.cl) · [Tile-local checks](../../../kernels/xmx_tileguard_pack.cl)

Both XMX variants accept FP32 input buffers and produce FP32 C. XMX uses lower-precision operands internally. Each timed GEMM transforms its own operands.

The five shape sweeps logged 339 paired comparisons that passed their exact-integer and dense tuning checks. The matched campaigns use separate seeds and six held-out cases plus a separate performance input. The acceptance threshold stayed at `1e-5 + 1e-5 × sum(abs(a*b))` per output, with exact agreement on the signed-integer check.

## First matched campaign

Before adding the new kernels, the tuned raw Level Zero resident median was within 4% of strict oneDNN on the ragged case, 1024³, and 2048³ over three processes. [Pre-change calibration](baseline.jsonl)

Resident time in microseconds, median of three independent process medians. Each run checked seven full-matrix inputs against the existing exact or FP64 reference and retained 40 warmed measurements per timing boundary.

| Shape | Tuned raw FP32 | Guarded FP16 XMX | Strict-FP32 oneDNN | oneMKL SGEMM |
| --- | ---: | ---: | ---: | ---: |
| 513×257×519 | 77.00 | 75.21 | 73.21 | 75.12 |
| 512³ | 90.45 | 87.34 | 90.88 | 92.98 |
| 1024³ | 591.33 | 401.65 | 598.42 | 601.05 |
| 2048³ | 4471.11 | 2791.07 | 4420.88 | 4421.75 |

The first campaign's guarded plan beat oneDNN at 1024³ and 2048³ in all three paired processes. The 2048³ guarded times ranged from 2.79 to 3.55 ms. A different three-process transfer-control campaign recorded a 33.56 ms guarded round at the same shape and plan key. The headline medians retain the original results. The cause of the outlier remains unresolved. [First comparison](matched-full.jsonl) · [Transfer control](matched-transfer-control.jsonl)

## Larger squares

The large comparison used the 2048³ winning geometry with the actual 3072 and 4096 dimensions. It used two independent processes, seven complete checks per method and shape, and 30 warmed samples per timing boundary.

| Shape and round | Tuned raw FP32 | Guarded FP16 XMX | Strict-FP32 oneDNN |
| --- | ---: | ---: | ---: |
| 3072³, 7 | 14.91 ms | 8.30 ms | 14.74 ms |
| 3072³, 8 | 15.02 ms | 8.76 ms | 14.75 ms |
| 4096³, 7 | 53.62 ms | 41.70 ms | 52.53 ms |
| 4096³, 8 | 266.27 ms | 31.16 ms | 34.90 ms |

The guarded plan was 1.68–1.78× as fast as oneDNN at 3072³ and 1.12–1.26× as fast at 4096³. The previous algorithmic campaign also recorded large raw-FP32 4096³ timing spikes. The tables preserve every process and avoid using the 266 ms outlier as a headline speedup. [Matched large results](matched-large.jsonl) · [Earlier 4096 variability](../../algo/strassen-panels/README.md)

### Shape-specific 4096³ tuning

The 4096³ sweep varied row-band traversal, B pitch, tile geometry, prefetch distance, register count, and scratch alignment. Its top tile-local plan uses a 192-byte pitch skew and groups workgroups into row bands of 16. Both tuned variants passed seven full reference cases in each independent comparison and beat oneDNN in both rounds. The faster XMX plan varied between rounds, so the table shows the two fixed configurations separately. [Tuning and profiling records](4096/tuned/screening.jsonl) · [Matched confirmation](matched-large-tuned.jsonl)

| Round | Tuned raw FP32 | XMX from 2048³ geometry | Tuned whole-GEMM guard | Tuned tile-local guard | Strict-FP32 oneDNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| 23 | 37.67 ms | 30.31 ms | 35.18 ms | 20.77 ms | 35.47 ms |
| 24 | 38.58 ms | 31.51 ms | 20.17 ms | 31.14 ms | 36.59 ms |

In six separate timestamped launches, the tile-local winner spent a median 2.64 ms packing and 20.07 ms computing, with a span of 23.27 ms. The whole-GEMM winner spent 3.54 ms in transforms and 27.39 ms computing. This puts most of the time in the product kernel even after counting the pack. The profiles are separate launches from the host-timed comparisons. [Device timelines](4096/tuned/screening.jsonl)

The same fixed tile-local plan was also run with fewer live candidate allocations. The first comparison completed at 23.72 ms resident and 27.43 ms host-to-host for XMX, versus 50.84 ms resident and 55.07 ms host-to-host for oneDNN. Across the three completed comparisons with that fixed plan, the paired resident speedups were 1.71×, 1.18×, and 2.14×. [Matched confirmation](matched-large-tuned.jsonl) · [Reduced-allocation comparison](matched-large-isolated.jsonl)

## Other shapes

The short-reduction and irregular rectangular cases transferred well from the square geometry. The skinny case has a 64 MiB B matrix and only 128 output rows. Packing added substantial traffic for relatively few output rows, and the packed variants were slower than the raw FP32 plan. These are resident medians of three independent process medians. [Nonsquare matches](matched-rectangles.jsonl)

| Shape | Tuned raw FP32 | Guarded FP16 XMX | Strict-FP32 oneDNN | oneMKL SGEMM |
| --- | ---: | ---: | ---: | ---: |
| 4096×256×4096 | 2.281 ms | 1.359 ms | 2.407 ms | 2.405 ms |
| 1000×1300×1700 | 1.325 ms | 0.873 ms | 1.315 ms | 1.324 ms |
| 128×4096×4096 | 1.226 ms | 2.041 ms | 1.110 ms | 1.111 ms |

## One host-to-host submission

`gemm-compare --fused-raw-transfers` records upload, kernel dispatches, and download in a reusable native command list with dependency barriers. Resident measurements use the existing compute-only list. The fused verification poisons C and invalidates A and B on the device before staging the desired inputs, so validation exercises both upload and download. oneDNN and oneMKL use the existing staged comparator. Every method starts with its FP32 inputs in pinned host memory and ends with C back in pinned host memory. [Runtime path](../../../src/plan.cpp) · [Comparator and independent fused verification](../../../baselines/compare.cpp)

| Shape | Staged raw FP32 or guarded XMX | Single-submit raw FP32 or guarded XMX | oneDNN in single-submit comparison |
| --- | ---: | ---: | ---: |
| 128³, raw FP32 | 31.09 µs | 19.92 µs | 40.51 µs |
| 256³, raw FP32 | 55.55 µs | 37.87 µs | 54.07 µs |
| 512³, guarded XMX | 162.70 µs | 123.14 µs | 159.97 µs |
| 513×257×519, guarded XMX | 130.89 µs | 99.78 µs | 123.04 µs |
| 1024³, guarded XMX | 662.52 µs | 615.68 µs | 864.08 µs |
| 2048³, guarded XMX | 3774.53 µs | 3878.00 µs | 5714.59 µs |

These numbers are end-to-end medians across separate three-process campaigns with the same methods and seeds. The single submission consistently helped the smaller shapes, where the cost of host waits is largest relative to device work. The 2048³ modes varied across processes. [Staged samples](matched-transfer-control.jsonl) · [Single-submit samples](matched-fused.jsonl)

The follow-up compared queue execution with appending the same closed lists to a Level Zero immediate list. Both modes used the same single-submit transfer boundary and waited for completion. Immediate append provided no speedup on the 128³, 256³, or 512³ shapes. At 128³ the resident median was 21.53 µs with immediate append and 19.83 µs with queue execution. The end-to-end medians were 25.82 µs and 25.66 µs. [Matched submission API samples](matched-submission.jsonl) · [Intel immediate command list guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-2/immediate-command-lists.html)

## Tile-local range checks

Each pack workgroup writes the range flag for one operand band alongside the packed values. This removes the separate clear dispatch and avoids contention on a shared flag. On dense inputs, the first tile-local geometry matched the whole-GEMM guard at 1024³ and improved 2048³ by 3%. The 512³ and ragged cases paid an extra 3–6 µs. [Dense tile-local comparison](matched-tile.jsonl)

The sparse-outlier case sets one A element and one B element outside the fast path's range. The table uses three independent process medians, in microseconds. At 1024³ the tile-local plan was faster than the whole-GEMM fallback and both vendor baselines. The initial ragged fallback used scalar FP32 for affected tiles. [Sparse-outlier comparison](matched-edge.jsonl)

| Shape | Tuned raw FP32 | Whole-GEMM guard | Tile-local guard | Strict-FP32 oneDNN |
| --- | ---: | ---: | ---: | ---: |
| 513×257×519 | 103.21 | 1028.29 | 279.79 | 93.24 |
| 1024³ | 595.45 | 767.27 | 523.48 | 603.36 |

The ragged I/O variant reuses the FP32 subgroup accumulation routine. It reads four interleaved row residues from unaligned original matrices and assembles the contiguous rows assigned to an XMX tile. The 8-subgroup geometry cut the localized fallback from 234.51 to 82.38 µs and the reciprocal-exponent case from 1011.51 to 127.71 µs in a new matched comparison. For those two patterns oneDNN took 71.95 and 84.63 µs. The dense result was 78.76 µs against oneDNN's 74.04 µs. [Ragged I/O implementation](../../../kernels/xmx_tileguard_io.cl) · [Matched inputs and results](matched-ragged-io.jsonl)

### Scratch allocation alignment

At 2048³, the whole-GEMM guard took 2.738 ms with the default scratch alignment, 2.767 ms with 4 KiB alignment, and 2.819 ms with 2 MiB alignment. The tile-local version with 2 MiB alignment took 2.646 ms and strict oneDNN took 4.391 ms in the same three rounds. A separate dense tile-local campaign measured 2.679 ms with default alignment. The requested alignment controls the virtual scratch address. The measurements show a larger effect from the guard and pack layout than from the alignment request. [Alignment tests](matched-alignment.jsonl) · [Default alignment tile-local tests](matched-tile.jsonl)

## Numerical checks

At 512³, the unguarded three-product FP16 plan failed every output on reciprocal operand exponents from −100 to 100. Native FP32, six-product BF16, and the guarded FP16 plan passed that diagnostic. The guarded plan also passed the structural-zero and coefficient-imbalance inputs. With same-sign products near FP16 rounding boundaries, the guarded and unguarded XMX plans passed at K of 1024, 4096, and 8192. The tuned native classical kernel passed at K of 1024 and exceeded tolerance at the two longer reductions on that diagnostic. These are per-output tests on the stated data patterns. The XMX plans remain explicit research candidates. [Diagnostic results and failure details](numerics.jsonl)

An additional `19×8192×23` diagnostic exercised operands near the FP16 normal and subnormal boundaries, with effective exponents from −36 to +3 on either input, the other operand near magnitude 16, and both coherent and alternating signs. Native FP32 and both guarded XMX variants passed all 56 cases each. [Diagnostic source](range-check.cpp) · [Per-case results](range-check.jsonl)

The oneDNN conversion policy also matters. On the installed build, `fpmath_mode=tf32` passed the same checks and measured 600.48 µs at 1024³ and 4388.73 µs at 2048³ across three rounds, close to strict FP32. `fpmath_mode=any` passed the signed-integer case and exceeded tolerance on about 91% of the first held-out dense output at 1024³ and 87% at 2048³. The comparator rejected those series before timing them. All three policies used strict accumulation. [Matched oneDNN policy results](matched-vendor-fpmath.jsonl) · [oneDNN floating-point math modes](https://uxlfoundation.github.io/oneDNN/v3.11/group_dnnl_api_fpmath_mode.html)

## Run completion and device loss

The run produced 654 complete passing method series, each with seven full output checks and both timing distributions. All 45 core tests and 48 vendor-enabled tests passed before the final benchmark. The resource guard excluded CPU 7 from every workload and recorded a minimum of 4529 MiB available system memory. The benchmarks ran on the laptop's Intel Arc GPU with AC online. [Core tests](ctest-core-final.log) · [Vendor-enabled tests](ctest-vendors-final.log)

At 19:10:49 CET the Xe driver reported a compute-engine job timeout and reset in the second reduced-allocation 4096³ round. The comparator reported `UR_RESULT_ERROR_DEVICE_LOST`. Round 44 is preserved as an interrupted run and excluded from the reported timing ranges. GPU work stopped at that point, leaving the planned experiment that would convert operands during loads untested. The retained platform source hash matches the tested build. The CPU-only test passed after the interruption. [Kernel journal](xe-device-lost.log) · [Interrupted comparison](matched-large-isolated.log) · [Post-interruption CPU test](ctest-cpu-after-reset.log)

## Replay

Build the optional vendor comparator using the repository instructions. The plans bind to PCI device `8086:64a0`, the Level Zero driver, and the `ocloc` compiler and native target in each plan. The logs preserve exact versions, flags, binaries' cache keys, seeds, every timing sample, and hardware and power snapshots. [Vendor build](../../../baselines/README.md) · [Core test log](ctest-core-final.log) · [Vendor test log](ctest-vendors-final.log)

This replays a 2048³ comparison into a new output file. Omit `--fused-raw-transfers` to time staged copies separately.

```bash
run=results/autoresearch/2026-12-09
deadline=$(date -d '+5 minutes' +%s)
ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0 \
  python results/algo/strassen-panels/guard.py --deadline "$deadline" --admit-mib 1510 -- \
  build-baselines/baselines/gemm-compare --no-naive --require-all \
    --plan results/milestone-5/classic-2048.plan \
    --reference-plan "$run/2048/refinement/guarded.plan" \
    --reference-plan "$run/2048/refinement/tileguard.plan" \
    --fused-raw-transfers --warmups 9 --repeats 40 --seed 9480 --round 12 \
    --results "$(mktemp --suffix=.jsonl)"
```

The C++ drivers replay the incumbent and create new plans with the same compiler and driver. The launchers interleave vendor comparisons in separate processes and append their logs. Use a separate results directory with copies of the saved plans when repeating a campaign. [Original comparison launcher](run-matched.sh) · [Refinement launcher](run-refinement.sh) · [Rectangular workloads](run-rectangles.sh) · [Numerical diagnostics](run-numerics.sh)

```bash
run=results/autoresearch/2026-12-09
cxx=/opt/intel/oneapi/compiler/latest/bin/icpx
"$cxx" -std=c++20 -O3 -Iinclude "$run/sweep.cpp" \
  build-baselines/libgemm_core.a -lze_loader -o build-baselines/sweep-packed
"$cxx" -std=c++20 -O3 -Iinclude "$run/prepare.cpp" \
  build-baselines/libgemm_core.a -lze_loader -o build-baselines/prepare-packed
"$cxx" -std=c++20 -O3 -Iinclude "$run/range-check.cpp" \
  build-baselines/libgemm_core.a -lze_loader -o build-baselines/check-packed-range
```
