# Packed panels for one-level Strassen

At 512³ and 1024³, recycling the A and product planes in row panels reduced scratch by half and lowered latency relative to grouped Strassen. At 2048³, 128-row panels cut scratch from 84 to 35 MiB and brought the best fixed-geometry resident median from 5.21 to 4.97 ms. The tuned classical and oneDNN medians were 4.44 and 4.40 ms. At 4096³ the 512-row panel used 168 instead of 336 MiB and beat the saved raw classical kernel in seven of eight process pairs. The raw classical timing was unstable and oneDNN led the panel in all eight pairs. [Three matched square rounds](matched.jsonl) · [4096 focused reads](focused/matched.jsonl)

## Schedules

- `strassen_panel` packs all seven B forms once. It packs a bounded A row panel, launches the seven independent products with the existing advanced GEMM leaf, and recombines that output stripe before reusing the A and product buffers.
- `strassen_panel_batch` uses the same packing and memory layout and places the seven independent products in the Z dimension of one dispatch per panel. Each product has its own output plane.
- `strassen_panel_grid` packs A once. It packs a B column panel once for all A row panels in that column stripe and immediately recombines each rectangular output tile. This reduces the amount of operand and product data touched per tile while keeping all A forms in global scratch.
- `strassen_panel_block_io` uses the batched row schedule and moves 8×16 subgroup tiles through Intel 2D block loads and stores in the packing and recombination stages.
- `winograd_panel_batch` uses the same batched row schedule and substitutes the project’s certified Strassen–Winograd input and output forms. The formulas use 15 block additions compared with 18 for Strassen.

The kernel launcher owns all dependencies in C++ using Level Zero barriers. Repeated panel submissions reuse the same buffers and include packing and recombination in every resident timing. The shape contract remains contiguous row-major FP32 `C = A B`. Panel plans require even dimensions. The grid requires M divisible by 32 and the block-I/O transform path requires M and P divisible by 32. The implementation zero-pads incomplete last panels and verifies tails on the real device. [C++ plan and resource checks](../../../src/plan.cpp) · [Row transforms](../../../kernels/strassen_panel.cl) · [Grid transforms](../../../kernels/strassen_panel_grid.cl) · [2D block transforms](../../../kernels/strassen_panel_block_io.cl) · [Certified forms](../../../include/gemm/algebra.hpp)

The scratch accounting counts allocated bytes. It does not measure DRAM traffic or cache residency. For a square half-order (h) and unpadded panel height (r), the row schedule allocates (7(h^2+2rh)) floats versus (21h^2) for grouped Strassen. Every valid A panel is transformed once. All seven B forms are transformed once and reused across the row panels. The batched schedule executes three dispatches per panel. The separate-product schedule executes nine. An optional plane gap pads the stride between products by a multiple of 64 bytes while keeping each row pitch fixed.

## Bounded search and laptop resources

The C++ sweep uses the repository's existing exact and dense FP32 test cases and screens each candidate against grouped Strassen in an interleaved pair. First it holds output geometry and the operand schedule fixed over 1, 2, 4, and 8 panels. It then changes subgroup count, workgroup traversal, or operand scheduling around the best measured candidates. The second pass tests two-dimensional panels, plane padding, Winograd forms, and block-I/O transforms. Saved plan keys bind the configurations to the native binaries. Held-out comparisons use the vendor-enabled Release build and alternate candidate order with independent process seeds. [Search implementation](sweep.cpp) · [Primary run](run-primary.sh) · [Refinement](run-refinement.sh)

The resource guard excluded CPU 7 from the experiments, lowered their CPU scheduling priority, and admitted jobs only when the reported available memory covered the expected job budget, a 2 GiB system reserve, and an additional 256 MiB margin. It polled available memory during each workload and enforced the absolute deadline. The lowest recorded headroom was 3,260 MiB. The GPU tests ran on AC. [Resource guard](guard.py) · [Deadline and admission checks](guard-check.log) · [Lowest recorded headroom](optimized-only/matched.log)

## Matched square results

Resident latency in microseconds, median of three process medians. The bounded schedule used 64 rows at 512³ and 128 rows at 1024³ and 2048³. The two 128-row variants use the same leaf geometry and differ only in how the seven products are submitted.

| Plan | 512³ | 1024³ | 2048³ | 2048³ end-to-end |
| --- | ---: | ---: | ---: | ---: |
| Tuned classical Level Zero | 98.54 | 592.85 | 4443.47 | 5413.23 |
| oneDNN | 92.94 | 602.84 | 4398.35 | 5371.49 |
| oneMKL | 94.44 | 606.39 | 4397.01 | 5370.87 |
| Grouped Strassen | 166.48 | 795.62 | 5208.06 | 6162.76 |
| Vectorized pack Strassen | 164.25 | 804.31 | 5222.35 | 6198.47 |
| Full-height panel, separate products | 164.51 | 801.16 | 5241.13 | 6201.71 |
| Full-height panel, batched products | 167.46 | 805.57 | 5491.28 | 6438.46 |
| Bounded rows, separate products | 150.12 | 751.26 | 4990.29 | 5963.15 |
| Bounded rows, batched products | 150.61 | 750.08 | 4970.82 | 5940.26 |

All 651 standard full-matrix checks passed in this campaign. Switching from separate to batched product dispatches barely changed the bounded-panel medians. In the third 2048³ process, the starting CPU package snapshot was 85 °C and the entire comparison slowed. The two earlier processes put classical at 4.43–4.44 ms and the fixed batched panel at 4.97 ms. In the slower process the batched panel beat raw classical and remained behind both vendor methods. The cause of that run-level slowdown was not isolated. [Paired samples, checks, and environment](matched.jsonl)

## Two-dimensional panel cost

The 2048³ device timeline, in microseconds, shows why reducing the active column width did not carry through to overall time. Timelines use timestamped passes with additional barriers at phase boundaries. Each column is its own median.

| Plan | Pack | Products | Recombine | Dispatches | Scratch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Grouped Strassen | 842 | 3896 | 413 | 9 | 84 MiB |
| 128 rows, batched products, four row subgroups | 715 | 3986 | 282 | 24 | 35 MiB |
| 128×512 grid, same product geometry | 814 | 4653 | 198 | 35 | 43.75 MiB |
| 128×256 grid, same product geometry | 750 | 6572 | 127 | 69 | 35.88 MiB |
| 128×128 grid, same product geometry | 704 | 8884 | 168 | 137 | 31.94 MiB |

The row panels shorten the lifetime of A and the products. The 512-column grid saves 84 µs of recombination time versus the matched row schedule, while its product phase grows by 668 µs. It feeds each launch a smaller tile grid and revisits packed A blocks for each column stripe. The 128×128 grid uses about 7.44 MiB for the active transformed operands and products of each tile, close to the 8 MiB device cache reported by Level Zero. Its measured product phase was still 2.2× longer than for the row schedule. The device timestamps establish where the cost moved. The logs lack per-kernel cache-hit and bandwidth counters. [2048 grid screen and device phases](grid/2048/screening.jsonl) · [1024 grid screen](grid/1024/screening.jsonl) · [Cache property probe](../polynomial-packing/local-fusion/builds.log)

## 4096³ crossover check

Two independent processes verified 112 full-matrix cases across the classical, algebraic, and vendor paths. The initial 512-row batch was 2.5% and 1.7% faster by resident latency than the saved raw classical plan in the two paired rounds. The batch took 3.6% and 4.5% longer than strict-FP32 oneDNN in those rounds. The resident win over grouped Strassen was 1.3% and 0.6%, while scratch fell from 336 to 168 MiB. End-to-end included both transfers. [Matched 4096³ samples](4096/matched.jsonl) · [Build configurations](4096/builds.jsonl)

| Plan | Resident median, ms | End-to-end median, ms | Scratch, MiB |
| --- | ---: | ---: | ---: |
| Saved classical Level Zero | 52.26 | 58.72 | 0 |
| Grouped Strassen | 51.65 | 58.43 | 336 |
| 512-row batch | 51.18 | 56.71 | 168 |
| 256-row batch | 51.46 | 58.53 | 140 |
| 512×512 grid | 52.52 | 58.36 | 147 |
| oneMKL | 49.07 | 54.29 | — |
| oneDNN | 49.17 | 55.03 | 0 |

The nearby 3072³ shape also passed the complete benchmark contract. Classical double buffering took 22.62 ms by the median of two process medians. The best panel in that comparison took 23.13 ms and oneDNN took 21.88 ms. Neither of the panel heights with 2D block transforms beat the classical double-buffered control in either paired process. [3072³ comparisons and raw samples](3072/matched.jsonl)

Adding several classical traversal and panel layout controls exposed substantial run-to-run variation at 4096³. The same saved raw classical key took 164.69 ms in the first of those processes and 54.92 ms in the second. Four- and eight-row classical bands were slower than the original raw classical plan in both. The unpadded 512-row batch took 42.26 and 53.47 ms, while oneDNN took 39.96 and 52.48 ms. All series passed verification. The wider comparison changed both the live plan allocations and the interleaved workload. [Wider 4096³ comparison](layout/4096/matched.jsonl)

An optimized-only repeat used the same seeds and saved plans and omitted the naive kernel. The raw classical kernel took 39.62 ms in the first process and 234.06 ms in the second. The 512-row batch took 38.17 and 36.53 ms. oneDNN took 35.76 and 35.21 ms. The anomaly survives removal of the naive kernel. The telemetry records active GPU frequency changes and power-throttle flags during the processes, including verification. It is process-level data and cannot identify the cause of an individual kernel's slowdown. [Optimized-only readings](optimized-only/matched.jsonl) · [Round 11 telemetry](optimized-only/telemetry-11.jsonl) · [Round 12 telemetry](optimized-only/telemetry-12.jsonl)

The focused repeat used only the saved classical plan, the 512-row batch, and the two vendor methods. It reduced the live algebraic scratch to 168 MiB. The first round favored raw classical. The second reproduced the raw classical slowdown with the smaller set of plans. Both rounds favored the vendor kernels. [Focused readings](focused/matched.jsonl) · [Round 11 telemetry](focused/telemetry-11.jsonl) · [Round 12 telemetry](focused/telemetry-12.jsonl)

| Focused 4096³ comparison | Raw classical | 512-row Strassen | oneMKL | oneDNN |
| --- | ---: | ---: | ---: | ---: |
| Round 11, ms | 36.00 | 36.72 | 34.77 | 34.82 |
| Round 12, ms | 130.31 | 60.89 | 47.93 | 47.50 |

## Same-layout refinements

At 1024³, the fixed row candidates stayed near 0.75 ms. The 128×128 grid took 0.744 ms in the held-out rounds. At 2048³, the row schedule stayed near 4.98 ms. The 128×512 grid took 5.90 ms. At fixed row geometry, 64-byte plane padding, the Winograd forms, and 2D block transform messages kept the 2048³ medians within roughly 1% of the unpadded row schedule. The same matched run put classical at 4.44 ms and oneDNN at 4.40 ms. [Held-out layout comparisons](layout/matched.jsonl) · [2048 device phases and screening](layout/2048/screening.jsonl)

At 4096³, the initial phase screen put the unpadded 512-row batch at 3.58 ms packing, 30.97 ms in products, and 1.60 ms recombining. Within that screening process, product medians later moved above 40 ms for both the candidates and their paired controls. Packing medians stayed near 3.5–4.0 ms across the variants. This variation makes the independently interleaved rounds the basis for crossover claims. [4096 device phases and paired screen](layout/4096/screening.jsonl)

## Numerical acceptance

Across 238 matched method runs, all 1,666 ordinary full-matrix checks passed, with a worst scaled error of 0.075 times the bound. The panel layouts ran the normal exact, dense, zero, identity, and cancellation cases. Targeted structural cancellation at 1024³ also reproduced the distinction between the two seven-product formulas. With a structurally zero upper-left quadrant, the Strassen panel exceeded tolerance at 41,277 elements and the worst scaled error was 7.63 times the bound. Its lower-left diagnostic passed. Winograd passed the upper-left test and exceeded tolerance at 74,401 elements in the lower-left test, with a worst scaled error of 12.59 times the bound. Classical passed both. The panel modes are explicit research plans. [Per-element diagnostics](layout/stress.jsonl) · [38 core tests](ctest-core.log) · [39 vendor-enabled tests](ctest-vendors-replay.log)

## Reproduction

Run from the repository root with the regular and oneDNN/oneMKL builds already configured. The commands give the sequence an absolute one-hour budget and use a fresh output directory.

```bash
src=results/algo/strassen-panels
out=build/strassen-panel-replay
limit=$(($(date +%s) + 3600))
python "$src/guard.py" --deadline "$limit" --admit-mib 1100 -- cmake --build build -j 3
python "$src/guard.py" --deadline "$limit" --admit-mib 1100 -- cmake --build build-baselines -j 3
python "$src/guard.py" --deadline "$limit" --admit-mib 580 -- \
  c++ -std=c++20 -O2 -Iinclude "$src/sweep.cpp" build/libgemm_core.a -lze_loader -o build/sweep-panels
python "$src/guard.py" --deadline "$limit" --admit-mib 580 -- \
  /opt/intel/oneapi/compiler/latest/bin/icpx -std=c++20 -O2 -Iinclude "$src/sweep.cpp" \
  build-baselines/libgemm_core.a -lze_loader -o build-baselines/sweep-panels
bash "$src/run-primary.sh" "$out" "$limit"
bash "$src/run-large.sh" "$out/4096" "$limit"
bash "$src/run-refinement.sh" "$out" "$limit"
bash "$src/run-large-refinement.sh" "$out" "$limit"
bash "$src/run-optimized-only.sh" "$out" "$limit"
bash "$src/run-focused.sh" "$out" "$limit"
```

For a fixed-plan replay, use `build/gemm bench --plan "$src/4096/batch-512.plan" --gpu-limit-mib 768 --host-limit-mib 768 --scratch-limit-bytes 268435456 --repeats 30`. Use the Release executable under `build-baselines` for performance comparison. A saved 0 row or column panel dimension selects the entire corresponding quadrant dimension.

The initial row and grid campaigns were configured before the final layout variants and their tests were added. The sources for the earlier native kernels kept their existing plan keys and were replayed unchanged in the final comparator. The per-campaign JSONL records include the C++ build and source fingerprints.

Published Strassen GPU work uses batching and fusion to trade workspace and communication against arithmetic, with crossover points measured for its own kernels and GPU. The Intel comparisons above use raw Level Zero and the separately specified strict-FP32 vendor controls. [Huang, Yu, and van de Geijn](https://arxiv.org/abs/1808.07984)
