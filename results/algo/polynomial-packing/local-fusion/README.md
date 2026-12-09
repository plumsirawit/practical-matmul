# Workgroup fusion for two-way GEMM

Tuned classical Level Zero won all nine matched square comparisons against the fused two-point and Strassen plans. The direct split recovered most of the scratch and dispatch overhead at 1024³. The signed polynomial plan still took 27% longer than classical in the primary round medians at that shape. At 2048³ both fused variants slowed sharply even though their compiled kernels reported zero spill bytes. [Matched samples](matched.jsonl) · [2048 build resources](2048/builds.jsonl)

## GPU experiment

For each output tile, two 16-lane subgroups calculate the two contributions in parallel. The direct variant reads disjoint K halves. The signed variant reads both halves per subgroup, forms the two operands in registers, and applies the half-sum in the epilogue. The second subgroup writes its result into shared local memory (SLM). After one workgroup barrier, the first combines it with its register tile and stores C. This takes one GPU dispatch and zero application-managed global scratch. It uses 2 or 4 KiB of SLM per workgroup in this experiment. The new kernels require K divisible by 32 and P divisible by 16. Rectangular shapes within the 2D block surface limits and row tails are supported. [Kernel](../../../../kernels/coefficient_local.cl) · [Plan construction](../../../../src/plan.cpp)

The primary experiment paired the existing tuned classical plans and staged two-point and Strassen plans with seven new configurations. The main fused geometry inherited the tuned half-K leaf's registers, tile, and operand schedule. The alternate used two tile rows per workgroup, an 8×32 output tile per subgroup, and double-buffered operand loads. The row-band pair kept the entire kernel geometry and schedule fixed. Untimed reference generation was shared across methods per shape. Three independent processes rotated shape order and used eight warmups and 30 measured samples per method and timing boundary. The laptop ran on AC with the performance platform profile, with CPU package snapshots of 61–69 °C. All 945 full-matrix checks passed. [Build grid and resource logs](2048/builds.jsonl) · [Raw measurements and verification](matched.jsonl)

Resident time in microseconds, median of three process medians. End-to-end includes upload and download.

| Plan | 512³ | 1024³ | 2048³ | 2048³ end-to-end |
| --- | ---: | ---: | ---: | ---: |
| Tuned classical Level Zero | 90.88 | 588.58 | 4434.99 | 5384.10 |
| Classical, four-row workgroup bands | 90.81 | 591.60 | 4496.76 | 5424.16 |
| Staged direct split | 151.80 | 847.06 | 5561.80 | 6512.53 |
| Fused direct split | 99.20 | 599.89 | 8844.31 | 9795.53 |
| Fused direct split, four-row bands | 99.69 | 606.54 | 10227.84 | 11176.68 |
| Staged two-point polynomial | 150.92 | 843.96 | 5546.60 | 6498.37 |
| Fused two-point polynomial | 229.81 | 749.97 | 14700.77 | 15679.84 |
| Fused two-point polynomial, four-row bands | 242.65 | 759.87 | 17752.25 | 18709.00 |
| Packed Strassen | 163.09 | 817.92 | 5237.28 | 6181.58 |
| Grouped Strassen | 159.39 | 803.89 | 5207.27 | 6153.44 |
| oneMKL | 96.42 | 617.52 | 4397.67 | 5353.06 |
| oneDNN | 94.27 | 609.77 | 4394.11 | 5360.76 |

## Arithmetic and data movement

The finite polynomial identity uses two half-K GEMMs, which together perform the same nominal number of scalar products as the full classical GEMM. Earlier device timestamps at 2048³ measured about 4.50 ms for the staged product phase and another 0.99 ms for packing and projection, with 64 MiB of reusable global scratch. The staged direct control paid similar overhead and ran close to the signed plan in both matched studies. In the fused variant the signed path issues loads for both K halves in each subgroup and repeats the additions in each output tile. The direct path loads one half per subgroup. At 1024³ the 0.600 vs 0.750 ms pair reported zero spills in both kernels, so spill elimination alone cannot erase that gap. [Original phase timings](../standalone.jsonl) · [Fused resource logs](1024/builds.jsonl)

One-level Strassen computes seven half-order products, so its leaf multiplication work is 87.5% of classical. At a sustained classical rate, a 4.435 ms classical run gives an idealized budget of about 0.554 ms for the extra work. Earlier packed and grouped traces took roughly 1.2 ms for packing and recombination alone. In the AC comparison above, allowing the seven products to reorder within one compute queue reduced resident time by about 0.6% at 2048³. Relaxed ordering allows the driver to reorder commands between barriers. The timing does not establish concurrent execution. The earlier seven-way SLM variant was also slower at 2048³. [Strassen phase and scheduling experiments](../../../milestone-5/advanced/README.md) · [Level Zero command lists](https://oneapi-src.github.io/level-zero-spec/level-zero/latest/core/PROG.html)

## Register allocation and locality

In a two-round follow-up, the same fused polynomial geometry at 512³ went from 231 to 123 µs when the request changed from the default register mode to 256 GRFs. The compiler-reported spill allocation fell from 2,816 bytes to zero. Classical averaged 91 µs over those two process medians. At 1024³, forcing 256 GRFs removed the alternate geometry's 6,144 spill bytes and reduced its median from 2.79 ms to 0.81 ms. The base geometry already reported zero spills and changed from 752 to 757 µs. This isolates register pressure as one cause of the slow variants. [Register and Strassen timings](follow-up/matched.jsonl) · [512 resources](follow-up/512/builds.jsonl) · [1024 resources](follow-up/1024/builds.jsonl)

Level Zero reported an 8 MiB device cache and one compute-capable queue. The two input matrices are 8 MiB total at 1024³ and 32 MiB at 2048³. Changing workgroup traversal to four-row bands barely affected the classical plan and made both workgroup-fused variants slower at 2048³. For staged grouped Strassen, changing only each leaf's workgroup order to the same bands was 1–2.5% slower in both follow-up rounds at 512³ and 1024³. This probes workgroup locality through timing. No per-kernel cache-hit counters were collected. [Cache property query](builds.log) · [Strassen traversal pairs](follow-up/matched.jsonl)

Changing the shape to `2048,2016,2032` moved both input row pitches away from 8 KiB while retaining the same kernel geometry. The arithmetic count fell by 2.3%. Across two process rounds, the fused direct and signed plans took 7.89 and 13.36 ms, down from 8.84 and 14.70 ms at 2048³. The classical control took 4.36 ms, and the staged direct and signed controls took 5.48 and 5.50 ms. Pitch and shape affect the cost, but the large slowdown survives this perturbation. The direct kernel reports 1,536 bytes of compiler-allocated private memory here and at 2048³. The signed kernel reports neither private memory nor spills at these dimensions. The timing and resource data leave the contributions from cache misses, operand throughput, and residency unresolved. [Near-square timing samples](follow-up/pitch/matched.jsonl) · [Compiled resources](follow-up/pitch/builds.jsonl)

## Correctness and research implications

All 1,337 full-matrix checks in the three benchmark campaigns passed, with a maximum scaled error of 0.044 of the acceptance bound. In the targeted coefficient-imbalance test at 512³ the fused direct split passed. The spill-free signed variant failed 174,875 elements, with a worst error of 11.0 times the bound. The added cross terms are large in this input pattern and cancel only after the two FP32 products have accumulated. Fusion removes scratch while keeping that numerical failure mode. [Stress records](follow-up/stress.jsonl) · [33 core tests](ctest-core.log) · [34 vendor-enabled tests](ctest-vendors.log)

Eliminating global intermediates can pay off when there is enough work per output tile, as the direct split at 1024³ shows. A practical subcubic plan for this device would need a finite reduction in products, enough independent tiles to sustain throughput, and transforms that fit within the arithmetic savings and the FP32 error bound. A concrete next comparison would keep one-level Strassen's seven-product schedule and hold the output tile geometry fixed while bounding the lifetime of transformed panels. Packed-panel reuse should be measured against bytes moved and product rate, alongside independent products scheduled in the same grid. The current fused kernels and four-row bands give controls for that work. [Strassen fusion and panel reuse reference](https://jianyuhuang.com/papers/sc16.pdf)

## Reproduction

From the repository root, build the regular and vendor-enabled trees with the existing Level Zero, oneMKL and oneDNN configuration, then run the fixed experiments into a fresh output directory.

```sh
src=results/algo/polynomial-packing/local-fusion
out=build/local-fusion-replay
cmake --build build
cmake --build build-baselines
c++ -std=c++20 -O2 -Wall -Wextra -Iinclude "$src/prepare.cpp" \
  build/libgemm_core.a -lze_loader -o build/prepare-local
bash "$src/run.sh" "$out"
bash "$src/run-follow-up.sh" "$out" "$out/follow-up"
ctest --test-dir build --output-on-failure
ONEAPI_DEVICE_SELECTOR=level_zero:gpu ctest --test-dir build-baselines --output-on-failure
```

The primary archive used the initial local-fusion code. The follow-up source hash additionally includes row-band support for staged leaves and its regression test. The existing primary native plan keys stayed valid. The first follow-up preparation attempt hit the helper's default zero-scratch limit. It produced no timings and was retried with the 256 MiB scratch allowance. [Initial build log](follow-up/512/builds-initial.jsonl) · [Revised preparation grid](prepare.cpp)
