# Finite polynomial packing for GEMM

**Tuned classical Level Zero won all three matched rounds at every tested shape.** The closest polynomial plan was the two-point version at 2048³, with a 5.58 ms resident median versus 4.45 ms for tuned classical. It also exposed FP32 cancellation in the coefficient-imbalance diagnostic. [Matched GPU results](matched.jsonl) · [Diagnostic results](numeric-stress.jsonl)

The larger-shape follow-up tests 4096-wide workloads and compares complete-plan geometries under the laptop's memory limits. [Capacity and tuning follow-up](large-shapes/README.md)

Pass in arXiv v2 gives a constructive $O(n^{9/4+\gamma})$ integer-arithmetic algorithm for each fixed $\gamma>0$. The exponent bound concerns exact scalar arithmetic. Shpilka's Theorem 1.2 bounds the base side of an explicit near-limit algorithm by $2^{(1/\varepsilon)^{O(1)}}$. This is an asymptotic upper bound with unspecified constants. The November follow-up states equality of the exponent in the formal arithmetic-circuit model. The three results concern operation counts, with different finite-size and numerical questions for FP32 GEMM. [Pass §§3–4](https://arxiv.org/html/2610.28627v2) · [Shpilka Theorem 1.2](https://eccc.weizmann.ac.il/report/2026/281/) · [November result](https://mathcommunity.github.io/oai-math-revised/papers/The-matrix-multiplication-exponent-is-nine-fourths-November-24-2026/)

## Finite cost of the recursive construction

The bookkeeping in Pass's Theorem 4.3 gives a concrete scale check. For the primal case $c=2,d=1$, the proof uses $u=4,w=8,\Lambda=4$. After one round $L_1=3$ and $v_1=w^2\Lambda=256$. Its padded batch evaluates $E_1=64w^9(2L_1-1)^6=134{,}217{,}728{,}000{,}000$ leaf scalar multiplications to supply the identity, before the cost of linear operations and any extra work in formal coefficient extraction. That bookkeeping is eight million times $256^3$. The proof keeps the batch cost when retaining one result. These counts describe this specific finite parameter choice and its padding, with room for instance-specific pruning. Other extractions may have different finite costs. [Pass Theorem 4.3 and Corollary 4.4](https://arxiv.org/html/2610.28627v2#S4.SS2)

For the proof's chosen $w=\lceil(c+2)^{2d}/(d+1)\rceil$, any growing round has $\Lambda\ge4$. A base side at most 4096 therefore requires $w\le32$. Already $d=2$ gives $w\ge86$, and with $d=1$ only $c=2$ satisfies both $w\le32$ and $w\ge2c^2$. The proof's padded count thus gives these three growing-round instances through side 4096. [Pass parameter definitions](https://arxiv.org/html/2610.28627v2#S4.SS2)

| Rounds | Base side | Padded batch count relative to classical $v^3$ |
| ---: | ---: | ---: |
| 1 | 256 | $8.00\times10^6$ |
| 2 | 1024 | $4.39\times10^{10}$ |
| 3 | 4096 | $1.93\times10^{14}$ |

## Finite specialization

The exact integer checker implements the encoder, telescoping decoder, and epsilon projection of Pass's Theorem 3.1 for two small parameter choices. It tests every pair of basis inputs. For $a=b=2,c=1,t=5$, restrict the translated middle operand $Q$ to two coefficients. At $\varepsilon=1$, the source polynomial is

$$
W(z) = (A_0+A_1z)\bigl(P_0(z)+z^2Q(z)-z^5P_1(z)\bigr).
$$

The coefficients $W_1,W_3,-W_6$ are three independent two-term contractions with the same left input. Setting each right polynomial to $B_1+B_0z$ gives the corresponding GEMM column panel. The exact checker also verifies this specialization at $\varepsilon=1$ for every basis pair. [C++ coefficient checks](../../../include/gemm/polynomial.hpp) · [Pass Theorem 3.1](https://arxiv.org/html/2610.28627v2#S3.SS1)

With the third coefficient of $Q$ present, the small packing uses one product with eight output coefficients in place of two full products with three coefficients each and one middle product dual to a three-coefficient product. That gives the proof's eight-versus-nine polynomial evaluation count. Recovering all outputs exactly by averaging the two epsilon evaluations would instead use up to 16 products. The GPU specialization selects the three coefficients that are already exact at a single epsilon and lowers them separately. [Pass polynomial effort and primal packing](https://arxiv.org/html/2610.28627v2#S3.SS1)

At the scalar block level, the projected map sends six independent right coefficients to the six independent entries of the linear map from the two left coefficients to three outputs. This flattening has rank six, so any bilinear algorithm for this restricted map needs at least six products. The projected plan reaches that count. Pass's later role exchanges and composition address a larger tensor than this specialization. [Exact specialization check](../../../include/gemm/polynomial.hpp) · [Pass §§3.2–4](https://arxiv.org/html/2610.28627v2#S3.SS2)

The GPU plan lowers the selected middle coefficient independently across the columns, so any number of column panels and rectangular dimensions work. Two evaluations at $z=\pm1$ give $A_0B_0+A_1B_1$ by averaging $(A_0+A_1)(B_0+B_1)$ and $(A_0-A_1)(B_0-B_1)$. Four points tensor this identity on two polynomial variables. A fused encoder writes the evaluation operands, the same verified ordinary GEMM runs on each point, and a final kernel computes the normalized coefficient sum. Independent point products write distinct scratch blocks. A Level Zero barrier separates packing, product execution, and projection.

For $s$ evaluation points and $k=\lceil M/s\rceil$, both evaluation and direct-split plans have a nominal count of $sNkP$ scalar products, including any padding. Their reusable scratch holds $s(Nk+kP+NP)$ FP32 entries before block alignment. The direct-split control copies the original $K$ slices, runs identical leaf kernels, and sums their outputs. It isolates the evaluation basis from splitting, temporary traffic, and scheduling. Both paths include every phase in resident and end-to-end timings. [GPU implementation](../../../kernels/polynomial_middle.cl) · [Plan construction](../../../src/plan.cpp)

## Benchmark design

For each full shape, the two-point and four-point leaf shapes were tuned separately in the existing classical grid. The comparison replays each leaf unchanged on both the corresponding Pass-derived plan and its direct-split control. The classical controls are the saved tuned Level Zero plans. oneMKL and oneDNN use the same Intel Arc GPU, and oneDNN uses strict FP32 math and accumulation. Three processes rotate shape order and interleave methods within a shape, with eight warmups and 40 measured samples per method and timing mode. The existing FP32 tolerance and reference routines are used for acceptance. [Leaf tuning](leaf-tuning.jsonl) · [Raw profiles](standalone.jsonl) · [Matched rounds](matched.jsonl)

The leaf grid allowed 79 candidates and 45 seconds per leaf shape. The two-point 2048 leaf reached the time limit during screening and used a fully verified finalist. The same saved leaf is used for both two-point schedules, with a 2.27 ms standalone resident median for one leaf product. [Leaf selections](leaf-tuning.jsonl)

At 2048 the standalone device timeline measured 4.50 ms in the two-point polynomial product phase and 0.99 ms in packing and projection. Four points changed the product phase to 4.44 ms and increased packing and projection to 1.34 ms. Global scratch increased from 64 MiB to 96 MiB. [Device phase records](standalone.jsonl)

The core test suite passed 30 tests and the vendor-enabled suite passed 31. Bring-up also saved and replayed the four-point plan on a ragged shape. [Core tests](ctest-core.log) · [Vendor-enabled tests](ctest-vendors.log) · [Ragged replay](smoke.log)

## Matched results

Resident latency in microseconds, reported as the median of three process medians.

| Shape | Classical Level Zero | Pass two-point | Direct split two | Pass four-point | Direct split four | oneMKL | oneDNN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512×512×512 | **90.78** | 152.27 | 152.36 | 175.94 | 176.17 | 94.24 | 92.70 |
| 513×257×519 | 74.69 | 123.66 | 123.48 | 152.45 | 152.04 | 72.82 | **72.12** |
| 1024×1024×1024 | **593.88** | 833.33 | 831.92 | 940.43 | 943.99 | 606.26 | 603.04 |
| 2048×2048×2048 | 4449.72 | 5583.14 | 5590.46 | 5873.99 | 5869.12 | **4395.95** | 4398.86 |

Both polynomial variants stayed within 0.5% of their matched direct-split controls by median on every shape. At 2048 the two-point plan was 25–29% slower than classical across the paired resident rounds. Including upload and download, its median was 6.52 ms versus 5.39 ms for classical and 5.34 ms for oneDNN. [Raw resident and end-to-end samples](matched.jsonl)

All 672 standard full-matrix checks passed. The maximum scaled error was 0.037 of its allowed bound. The run retained 7,680 timing samples across 96 series. The Intel Arc `8086:64a0` ran on AC in the performance profile, with CPU package snapshots of 61–71 °C. [Correctness and environment records](matched.jsonl)

## Cancellation diagnostic

The separate `--stress-packing` diagnostic places large entries in opposite halves of $K$ in $A$ and $B$. Every term in the original dot products multiplies a large entry by a small entry. The sign evaluations introduce products of two large entries that cancel when extracting the middle coefficient. The check uses the same FP64 reference and FP32 acceptance bound. [Diagnostic generator](../../../src/reference.cpp) · [Raw diagnostic records](numeric-stress.jsonl)

| Shape | Pass two-point failures | Worst error / bound | Pass four-point failures | Worst error / bound |
| --- | ---: | ---: | ---: | ---: |
| 512³ | 175,165 | 11.72× | 143,930 | 7.83× |
| 1024³ | 916,648 | 32.63× | 864,113 | 23.81× |

The classical plans and all four direct-split controls passed this diagnostic. The same split is accurate without forming the cross products. The evaluation basis thus brought no consistent speed advantage and introduced cancellation in the measured cases. [Diagnostic summaries](numeric-stress.jsonl)

## Reproduce

Build the core and optional vendor comparator from the repository root. The following replays one matched square shape and its numerical diagnostic. [Core build](../../../README.md) · [Vendor build](../../../baselines/README.md)

```sh
out=results/algo/polynomial-packing
ctest --test-dir build --output-on-failure
ctest --test-dir build-baselines --output-on-failure

./build/gemm tune --shape 1024,512,1024 --advanced-tiles --max-candidates 79 \
  --budget-seconds 45 --warmups 7 --repeats 24 --seed 9401 \
  --save-plan build/leaf-1024-2.plan --results build/packing-leaf.jsonl
./build/gemm bench --algorithm pass_middle2 --shape 1024,1024,1024 \
  --leaf-plan build/leaf-1024-2.plan --warmups 7 --repeats 30 --seed 9402 \
  --save-plan build/packing-1024.plan --results build/packing-standalone.jsonl

ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0 timeout -k 5s 160s \
  ./build-baselines/baselines/gemm-compare --plan results/milestone-6/pilot/agent-large.plan \
  --reference-plan "$out/pass_middle2-1024.plan" --reference-plan "$out/split_coeff2-1024.plan" \
  --reference-plan "$out/pass_middle4-1024.plan" --reference-plan "$out/split_coeff4-1024.plan" \
  --require-all --warmups 8 --repeats 40 --seed 9411 --round 1 --results build/packing-matched.jsonl

./build/gemm bench --plan "$out/pass_middle2-1024.plan" --stress-packing \
  --seed 9402 --repeats 10 --results build/packing-stress.jsonl
```

The final command reproduces the FP32 acceptance failure and returns exit code 1.

The [local-fusion follow-up](local-fusion/README.md) measures both two-point plans without global scratch and compares subgroup scheduling, register allocation, row-band traversal, and nearby pitches.
