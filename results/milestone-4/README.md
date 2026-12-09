# Milestone 4 advanced classical GEMM

The strongest repeatable gain was at **128³**, where the raw Level Zero plan beat oneDNN in all six matched rounds. The engines were close on 256³, 512³, and 1024³. The new irregular-shape plan improved on the previous plan in all six rounds and still trailed oneDNN. A workgroup-local split-K kernel improved the matrix-vector-like shape against the project's naive baseline. [First matched series](matched.jsonl) · [Repeat series](matched-repeat.jsonl)

## Matched FP32 results

Times are the median of six process-run medians in microseconds. Each process interleaved methods within a shape and used 12 warmups and 100 measurements per method and timing boundary. The previous plans at 128³ and 256³ are the Milestone 2 winners. The 512³ and irregular references are the pre–Milestone 4 winners. The 1024³ reference was chosen with the earlier block-I/O grid, and the skinny reference is naive. [Raw timing distributions and verification](matched.jsonl) · [Repeat measurements](matched-repeat.jsonl)

| Shape `N×M×P` | Previous Level Zero | Milestone 4 device | Milestone 4 shared | oneMKL | oneDNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128×128×128 | 18.46 | **12.69** | 12.92 | 16.06 | 15.00 |
| 256×256×256 | 73.93 | 25.80 | 25.71 | 27.25 | **25.46** |
| 512×512×512 | 90.78 | **90.43** | 90.48 | 93.73 | 91.87 |
| 513×257×519 | 81.88 | 78.36 | 78.17 | 71.81 | **70.40** |
| 1024×1024×1024 | 605.47 | 594.60 | **594.58** | 604.77 | 602.94 |
| 1×4096×4096 | 745.55 | **667.87** | 676.24 | 684.36 | 680.11 |

The 128³ device plan was **1.18–1.29× faster than oneDNN** across the six paired rounds. It took **31.93 µs** end-to-end versus **34.16 µs** for oneDNN. On 1024³ the new device plan was 1.3–1.8% faster by resident speedup than the previous raw plan and 0.4–1.8% faster than oneDNN in these runs. The split-K plan reduced resident latency by about 10.4% versus naive on `1,4096,4096`, and ended close to the vendor results. The irregular plan remained about 11% higher in resident median latency than oneDNN. [First matched series](matched.jsonl) · [Repeat series](matched-repeat.jsonl)

Shared allocation medians stayed within 2% of the same device-allocation kernel on all six shapes. The shared workspace lets the CPU directly populate and read the three allocations outside the resident timer. Shared rows have no copy-based end-to-end metric. Both methods use warmed, reused inputs. These observations measure allocation paths under that reuse pattern. [Memory mode and samples](matched-repeat.jsonl)

## What the kernels did

- **Operand scheduling.** The new [block kernel](../../kernels/block_advanced_gemm.cl) varies 8-, 16-, and 32-element reduction tiles, register-tile geometry, one- or two-tile 2D prefetch, and register double buffering. The tuner chose double buffering for the three smaller squares and one-tile prefetch for the irregular shape and 1024³. The 1024³ chosen binary has three static hardware block prefetch sends. [Search outputs](search-large.jsonl) · [Native instruction diagnostics](instructions.log) · [Intel block-I/O extension](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroup_2d_block_io.html)
- **Register pressure.** In the 1024³ tuning screen, the same geometry with a K tile of 32 took **600.16 µs** serially and **586.97 µs** with one-tile prefetch. Double buffering spilled **2,880 bytes** with the default register mode and took **1,003.32 µs**. Requesting 256 GRFs removed the reported spills and brought double buffering back to **599.11 µs**. These are short interleaved tuning samples at a fixed layout. The selected 512³ pipeline used 128 GRFs with no reported spill. [Same-geometry ablation and native GRF metadata](instructions.log) · [Intel register allocation guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-0/small-register-mode-vs-large-register-mode.html)
- **Skinny shape.** The [split-K kernel](../../kernels/split_k_gemm.cl) assigns contiguous reduction tiles to different subgroups, then adds their partial sums in a fixed order using shared local memory inside one dispatch. The selected plan uses two subgroups per workgroup, four columns per lane, and 512 bytes of shared local memory per group. Aligned B row pitches use subgroup 2D loads. Other pitches use guarded scalar loads. [Skinny sweep](search-skinny.jsonl)
- **Matrix hardware.** The separate [XMX probe](../../kernels/xmx_probe.cl) multiplied an 8×16 FP16 input with a 16×16 FP16 input using FP32 accumulation. Three exact input cases passed under raw Level Zero, and the native binary contains a SIMD16 DPAS instruction. The benchmark tables use the existing strict FP32 contract. [Capability run](capabilities.log) · [Native instruction diagnostics](instructions.log) · [Intel matrix intrinsic specification](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroup_matrix_multiply_accumulate.html)

The final raw build passed 15 tests. The build with optional comparators passed 16. Across the six matched processes, all **1,470 full-matrix checks** passed and **38,400 timing samples** were retained. The maximum scaled FP32 error was below 0.030 of the acceptance bound. The runs used the existing Intel Arc `8086:64a0` driver stack on 9 December 2026, with the platform in `performance` mode and the battery discharging. Package thermal snapshots were 53–67 °C. [Final tests](tests-final.log) · [Environment and correctness records](matched-repeat.jsonl)

## Replay and retune

Build the core using the [project instructions](../../README.md) and the vendor comparison using the [optional baseline instructions](../../baselines/README.md). The advanced search is opt-in and uses an expanded candidate budget unless `--max-candidates` is supplied. Older saved plan formats remain replayable under their original device and compiler compatibility checks.

```sh
./build/gemm bench --plan results/milestone-4/tails.plan --repeats 100
./build/gemm bench --plan results/milestone-4/tails.plan --memory shared --repeats 100
./build/gemm xmx-probe

./build/gemm tune --shape 513,257,519 --advanced-tiles --max-candidates 119 \
  --budget-seconds 150 --repeats 50 --save-plan build/m4-retuned.plan \
  --results build/m4-retuned.jsonl
```

```bash
old_small=$(jq -er 'select(.stage=="selection" and .shape_nmp==[128,128,128]) | .selection.saved_plan' results/milestone-2-quick-a.jsonl)
old_medium=$(jq -er 'select(.stage=="selection" and .shape_nmp==[256,256,256]) | .selection.saved_plan' results/milestone-2-quick-a.jsonl)
old=(--reference-plan "$old_small" --reference-plan "$old_medium" \
     --reference-plan results/exploration/tuned-square.plan \
     --reference-plan results/exploration/tuned-irregular.plan \
     --reference-plan results/milestone-4/large-legacy.plan)
plans=(small medium square tails large skinny)
for round in 1 2 3 4 5 6; do
    args=()
    for index in "${!plans[@]}"; do
        i=$(( (index + 2 * (round - 1)) % ${#plans[@]} ))
        args+=(--plan "results/milestone-4/${plans[i]}.plan")
    done
    ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0 timeout -k 5s 150s \
      ./build-baselines/baselines/gemm-compare "${args[@]}" "${old[@]}" --require-all --compare-shared \
      --warmups 12 --repeats 100 --round "$round" --results build/m4-replay.jsonl
done
```

The selected configurations and candidate logs are available for [128³](search-small.jsonl), [256³](search-medium.jsonl), [512³](search-square.jsonl), [the irregular shape](search-tails.jsonl), [1024³](search-large.jsonl), and [the skinny shape](search-skinny.jsonl). [First run transcript](matched.log) · [Repeat transcript](matched-repeat.log)
