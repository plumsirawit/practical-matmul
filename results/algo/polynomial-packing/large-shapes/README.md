# Large-shape capacity and tuning check

This follow-up compares complete plans on `4096,256,4096` and `4096,4096,4096` on the same integrated Intel Arc GPU. It interleaves three classical geometries, two geometries for the two-point plan, the four-point plan, a direct split with the same leaf as `pass2-y8`, the naive kernel, oneMKL, and oneDNN. Each of two process rounds uses a different seed, five warmups, and 20 resident and 20 end-to-end samples per method. All methods must pass the six held-out cases and a separate performance input using the existing FP32 tolerance. [Device probe](device.json)

The original experiment independently tuned eight classical leaf shapes, comparing 79 candidates with a 45-second search budget per leaf. That selected kernels for the two- and four-point constructions. This follow-up ranks full plans with their packing and projection costs included. The search covers the configurations recorded here. [Original search and result](../README.md) · [Candidate preparation](prepare.cpp)

## Memory accounting

The GPU uses system RAM. At the start of the follow-up Linux reported about 6 GiB available. The harness compares the tracked allocation total with half of the current `MemAvailable` and enforces separate device and host limits. The host budget includes pinned staging and the independent FP64 reference and acceptance scale. [Wide starting environment](wide/starting-environment.log) · [Square starting environment](square/starting-environment.log)

| 4096³ configuration | Device allocations | Host staging and reference | Combined |
| --- | ---: | ---: | ---: |
| Single classical verification | 192 MiB | 576 MiB | 768 MiB |
| Single two-point verification | 448 MiB | 576 MiB | 1024 MiB |
| Single four-point verification | 576 MiB | 576 MiB | 1152 MiB |
| Matched comparison with all live plans | 1536 MiB | 768 MiB | 2304 MiB |

The table rounds to whole MiB and excludes the small CPU reduction row and driver-internal storage. The comparator caps were raised to **1664 MiB device** and **896 MiB host** from the default 512 MiB each. A single fully verified classical 8192³ run would request about 3 GiB combined in explicit-copy mode. That is already near half of the available memory observed here, before a polynomial scratch allocation or additional comparison workspaces. The full CPU reference grows cubically as well. [Host admission code](../../../../src/benchmark.cpp) · [Comparator admission code](../../../../baselines/compare.cpp)

## Short-reduction result

Median of the two resident run medians on `4096,256,4096`, in milliseconds.

| Plan | Resident median |
| --- | ---: |
| Classical, 32-element prefetch | **2.289** |
| Classical, 16-element double buffering | 2.303 |
| Classical, wider output tile | 2.420 |
| Two points, four row subgroups | 4.483 |
| Two points, eight row subgroups | 4.809 |
| Direct two-way split, eight row subgroups | 4.612 |
| Four points, eight row subgroups | 8.020 |
| oneMKL | 2.417 |
| oneDNN | 2.421 |

All 140 full-matrix checks passed. Using four row subgroups lowered the two-point median by about 7% in this comparison, with the preferred geometry faster in both rounds. The scratch allocation was 136 MiB for the two-point plans and 264 MiB for four points. The four-point plan writes and rereads four full output matrices before the final projection, so the quadratic traffic is particularly costly at this short reduction dimension. [Raw wide-shape samples and verification](wide/matched.jsonl)

## Full square result

All ten methods ran at 4096³ and passed 140 full-matrix checks across two rounds. Admission snapshots reported 5656 and 6079 MiB available, with AC online and the performance profile active. The matching process took several minutes per round to verify and sample the shape. [Raw square timings and environment](square/matched.jsonl) · [Round log](square/matched.log)

Resident latency in milliseconds. Both rounds use the same fixed plan definitions and different seeds.

| Plan | Round 1 | Round 2 | Median of round medians |
| --- | ---: | ---: | ---: |
| Classical, 16-element double buffering | 46.84 | 51.94 | 49.39 |
| Classical, 32-element prefetch | 76.21 | 75.11 | 75.66 |
| Classical, wider output tile | 105.38 | 100.11 | 102.74 |
| Two points, four row subgroups | 80.74 | 87.33 | 84.03 |
| Two points, eight row subgroups | 69.40 | 72.81 | 71.11 |
| Direct two-way split, eight row subgroups | 321.21 | 73.69 | 197.45 |
| Four points, eight row subgroups | 85.14 | 74.66 | 79.90 |
| oneMKL | 44.54 | 49.81 | 47.17 |
| oneDNN | 44.12 | 49.87 | **47.00** |

The preferred two-point geometry switched to eight row subgroups at the full square and was faster than the four-subgroup version in both rounds. It still took 48% and 40% longer than the fastest classical Level Zero candidate in their corresponding rounds. The same-leaf direct split varied sharply between rounds, so the wide-run timings and the smaller matched experiments provide a clearer evaluation-basis comparison. The raw samples retain the variation. [Paired timing records](square/matched.jsonl)

## Reproduce

The preparation helper builds modules and writes candidate files using the existing runtime and cache. It performs no matrix timing. The comparator uses a shared CPU reference per case, verifies each candidate, then records timings. This avoids computing the same reference separately for each fixed candidate.

```bash
out=results/algo/polynomial-packing/large-shapes
c++ -std=c++20 -O2 -Wall -Wextra -I include "$out/prepare.cpp" \
    build/libgemm_core.a -lze_loader -o build/prepare-packing

for setting in wide:4096,256,4096 square:4096,4096,4096; do
  name=${setting%:*}
  shape=${setting#*:}
  dir="build/packing-$name"
  ./build/prepare-packing "$shape" "$dir" build-baselines/kernel-cache
  for round in 1 2; do
    ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0 timeout -k 5s 390s \
      ./build-baselines/baselines/gemm-compare --plan "$dir/classical-pipeline.plan" \
        --reference-plan "$dir/classical-prefetch.plan" --reference-plan "$dir/classical-wide-tile.plan" \
        --reference-plan "$dir/pass2-y4.plan" --reference-plan "$dir/pass2-y8.plan" \
        --reference-plan "$dir/direct2-y8.plan" --reference-plan "$dir/pass4-y8.plan" \
        --require-all --gpu-limit-mib 1664 --host-limit-mib 896 --warmups 5 --repeats 20 \
        --seed "$(( 9620 + round ))" --round "$round" --results "$dir/matched.jsonl"
  done
done
```
