#!/usr/bin/env bash
set -euo pipefail

src=results/algo/strassen-panels
out=${1:?usage: bash run-large-refinement.sh SUMMARY_DIR DEADLINE_EPOCH}
limit=${2:?usage: bash run-large-refinement.sh SUMMARY_DIR DEADLINE_EPOCH}
guard=(python "$src/guard.py" --deadline "$limit" --admit-mib 2450 --)
nearby_guard=(python "$src/guard.py" --deadline "$limit" --admit-mib 1810 --)
leaf=results/milestone-5/classic-2048.plan
base=results/algo/polynomial-packing/large-shapes/square/classical-pipeline.plan
mkdir -p "$out/3072" "$out/layout/4096"
"${nearby_guard[@]}" build-baselines/sweep-panels "$leaf" "$out/3072" build/kernel-cache \
    8300 --prepare-nearby 2>&1 | tee "$out/3072/builds.log"
"${guard[@]}" build-baselines/sweep-panels "$leaf" "$out/layout/4096" build/kernel-cache \
    8301 --prepare-large 2>&1 | tee "$out/layout/4096/builds.log"
"${guard[@]}" build-baselines/sweep-panels "$out/4096/grouped.plan" "$out/layout/4096" build/kernel-cache \
    8302 --layout "$out/4096/batch-512.plan" 2>&1 | tee "$out/layout/4096/screening.log"

export ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0
for round in 9 10; do
    args=(--plan "$out/3072/classical.plan")
    for variant in classical-prefetch classical-band4 grouped batch-384 block-io-384 block-io-192; do
        args+=(--reference-plan "$out/3072/$variant.plan")
    done
    "${nearby_guard[@]}" timeout -k 4s 340s build-baselines/baselines/gemm-compare "${args[@]}" \
        --gpu-limit-mib 900 --host-limit-mib 760 --require-all --warmups 8 --repeats 30 \
        --seed "$((8300+round))" --round "$round" --results "$out/3072/matched.jsonl" 2>&1 | tee -a "$out/3072/matched.log"
done

for round in 11 12; do
    args=(--plan "$base"
          --reference-plan "$out/layout/4096/classical-band4.plan"
          --reference-plan "$out/layout/4096/classical-band8.plan"
          --reference-plan "$out/4096/batch-512.plan"
          --reference-plan "$out/layout/4096/best-block-io.plan"
          --reference-plan "$out/layout/4096/best-padded.plan"
          --reference-plan "$out/layout/4096/best-winograd.plan")
    "${guard[@]}" timeout -k 4s 470s build-baselines/baselines/gemm-compare "${args[@]}" \
        --gpu-limit-mib 1280 --host-limit-mib 1120 --require-all --warmups 8 --repeats 30 \
        --seed "$((8300+round))" --round "$round" --results "$out/layout/4096/matched.jsonl" 2>&1 | tee -a "$out/layout/4096/matched.log"
done
