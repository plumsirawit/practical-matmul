#!/usr/bin/env bash
set -euo pipefail

src=results/algo/strassen-panels
out=${1:?usage: bash run-large.sh OUTPUT_DIR DEADLINE_EPOCH}
limit=${2:?usage: bash run-large.sh OUTPUT_DIR DEADLINE_EPOCH}
mkdir -p "$out"
guard=(python "$src/guard.py" --deadline "$limit" --admit-mib 2450 --)
"${guard[@]}" build-baselines/sweep-panels results/milestone-5/classic-2048.plan \
    "$out" build/kernel-cache 8000 --prepare-large 2>&1 | tee "$out/builds.log"

export ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0
classical=results/algo/polynomial-packing/large-shapes/square/classical-pipeline.plan
for round in 4 5; do
    "${guard[@]}" timeout -k 4s 470s build-baselines/baselines/gemm-compare \
        --plan "$classical" --reference-plan "$out/grouped.plan" --reference-plan "$out/batch-512.plan" \
        --reference-plan "$out/batch-256.plan" --reference-plan "$out/grid-512x512.plan" \
        --gpu-limit-mib 1280 --host-limit-mib 1120 --require-all --warmups 8 --repeats 30 \
        --seed "$((8000+round))" --round "$round" --results "$out/matched.jsonl" 2>&1 | tee -a "$out/matched.log"
done
