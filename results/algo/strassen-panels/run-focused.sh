#!/usr/bin/env bash
set -euo pipefail

src=results/algo/strassen-panels
out=${1:?usage: bash run-focused.sh SUMMARY_DIR DEADLINE_EPOCH}
limit=${2:?usage: bash run-focused.sh SUMMARY_DIR DEADLINE_EPOCH}
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0
mkdir -p "$out/focused"
base=results/algo/polynomial-packing/large-shapes/square/classical-pipeline.plan
for round in 11 12; do
    python "$src/guard.py" --deadline "$limit" --admit-mib 1870 \
        --telemetry "$out/focused/telemetry-$round.jsonl" -- \
        timeout -k 4s 410s build-baselines/baselines/gemm-compare --plan "$base" \
        --reference-plan "$out/4096/batch-512.plan" --no-naive --require-all \
        --gpu-limit-mib 720 --host-limit-mib 1100 --warmups 8 --repeats 30 \
        --seed "$((8300+round))" --round "$round" --results "$out/focused/matched.jsonl" 2>&1 | tee -a "$out/focused/matched.log"
done
