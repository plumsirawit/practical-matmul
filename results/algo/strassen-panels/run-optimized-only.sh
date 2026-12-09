#!/usr/bin/env bash
set -euo pipefail

src=results/algo/strassen-panels
out=${1:?usage: bash run-optimized-only.sh SUMMARY_DIR DEADLINE_EPOCH}
limit=${2:?usage: bash run-optimized-only.sh SUMMARY_DIR DEADLINE_EPOCH}
guard=(python "$src/guard.py" --deadline "$limit" --admit-mib 2450)
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0
mkdir -p "$out/optimized-only"
base=results/algo/polynomial-packing/large-shapes/square/classical-pipeline.plan
args=(--plan "$base"
      --reference-plan "$out/layout/4096/classical-band4.plan"
      --reference-plan "$out/layout/4096/classical-band8.plan"
      --reference-plan "$out/4096/batch-512.plan"
      --reference-plan "$out/layout/4096/best-block-io.plan"
      --reference-plan "$out/layout/4096/best-padded.plan"
      --reference-plan "$out/layout/4096/best-winograd.plan")
for round in 11 12; do
    "${guard[@]}" --telemetry "$out/optimized-only/telemetry-$round.jsonl" -- \
        timeout -k 4s 420s build-baselines/baselines/gemm-compare "${args[@]}" \
        --no-naive --gpu-limit-mib 1280 --host-limit-mib 1120 --require-all --warmups 8 --repeats 30 \
        --seed "$((8300+round))" --round "$round" --results "$out/optimized-only/matched.jsonl" \
        2>&1 | tee -a "$out/optimized-only/matched.log"
done
