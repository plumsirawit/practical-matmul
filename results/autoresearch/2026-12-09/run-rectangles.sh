#!/usr/bin/env bash
set -euo pipefail

out=${1:?usage: bash run-rectangles.sh RESULTS_DIR DEADLINE_EPOCH}
limit=${2:?usage: bash run-rectangles.sh RESULTS_DIR DEADLINE_EPOCH}
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0
guard=(python results/algo/strassen-panels/guard.py --deadline "$limit" --admit-mib 1640 --)
declare -A incumbent=(
    [short-k]=results/algo/polynomial-packing/large-shapes/wide/classical-pipeline.plan
    [skinny]="$out/skinny/classical.plan"
    [rectangular]="$out/rectangular/classical.plan"
)

for variant in skinny rectangular; do
    shape=128,4096,4096
    if [[ $variant == rectangular ]]; then shape=1000,1300,1700; fi
    mkdir -p "$out/$variant"
    "${guard[@]}" build-baselines/gemm tune --shape "$shape" --advanced-tiles \
        --budget-seconds 70 --max-candidates 26 --seed 9530 --validation-seed 9531 \
        --warmups 5 --repeats 15 --no-timestamps --save-plan "${incumbent[$variant]}" \
        --results "$out/$variant/classical-screening.jsonl" 2>&1 | tee "$out/$variant/classical-screening.log"
done

for variant in short-k skinny rectangular; do
    seed=1024
    if [[ $variant == short-k ]]; then seed=2048; fi
    mkdir -p "$out/$variant"
    "${guard[@]}" build-baselines/prepare-packed "${incumbent[$variant]}" \
        "$out/$seed/xmx3.plan" "$out/$variant" build/kernel-cache 2>&1 | tee "$out/$variant/builds.log"
done

groups=("short-k skinny rectangular" "rectangular short-k skinny" "skinny rectangular short-k")
for offset in "${!groups[@]}"; do
    round=$((40 + offset))
    read -r -a variants <<< "${groups[offset]}"
    args=()
    for variant in "${variants[@]}"; do
        args+=(--plan "${incumbent[$variant]}" --reference-plan "$out/$variant/guarded.plan"
               --reference-plan "$out/$variant/tileguard.plan" --reference-plan "$out/$variant/tileguard-compact.plan")
        if [[ $variant == short-k ]]; then
            args+=(--reference-plan results/algo/polynomial-packing/large-shapes/wide/classical-wide-tile.plan)
        fi
    done
    "${guard[@]}" build-baselines/baselines/gemm-compare "${args[@]}" --no-naive --require-all \
        --fused-raw-transfers --gpu-limit-mib 1024 --host-limit-mib 768 \
        --warmups 9 --repeats 40 --seed "$((9540 + offset))" --round "$round" \
        --results "$out/matched-rectangles.jsonl" 2>&1 | tee -a "$out/matched-rectangles.log"
done
