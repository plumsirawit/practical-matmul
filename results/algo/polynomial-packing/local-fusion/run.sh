#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root after building both trees and prepare-local.
packing=results/algo/polynomial-packing
out=${1:?usage: bash run.sh NEW_OUTPUT_DIR}
mkdir -p "$out"

declare -A classical=(
    [512]=results/milestone-4/square.plan
    [1024]=results/milestone-6/pilot/agent-large.plan
    [2048]=results/milestone-5/classic-2048.plan
)
for n in 512 1024 2048; do
    build/prepare-local "${classical[$n]}" "$packing/leaf-$n-2.plan" "$out/$n" build/kernel-cache
done | tee "$out/builds.log"

export ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0
orders=("512 1024 2048" "1024 2048 512" "2048 512 1024")
for round in 1 2 3; do
    read -r -a shapes <<< "${orders[round - 1]}"
    args=()
    for n in "${shapes[@]}"; do
        args+=(--plan "${classical[$n]}")
        for name in classical-band4 direct direct-band4 direct-alt pass pass-band4 pass-alt; do
            args+=(--reference-plan "$out/$n/$name.plan")
        done
        args+=(--reference-plan "$packing/pass_middle2-$n.plan"
               --reference-plan "$packing/split_coeff2-$n.plan"
               --reference-plan "results/milestone-5/packed-$n.plan"
               --reference-plan "results/milestone-5/advanced/strassen_grouped-$n.plan")
    done
    {
        date --iso-8601=seconds
        timeout -k 5s 290s build-baselines/baselines/gemm-compare "${args[@]}" \
            --gpu-limit-mib 640 --host-limit-mib 512 --require-all --warmups 8 --repeats 30 \
            --seed "$((9700 + round))" --round "$round" --results "$out/matched.jsonl"
    } 2>&1 | tee -a "$out/matched.log"
done
