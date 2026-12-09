#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root with the regular and vendor-enabled builds.
src=results/algo/strassen-panels
out=${1:?usage: bash run-primary.sh OUTPUT_DIR DEADLINE_EPOCH [screen|compare|all]}
limit=${2:?usage: bash run-primary.sh OUTPUT_DIR DEADLINE_EPOCH [screen|compare|all]}
mode=${3:-all}
if [[ $mode != screen && $mode != compare && $mode != all ]]; then exit 2; fi
mkdir -p "$out"
guard=(python "$src/guard.py" --deadline "$limit" --admit-mib 1250 --)

if [[ $mode != compare ]]; then
    for n in 512 1024 2048; do
        mkdir -p "$out/$n"
        "${guard[@]}" build/sweep-panels "results/milestone-5/advanced/strassen_grouped-$n.plan" \
            "$out/$n" build/kernel-cache "$((6900+n))" 2>&1 | tee "$out/$n/screening.log"
    done
fi
if [[ $mode == screen ]]; then exit 0; fi
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0
declare -A classical=(
    [512]=results/milestone-4/square.plan
    [1024]=results/milestone-6/pilot/agent-large.plan
    [2048]=results/milestone-5/classic-2048.plan
)
orders=("512 1024 2048" "1024 2048 512" "2048 512 1024")
for round in 1 2 3; do
    read -r -a shapes <<< "${orders[round - 1]}"
    args=()
    for n in "${shapes[@]}"; do
        split=4
        if (( n == 2048 )); then split=8; fi
        args+=(--plan "${classical[$n]}"
               --reference-plan "results/milestone-5/advanced/strassen_grouped-$n.plan"
               --reference-plan "results/milestone-5/advanced/strassen_vector-$n.plan"
               --reference-plan "$out/$n/multi-1.plan"
               --reference-plan "$out/$n/batch-1.plan"
               --reference-plan "$out/$n/multi-$split.plan"
               --reference-plan "$out/$n/batch-$split.plan"
               --reference-plan "$out/$n/best.plan")
    done
    "${guard[@]}" timeout -k 4s 300s build-baselines/baselines/gemm-compare "${args[@]}" \
        --gpu-limit-mib 768 --host-limit-mib 512 --require-all --warmups 10 --repeats 40 \
        --seed "$((7300+round))" --round "$round" --results "$out/matched.jsonl" 2>&1 | tee -a "$out/matched.log"
done
