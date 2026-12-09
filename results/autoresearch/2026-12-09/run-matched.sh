#!/usr/bin/env bash
set -euo pipefail

out=${1:?usage: bash run-matched.sh RESULTS_DIR DEADLINE_EPOCH [full|fused|transfer-control|large]}
limit=${2:?usage: bash run-matched.sh RESULTS_DIR DEADLINE_EPOCH [full|fused|transfer-control|large]}
mode=${3:-full}
declare -A incumbent=(
    [ragged]=results/milestone-6/pilot/agent-tails.plan
    [128]=results/milestone-4/small.plan
    [256]=results/milestone-4/medium.plan
    [512]=results/milestone-4/square.plan
    [1024]=results/milestone-6/pilot/agent-large.plan
    [2048]=results/milestone-5/classic-2048.plan
    [3072]=results/algo/strassen-panels/3072/classical.plan
    [4096]=results/algo/polynomial-packing/large-shapes/square/classical-pipeline.plan
)
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0

case $mode in
    full) groups=("ragged 512 1024 2048" "2048 1024 ragged 512" "512 2048 ragged 1024"); first=1; reserve=1500;;
    large) groups=("3072 4096" "4096 3072"); first=7; reserve=2370;;
    fused|transfer-control)
        groups=("128 256 ragged 512 1024 2048" "2048 1024 ragged 512 256 128" "512 2048 128 ragged 1024 256")
        first=4
        reserve=1500
        if [[ $mode == transfer-control ]]; then first=9; fi;;
    *) echo "unknown match mode $mode" >&2; exit 2;;
esac
guard=(python results/algo/strassen-panels/guard.py --deadline "$limit" --admit-mib "$reserve")
for offset in "${!groups[@]}"; do
    round=$((first+offset))
    read -r -a shapes <<< "${groups[offset]}"
    args=(--no-naive --require-all --warmups 10 --repeats 40 --gpu-limit-mib 800 --host-limit-mib 640)
    if [[ $mode == fused ]]; then args+=(--fused-raw-transfers); fi
    if [[ $mode == large ]]; then
        args=(--no-naive --require-all --warmups 8 --repeats 30 --gpu-limit-mib 1160 --host-limit-mib 1120)
    fi
    for n in "${shapes[@]}"; do
        args+=(--plan "${incumbent[$n]}")
        if [[ $n == 128 || $n == 256 ]]; then continue; fi
        args+=(--reference-plan "$out/$n/finalists/guarded.plan")
        if [[ $mode == fused || $mode == transfer-control ]]; then continue; fi
        args+=(--reference-plan "$out/$n/finalists/xmx3.plan")
        if [[ $mode == full ]]; then
            args+=(--reference-plan "$out/$n/packed.plan" --reference-plan "$out/$n/xmx6.plan"
                   --reference-plan "$out/$n/finalists/guarded-compact.plan")
            if [[ -f $out/$n/packed-b.plan ]]; then args+=(--reference-plan "$out/$n/packed-b.plan"); fi
        fi
    done
    for_each=280
    if [[ $mode == large ]]; then for_each=650; fi
    "${guard[@]}" --telemetry "$out/$mode-telemetry-$round.jsonl" -- \
        timeout -k 4s "$for_each"s build-baselines/baselines/gemm-compare "${args[@]}" \
        --seed "$((9400+offset))" --round "$round" --results "$out/matched-$mode.jsonl" 2>&1 | tee -a "$out/matched-$mode.log"
done
