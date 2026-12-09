#!/usr/bin/env bash
set -euo pipefail

out=${1:?usage: bash run-refinement.sh RESULTS_DIR DEADLINE_EPOCH [tile|edge|alignment|large-tile|large-tuned]}
limit=${2:?usage: bash run-refinement.sh RESULTS_DIR DEADLINE_EPOCH [tile|edge|alignment|large-tile|large-tuned]}
mode=${3:-tile}
declare -A incumbent=(
    [ragged]=results/milestone-6/pilot/agent-tails.plan
    [512]=results/milestone-4/square.plan
    [1024]=results/milestone-6/pilot/agent-large.plan
    [2048]=results/milestone-5/classic-2048.plan
    [4096]=results/algo/polynomial-packing/large-shapes/square/classical-pipeline.plan
)
case $mode in
    tile) groups=("ragged 512 1024 2048" "2048 1024 512 ragged" "512 ragged 2048 1024"); first=12; reserve=1510;;
    edge) groups=("ragged 1024" "1024 ragged" "ragged 1024"); first=15; reserve=1100;;
    alignment) groups=("2048" "2048" "2048"); first=18; reserve=1510;;
    large-tile) groups=("4096" "4096"); first=21; reserve=2120;;
    large-tuned) groups=("4096" "4096"); first=23; reserve=2250;;
    *) echo "unknown refinement mode $mode" >&2; exit 2;;
esac
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0
guard=(python results/algo/strassen-panels/guard.py --deadline "$limit" --admit-mib "$reserve")
for offset in "${!groups[@]}"; do
    round=$((first+offset))
    read -r -a shapes <<< "${groups[offset]}"
    args=(--no-naive --require-all --warmups 9 --repeats 40 --gpu-limit-mib 800 --host-limit-mib 640)
    wait=290
    if [[ $mode == tile ]]; then args+=(--fused-raw-transfers); fi
    if [[ $mode == edge ]]; then args+=(--performance-pattern localized-range); fi
    if [[ $mode == large-tile || $mode == large-tuned ]]; then
        args=(--no-naive --require-all --warmups 8 --repeats 30 --gpu-limit-mib 900 --host-limit-mib 1120)
        wait=430
    fi
    for n in "${shapes[@]}"; do
        dir="$out/$n/refinement"
        args+=(--plan "${incumbent[$n]}" --reference-plan "$dir/guarded.plan")
        if [[ $mode == large-tuned ]]; then
            args+=(--reference-plan "$out/$n/tuned/guarded.plan" --reference-plan "$out/$n/tuned/tileguard.plan")
        elif [[ $mode == alignment ]]; then
            for p in guarded-4k guarded-2m tileguard-2m; do
                if [[ -f $dir/$p.plan ]]; then args+=(--reference-plan "$dir/$p.plan"); fi
            done
        else
            args+=(--reference-plan "$dir/tileguard.plan")
            if [[ $mode == tile ]]; then args+=(--reference-plan "$dir/tileguard-compact.plan"); fi
        fi
    done
    "${guard[@]}" --telemetry "$out/$mode-telemetry-$round.jsonl" -- \
        timeout -k 4s "$wait"s build-baselines/baselines/gemm-compare "${args[@]}" \
        --seed "$((9480+offset))" --round "$round" --results "$out/matched-$mode.jsonl" 2>&1 | tee -a "$out/matched-$mode.log"
done
