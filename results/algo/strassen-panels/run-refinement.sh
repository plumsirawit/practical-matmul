#!/usr/bin/env bash
set -euo pipefail

src=results/algo/strassen-panels
out=${1:?usage: bash run-refinement.sh SUMMARY_DIR DEADLINE_EPOCH [all|skip-grid-screen]}
limit=${2:?usage: bash run-refinement.sh SUMMARY_DIR DEADLINE_EPOCH [all|skip-grid-screen]}
mode=${3:-all}
if [[ $mode != all && $mode != skip-grid-screen ]]; then exit 2; fi
guard=(python "$src/guard.py" --deadline "$limit" --admit-mib 1400 --)
declare -A classical=(
    [1024]=results/milestone-6/pilot/agent-large.plan
    [2048]=results/milestone-5/classic-2048.plan
)
for n in 1024 2048; do
    grouped="results/milestone-5/advanced/strassen_grouped-$n.plan"
    if [[ $mode == all ]]; then
        mkdir -p "$out/grid/$n"
        "${guard[@]}" build-baselines/sweep-panels "$grouped" "$out/grid/$n" build/kernel-cache \
            "$((7800+n))" --grid "$out/$n/best-bounded.plan" 2>&1 | tee "$out/grid/$n/screening.log"
    fi
    mkdir -p "$out/layout/$n"
    "${guard[@]}" build-baselines/sweep-panels "$grouped" "$out/layout/$n" build/kernel-cache \
        "$((8100+n))" --layout "$out/$n/best-bounded.plan" 2>&1 | tee "$out/layout/$n/screening.log"
done

export ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0
for round in 6 7 8; do
    shapes=(1024 2048)
    if (( round % 2 )); then shapes=(2048 1024); fi
    args=()
    for n in "${shapes[@]}"; do
        args+=(--plan "${classical[$n]}"
               --reference-plan "results/milestone-5/advanced/strassen_grouped-$n.plan"
               --reference-plan "$out/$n/best-bounded.plan"
               --reference-plan "$out/grid/$n/best-grid-bounded.plan"
               --reference-plan "$out/layout/$n/strassen-pad0.plan"
               --reference-plan "$out/layout/$n/best-padded.plan"
               --reference-plan "$out/layout/$n/best-winograd.plan"
               --reference-plan "$out/layout/$n/best-block-io.plan")
    done
    "${guard[@]}" timeout -k 4s 300s build-baselines/baselines/gemm-compare "${args[@]}" \
        --gpu-limit-mib 768 --host-limit-mib 512 --require-all --warmups 10 --repeats 40 \
        --seed "$((8200+round))" --round "$round" --results "$out/layout/matched.jsonl" \
        2>&1 | tee -a "$out/layout/matched.log"
done

for variant in classical strassen winograd; do
    case $variant in
        classical) plan=${classical[1024]};;
        strassen) plan="$out/layout/1024/best-padded.plan";;
        winograd) plan="$out/layout/1024/best-winograd.plan";;
    esac
    for quadrant in 11 21; do
        {
            echo "$variant quadrant $quadrant"
            status=0
            "${guard[@]}" build-baselines/gemm bench --plan "$plan" --stress-quadrant "$quadrant" \
                --seed 8211 --warmups 5 --repeats 12 --no-timestamps --results "$out/layout/stress.jsonl" || status=$?
            if (( status != 0 && status != 1 )); then exit "$status"; fi
            echo "stress exit code $status"
        } 2>&1 | tee -a "$out/layout/stress.log"
    done
done
