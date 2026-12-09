#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root with an existing primary result directory.
packing=results/algo/polynomial-packing
primary=${1:?usage: bash run-follow-up.sh PRIMARY_DIR NEW_OUTPUT_DIR}
out=${2:?usage: bash run-follow-up.sh PRIMARY_DIR NEW_OUTPUT_DIR}
mkdir -p "$out"
declare -A classical=(
    [512]=results/milestone-4/square.plan
    [1024]=results/milestone-6/pilot/agent-large.plan
    [2048]=results/milestone-5/classic-2048.plan
)
for n in 512 1024; do
    strassen="results/milestone-5/advanced/strassen_grouped-$n.plan"
    build/prepare-local "${classical[$n]}" "$packing/leaf-$n-2.plan" "$out/$n" build/kernel-cache \
        --follow-up "$strassen"
done | tee "$out/builds.log"
build/prepare-local "${classical[2048]}" "$packing/leaf-2048-2.plan" "$out/pitch" build/kernel-cache \
    --pitch 2048,2016,2032 | tee -a "$out/builds.log"

export ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0
compare=(build-baselines/baselines/gemm-compare --require-all --warmups 8 --repeats 30)
for round in 4 5; do
    args=()
    shapes=(512 1024)
    if (( round == 5 )); then shapes=(1024 512); fi
    for n in "${shapes[@]}"; do
        args+=(--plan "${classical[$n]}")
        for name in pass pass-alt; do
            args+=(--reference-plan "$primary/$n/$name.plan")
        done
        for name in pass-grf256 pass-alt-grf256 strassen-band4; do
            args+=(--reference-plan "$out/$n/$name.plan")
        done
        args+=(--reference-plan "results/milestone-5/advanced/strassen_grouped-$n.plan")
    done
    timeout -k 5s 160s "${compare[@]}" "${args[@]}" --seed "$((9700 + round))" --round "$round" \
        --results "$out/matched.jsonl" 2>&1 | tee -a "$out/matched.log"
done

for round in 6 7; do
    args=(--plan "$out/pitch/classical.plan")
    for name in direct pass direct-packed pass-packed; do
        args+=(--reference-plan "$out/pitch/$name.plan")
    done
    timeout -k 5s 200s "${compare[@]}" "${args[@]}" --seed "$((9700 + round))" --round "$round" \
        --results "$out/pitch/matched.jsonl" 2>&1 | tee -a "$out/pitch/matched.log"
done

build/gemm bench --plan "$primary/512/direct.plan" --stress-packing --seed 9708 --repeats 10 \
    --results "$out/stress.jsonl" 2>&1 | tee "$out/stress.log"
set +e
build/gemm bench --plan "$out/512/pass-grf256.plan" --stress-packing --seed 9708 --repeats 10 \
    --results "$out/stress.jsonl" 2>&1 | tee -a "$out/stress.log"
status=${PIPESTATUS[0]}
set -e
echo "Polynomial stress exit code $status" | tee -a "$out/stress.log"
if (( status != 1 )); then exit 1; fi
