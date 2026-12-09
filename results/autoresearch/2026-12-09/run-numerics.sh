#!/usr/bin/env bash
set -euo pipefail

out=${1:?usage: bash run-numerics.sh RESULTS_DIR DEADLINE_EPOCH}
limit=${2:?usage: bash run-numerics.sh RESULTS_DIR DEADLINE_EPOCH}
guard=(python results/algo/strassen-panels/guard.py --deadline "$limit" --admit-mib 950 --)
for variant in raw xmx3 xmx6 guarded; do
    case $variant in
        raw) plan=results/milestone-4/square.plan;;
        xmx6) plan="$out/512/xmx6.plan";;
        *) plan="$out/512/finalists/$variant.plan";;
    esac
    for stress in --stress-operand-range --stress-zeros --stress-packing; do
        {
            echo "$variant $stress"
            status=0
            "${guard[@]}" build-baselines/gemm bench --plan "$plan" "$stress" --no-timestamps \
                --seed 9440 --warmups 5 --repeats 12 --results "$out/numerics.jsonl" || status=$?
            if (( status > 1 )); then exit "$status"; fi
            echo "diagnostic exit $status"
        } 2>&1 | tee -a "$out/numerics.log"
    done
done

for alg in block_advanced xmx_fp16x3 xmx_fp16x3_guarded; do
    for k in 1024 4096 8192; do
        args=(--algorithm "$alg" --shape "67,$k,91" --geometry 2,8,2 --stress-coherent-rounding)
        if [[ $alg == block_advanced ]]; then args+=(--schedule pipeline); fi
        {
            echo "$alg K=$k coherent products"
            status=0
            "${guard[@]}" build-baselines/gemm bench "${args[@]}" --seed 9441 --no-timestamps \
                --warmups 5 --repeats 12 --results "$out/numerics.jsonl" || status=$?
            if (( status > 1 )); then exit "$status"; fi
            echo "diagnostic exit $status"
        } 2>&1 | tee -a "$out/numerics.log"
    done
done
