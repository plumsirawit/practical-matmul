#!/bin/sh
set -eu
gemm=$1
output=$2
"$gemm" tune --shape 513,257,519 --repeats 10 --budget-seconds 20 \
    --results "$output/ctest.jsonl" --save-plan "$output/ctest-tail.plan" --skip-unavailable
"$gemm" bench --plan "$output/ctest-tail.plan" --repeats 10 \
    --results "$output/ctest.jsonl" --skip-unavailable
