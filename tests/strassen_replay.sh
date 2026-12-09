#!/bin/sh
set -eu
gemm=$1
output=$2
"$gemm" bench --algorithm strassen_batched --shape 34,34,34 --repeats 10 \
    --results "$output/ctest.jsonl" --save-plan "$output/strassen-tail.plan" --skip-unavailable
"$gemm" bench --plan "$output/strassen-tail.plan" --repeats 10 \
    --results "$output/ctest.jsonl" --skip-unavailable
