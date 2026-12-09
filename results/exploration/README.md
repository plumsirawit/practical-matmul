# Pre–Milestone 4 FP32 GEMM exploration

The new raw Level Zero kernel was **within 0.8–3.5% of oneDNN on 512³** in three matched rounds. On the original irregular target it was **3.17–3.24× faster than the old tiled plan**, and its resident latency was 13.2–14.7% higher than oneDNN’s. [Matched samples](matched.jsonl) · [Run transcript](matched.log)

## Where the gap came from

Both the project and the oneDNN comparator used Level Zero on the same Xe2 GPU. In separate timestamp runs on `513,257,519`, the old tiled kernel spent **255.10 µs** on the GPU out of **271.38 µs** of profiled host latency. The measured submission and completion overhead was small next to the GPU work.

The old tiled kernel assigned one output to each work-item. Each reduction tile put A and B into shared local memory, read them back during accumulation, and synchronized the workgroup twice. The old 32³ tile compiled to SLM load, store, and fence instructions and workgroup barrier signals. The oneDNN kernel dump for that shape contains a register-heavy SIMD32 FP32 multiply-add sequence, vector global-memory messages, and no SLM messages, workgroup barriers, or DPAS instructions. Those instruction counts are static, including branches. [Instruction diagnostics](instructions.log) · [Raw GPU timestamps](timestamps.jsonl)

The new [OpenCL C kernel](../../kernels/block_io_gemm.cl) keeps multiple FP32 outputs per lane in registers and reuses loaded A and B values across them. It uses SIMD16 subgroup 2D block loads and stores. It needs no shared local memory, workgroup barriers, packing pass, or global scratch. For odd strides, it views every fourth row as one surface, shifts the surface base down to a 64-byte boundary, and adds that prefix to the X coordinate. Pitch and bounds then meet the hardware requirements without copying the matrices. On the irregular target the new kernel used **72.55 µs of GPU kernel time** in the separate timestamp pass. [Intel OpenCL block I/O](https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroup_2d_block_io.html) · [Bounds semantics](https://github.khronos.org/SPIRV-Registry/extensions/INTEL/SPV_INTEL_2d_block_io.html#out-of-bounds-behavior) · [Raw GPU timestamps](timestamps.jsonl)

## Matched comparison

Each cell shows the median of three process-run medians in microseconds. Each process interleaved the methods with 15 warmups and 150 samples per timing mode. The original saved plan was the 32×32 tiled kernel on the rectangular case and naive on 512³. The current winners both use block loads and stores, with 8×2 accumulators per lane for the rectangular case and 16×1 for the square case. Neither winner reported register spills. [Matched samples](matched.jsonl) · [Rectangular plan](tuned-irregular.plan) · [Square plan](tuned-square.plan)

| Timing boundary | Shape `N×M×P` | Previous Level Zero | New Level Zero | oneMKL | oneDNN |
| --- | --- | ---: | ---: | ---: | ---: |
| GPU-resident | 513×257×519 | 303.79 | 94.99 | 83.95 | 82.82 |
| GPU-resident | 512×512×512 | 437.34 | 94.31 | 95.56 | 93.53 |
| End-to-end | 513×257×519 | 333.07 | 141.66 | 130.31 | 129.18 |
| End-to-end | 512×512×512 | 509.73 | 165.96 | 166.44 | 164.58 |

All 11 Release tests passed, including the two new GPU block-I/O tail tests. The matched runs passed all 189 full-matrix checks, with exact integer results and no nonfinite outputs. The new kernels use full FP32 fused multiply-add with the existing acceptance policy. The measurements cover two shapes on this laptop. [Test log](ctest.log) · [Verification and timing samples](matched.jsonl)

## Reproduce

Use the existing [build instructions](../../README.md) for the raw engine and the [external comparator instructions](../../baselines/README.md) for oneMKL and oneDNN. The regular optimizer grid still works as before. The register-tile exploration is opt-in. The exploration grid records preliminary runs, then interleaves all successful candidates after compilation before ranking finalists. Block-I/O requires subgroup size 16 and compiler support for the Intel extension. The block-I/O candidates enforce surface bounds and use the verified target's 64-byte device allocation alignment.

```sh
./build/gemm bench --plan results/exploration/tuned-irregular.plan --warmups 15 --repeats 100
./build/gemm bench --plan results/exploration/tuned-square.plan --warmups 15 --repeats 100

./build/gemm tune --shape 513,257,519 --explore-register-tiles --max-candidates 151 \
  --repeats 80 --save-plan build/irregular-retuned.plan --results build/irregular-retuned.jsonl
```

```bash
old_irregular=$(jq -er 'select(.stage=="selection" and .shape_nmp==[513,257,519]) | .selection.saved_plan' results/milestone-2-quick-a.jsonl)
old_square=$(jq -er 'select(.stage=="selection" and .shape_nmp==[512,512,512]) | .selection.saved_plan' results/milestone-2-quick-a.jsonl)
for round in 1 2 3; do
    args=(--plan results/exploration/tuned-irregular.plan --plan results/exploration/tuned-square.plan)
    if (( round % 2 == 0 )); then
        args=(--plan results/exploration/tuned-square.plan --plan results/exploration/tuned-irregular.plan)
    fi
    ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0 timeout -k 5s 120s \
      ./build-baselines/baselines/gemm-compare "${args[@]}" --require-all \
      --reference-plan "$old_irregular" --reference-plan "$old_square" \
      --warmups 15 --repeats 150 --round "$round" --results build/exploration-replay.jsonl
done
```

The early register-only and block-I/O sweeps are preserved alongside the final retuning data. The preliminary saved plans can depend on an earlier kernel source identity. Use `tuned-irregular.plan` and `tuned-square.plan` with the current sources. [Final rectangular search](retune-irregular.jsonl) · [Final square search](retune-square.jsonl)
