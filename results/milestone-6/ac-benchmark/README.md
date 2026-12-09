# AC-powered GEMM comparison

The comparison replays the current tuned Level Zero plans for seven workloads against the naive Level Zero kernel, Intel oneMKL, and oneDNN. The odd rectangular and 1024-square workloads also replay their pre-pilot classical plans. All methods use the same Intel Arc GPU and the project's contiguous row-major FP32 contract. oneDNN uses strict floating-point math and accumulation. [Device probe](device.json) · [Run records](matched.jsonl)

Each of three processes rotates shape order, randomizes and interleaves methods within a shape, and records 60 samples after 12 warmups. Resident timing includes submission and synchronization of the complete plan. End-to-end timing also includes synchronized upload and download with pinned staging. Every method must pass all six held-out cases plus the performance input before timing. The power supply reported AC online when the run began and the battery was charging.

## Results

Times are in microseconds and represent the median of the three process medians. The current Level Zero plan had the lowest resident median at 128³, 512³, 1024³, and the matrix-vector-like shape. The strongest advantage over the vendor baselines was at 128³, where Level Zero beat oneDNN by 10–50% in the paired rounds. The first 128³ round had higher medians for all methods and is included in the data. [Matched timing samples](matched.jsonl)

| Shape `N×M×P` | Current Level Zero | Naive Level Zero | oneMKL | oneDNN |
| --- | ---: | ---: | ---: | ---: |
| 128×128×128 | **15.12** | 25.74 | 18.08 | 16.89 |
| 256×256×256 | 25.86 | 77.49 | 26.93 | **24.89** |
| 512×512×512 | **91.05** | 435.97 | 93.86 | 92.17 |
| 513×257×519 | 78.22 | 708.45 | 74.75 | **72.55** |
| 1024×1024×1024 | **589.32** | 3222.09 | 603.95 | 602.22 |
| 2048×2048×2048 | 4468.33 | 43309.85 | **4398.14** | 4410.33 |
| 1×4096×4096 | **666.93** | 749.48 | 685.67 | 681.61 |

The rectangular autoresearch plan improved on the pre-pilot plan by 2.3–5.7% in resident speed across the paired rounds. Its resident median was 78.22 µs versus 80.02 µs for the prior plan and 72.55 µs for oneDNN. The two 1024³ raw Level Zero plans stayed within 0.3% of each other in all three rounds. At 2048³, oneMKL's resident median was 1.6% faster than the current Level Zero plan. [Per-round comparisons](matched.jsonl)

| Shape `N×M×P` | Current Level Zero end-to-end | Naive Level Zero | oneMKL | oneDNN |
| --- | ---: | ---: | ---: | ---: |
| 128×128×128 | **32.96** | 41.04 | 35.85 | 34.53 |
| 256×256×256 | 54.63 | 102.23 | 54.28 | **53.21** |
| 512×512×512 | 163.43 | 507.85 | 163.96 | **162.49** |
| 513×257×519 | 134.15 | 761.25 | 126.31 | **125.20** |
| 1024×1024×1024 | **834.02** | 3466.01 | 849.45 | 847.33 |
| 2048×2048×2048 | 5390.07 | 44047.17 | 5345.13 | **5341.31** |
| 1×4096×4096 | **1919.30** | 2006.12 | 1939.36 | 1935.17 |

All 630 full-matrix checks passed across 90 measured series. The largest error was 0.035 of its allowed bound. The archive retains 10,800 timing samples. Every logged power snapshot showed mains online, the battery charging, and the performance profile. CPU package temperatures ranged from 52 to 74 °C. [Verification and environment records](matched.jsonl) · [Console log](matched.log)

## Replay

```bash
m4=results/milestone-4
p=results/milestone-6/pilot
plans=("$m4/small.plan" "$m4/medium.plan" "$m4/square.plan" "$p/agent-tails.plan"
       "$p/agent-large.plan" results/milestone-5/classic-2048.plan "$m4/skinny.plan")
for round in 1 2 3; do
  args=()
  for offset in "${!plans[@]}"; do
    i=$(( (offset + (round - 1) * 2) % ${#plans[@]} ))
    args+=(--plan "${plans[i]}")
  done
  ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0 timeout -k 5s 150s \
    ./build-baselines/baselines/gemm-compare "${args[@]}" --reference-plan "$m4/tails.plan" \
    --reference-plan "$m4/large.plan" --require-all --warmups 12 --repeats 60 \
    --round "$round" --seed "$(( 6200 + round ))" --results build/ac-matched.jsonl
done
```
