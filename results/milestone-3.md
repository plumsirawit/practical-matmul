# Milestone 3 external GPU GEMM comparison

oneDNN recorded the lowest **GPU-resident and end-to-end medians** in all 12 matched shape and round comparisons. Both vendor libraries beat the project's saved Level Zero plan on every tested shape. At the predeclared `513,257,519` target, oneDNN took **84.11 µs**, oneMKL **86.30 µs**, and the selected Level Zero plan **283.44 µs**. oneDNN was 3.37–3.48× faster in the three matched rounds. The project's target of beating the fastest external baseline by 10% was not met. [Raw samples](milestone-3.jsonl) · [Run transcript](milestone-3.log)

## Latency

Each value is the median of three independent process-run medians, in microseconds. Each run contributed 100 samples per method and timing mode after 10 warmups. Methods were shuffled and interleaved within each shape, and shape order rotated across runs. The 512³ saved plan selected the naive kernel, so its two columns share one measured series.

| Shape `N×M×P` | Level Zero naive | Level Zero selected | oneMKL | oneDNN | Selected / oneDNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128×128×128 | 25.81 | 21.48 | 17.87 | **16.73** | 1.28× |
| 256×256×256 | 78.32 | 80.10 | 33.09 | **31.39** | 2.55× |
| 512×512×512 | 440.15 | 440.15 | 94.98 | **93.47** | 4.71× |
| 513×257×519 | 724.91 | 283.44 | 86.30 | **84.11** | 3.37× |

Resident latency includes the host API call through completion with inputs already on the GPU. On `513,257,519`, the selected plan still reduced latency against the project's naive kernel by 2.56–2.60× across the three rounds. The two vendors were much closer to each other than to the selected plan. [Matched resident samples and distributions](milestone-3.jsonl)

| Shape `N×M×P` | Level Zero naive | Level Zero selected | oneMKL | oneDNN |
| --- | ---: | ---: | ---: | ---: |
| 128×128×128 | 41.72 | 38.68 | 36.87 | **35.25** |
| 256×256×256 | 107.83 | 106.16 | 80.42 | **79.18** |
| 512×512×512 | 509.72 | 509.72 | 166.52 | **164.43** |
| 513×257×519 | 762.72 | 319.35 | 129.27 | **127.14** |

End-to-end latency covers the upload, the complete operation, and the download from preallocated, pinned host staging. Both tables measure API overhead and GPU completion. The small vendor-to-vendor differences describe these runs without a statistical significance claim. [Matched end-to-end samples and distributions](milestone-3.jsonl)

## Verification and environment

All nine Release tests passed, including eight GPU tests. The three measured runs passed all 315 full-matrix checks across methods and shapes. Every signed-integer test matched exactly, and the largest error ratio relative to the FP32 tolerance was **0.0271**. The JSONL preserves 9,000 timing samples across both timing modes. [CTest log](milestone-3-ctest.log) · [Validation diagnostics and samples](milestone-3.jsonl)

All methods ran on Intel Arc `8086:64a0` with device UUID `8680a064040000000002000000000000`. The comparator matched the native Level Zero GPU behind SYCL by UUID and PCI IDs. Intel oneMKL 2026 Update 2 reported GPU execution and `standard` compute mode. The installed oneDNN 3.11.3 package was CPU-only, so the comparison used a workspace-local GPU build of that release with strict FP32 math and accumulation. It reported `jit:gemm:any` and no user scratchpad for all four shapes. Both vendor paths used explicit contiguous row-major descriptors or leading dimensions. [Vendor diagnostics](milestone-3-vendors.log) · [Build and reproduction commands](../baselines/README.md)

The benchmark ran at about 05:18 CET on 9 December 2026 on CachyOS kernel `7.3.7-2-cachyos`. AC was online and the platform profile was `performance`. Pre-shape snapshots showed package temperature 61–72 °C and one-minute load average 2.31–2.44. The results characterize this laptop, the tested library versions, and these four shapes. [Environment snapshots](milestone-3.jsonl)
