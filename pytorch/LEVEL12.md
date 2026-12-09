# FP32 BLAS Level 1 and Level 2 on Intel Arc

The local PyTorch extension exposes the following operations. It uses the same borrowed PyTorch device context as the GEMM extension. The C++ execution path compiles OpenCL C kernels with `ocloc` and launches them through raw Level Zero. The wrapper returns a fresh PyTorch tensor and waits for the producing stream and the native submission. Regular PyTorch operations retain their usual dispatch.

| Family | Python entry points |
| --- | --- |
| Vector updates | `axpby`, `axpy`, `scal` |
| Vector reductions | `dot`, `asum`, `nrm2` |
| Matrix-vector products | `mv`, `addmv`, `symv`, `trmv` |
| Rank-one updates | `outer`, `addr` |
| Triangular solve | `trsv` for native orders 1–512 |

Load the extension using the [build instructions](README.md), then call the wrappers from `practical_matmul_xpu`. `policy="auto"` uses the measured automatic dispatch below. `policy="native"` and `policy="immediate"` request direct Level Zero immediate commands. `policy="queued"` requests a resettable command list and a regular queue. Ineligible devices, layouts, and dtypes and calls under autograd, autocast, graph capture, or compilation take the PyTorch path. The C++ descriptor supports nonnegative element strides (including zero), row- and column-major views, and either stored triangle with optional unit diagonal where applicable. Zero coefficients skip the corresponding operand's values.

## Kernel design

- AXPBY and GER process four contiguous values per work item and fuse the scales with the output update. The large AXPBY cases save a full intermediate vector and an extra launch compared with two eager PyTorch operations.
- The reductions use subgroup shuffles and either a single workgroup up to 2048 elements or a bounded two-stage reduction. NRM2 accumulates three disjoint exponent ranges before reconstructing the norm with `hypot`. This handles subnormal inputs and large finite values without forming their squares directly.
- Row-major GEMV assigns one SIMD16 subgroup per output row. The column-major kernel takes coalesced row loads and splits long reductions into independent column ranges. This gives the GPU more workgroups and removes the long per-thread accumulation chain at the cost of a small partial-result buffer and a finishing launch.
- SYMV reads one stored triangle. TRMV traverses just the required segment. The local triangular solver tests forward or backward substitution by rows and column elimination for column-major storage. Its sequential pivots and repeated workgroup barriers limit parallelism.

## Comparison method

PyTorch XPU lowers `addmv` through the oneDNN matmul path. The XPU implementation also has a oneMKL DOT path. The standalone comparator measures the Level 1 and Level 2 calls available from oneMKL, and measures oneDNN for GEMV with strict FP32 `[m,k] @ [k,1]`. [PyTorch XPU ADDMV](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/mkldnn/xpu/Blas.cpp#L321-L380) · [Intel XPU BLAS implementation](https://github.com/intel/torch-xpu-ops/blob/main/src/ATen/native/xpu/Blas.cpp) · [oneMKL BLAS routines](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-dpcpp/2024-2/blas-routines.html)

The standalone tests use preallocated resident buffers and time dispatch through completion. The timed oneMKL AXPBY, GER, TRMV, and TRSV calls include the copy required by their in-place interface to match an out-of-place result. The PyTorch harness times allocation, eager dispatch, and stream completion with inputs already on the GPU. Its structured tests measure both reconstructing a dense matrix on each call and reusing an already materialized matrix. Its `addmv` case uses nonzero alpha and beta. The direct vendor GEMV case uses alpha 1 and beta 0.

All methods are checked against independent FP64 references before timing. Each recorded element must meet `abs(error) <= 1e-5 + 1e-5 * scale`, using sums of absolute products for dot and matrix-vector products. The PyTorch harness also checks NaN behavior for skipped coefficients, stored triangles and unit diagonals, extreme finite norms, strided tensors, and a producer and consumer on a non-default stream. Three fresh processes per comparison use seeds 9791–9793, 10 warmups and 25 interleaved samples per case and method. Tables report the median of process medians. The machine used its performance profile on battery for the final runs. [Power and runtime logs](../results/pytorch-level12)

## Laptop results

The Arc Xe2 GPU ran PyTorch 2.15.0, oneDNN 3.11.3, and oneMKL 2026.2. The 128-thread workgroup with a 256-group reduction cap and 128-column GEMV chunks was the best general starting point across the four screened configurations. Direct immediate commands usually saved several microseconds on small operations. Large vector updates and GEMV gained more from reducing memory traffic and improving the distribution of work. [Direct vendor samples](../results/pytorch-level12/matched-vendors.jsonl) · [Structured BLAS samples](../results/pytorch-level12/matched-structured.jsonl) · [PyTorch samples](../results/pytorch-level12/matched-torch.jsonl)

| PyTorch workload | Stock or stock composition (µs) | Local auto (µs) | Speedup from medians |
| --- | ---: | ---: | ---: |
| ASUM, 4,194,304 elements | 506.7 | 187.8 | 2.70× |
| AXPBY, 4,194,304 elements | 812.1 | 488.2 | 1.66× |
| NRM2, 65,536 elements | 23.5 | 18.7 | 1.26× |
| ADDMV, 4096×1024 row-major | 274.7 | 198.6 | 1.38× |
| ADDMV, 1024×4096 row-major | 278.8 | 205.4 | 1.36× |
| ADDMV, 4096×4096 row-major | 993.5 | 724.9 | 1.37× |
| SYMV, 1024², reconstructing dense matrix per call | 397.3 | 89.2 | 4.45× |
| TRMV, 1024², reconstructing dense matrix per call | 165.5 | 52.0 | 3.18× |

Reusing an already dense matrix took 80.6 µs for SYMV and 78.5 µs for TRMV. Native SYMV saves the repeated matrix reconstruction, and native TRMV also saves work when the dense triangle is already available.

| Standalone workload | Raw Level Zero (µs) | oneDNN (µs) | oneMKL (µs) |
| --- | ---: | ---: | ---: |
| ASUM, 4,194,304 elements | 166.2 | — | 168.1 |
| AXPBY, 4,194,304 elements | 462.4 | — | 769.8 |
| GEMV, 4096×1024 row-major | 178.4 | 257.5 | 168.4 |
| GEMV, 1024×4096 row-major | 183.3 | 260.6 | 171.6 |
| GEMV, 4096×4096 row-major | 667.6 | 923.2 | 637.8 |
| GEMV, 4096×4096 column-major | 652.3 | 681.7 | 658.4 |
| GER, 1024² | 87.2 | — | 101.9 |
| SYMV, 1024² | 74.6 | — | 71.2 |
| TRMV, 1024² | 42.5 | — | 86.7 |
| TRSV, order 512 | 860.2 | — | 324.9 |

Row-major GEMV was 1.38–1.44× faster than oneDNN at the three large shapes. oneMKL led native by about 5–7% on those shapes. Splitting the 4096² column-major reduction brought the same native launch configuration from roughly 1.66 ms in the exploratory run to 0.65 ms in the final runs. The oneMKL and oneDNN results are close at that shape. For TRSV, widening to 256 threads improved the native order-512 time to 653.5 µs. PyTorch took 95.3 µs in the corresponding eager test, so auto uses the vendor path. [Early and split-column GEMV trials](../results/pytorch-level12/pilots)

Automatic dispatch uses contiguous FP32 ASUM from 65,536 to 4,194,304 elements, NRM2 at 65,536 elements, and contiguous AXPBY from 1,048,576 to 4,194,304 elements with nonzero alpha and a beta other than zero or one. It also selects the three large row-major GEMV shapes and the lower-triangle 1024² SYMV and non-unit TRMV cases. DOT, AXPY, SCAL, GER and TRSV retain PyTorch defaults. GER beat the direct oneMKL out-of-place comparison on both shapes, while PyTorch's `addr` was faster at the smaller shape and within 4% at 1024².

The maximum scaled error over the matched runs was 0.053 against a limit of 1. All 45 core checks and all 48 checks in the vendor-enabled build passed. The existing PyTorch SGEMM and XMX regressions also passed. The lowest available host memory in the final runs was 3,530 MiB, with CPU 7 reserved throughout. [Core checks](../results/pytorch-level12/ctest-core.log) · [Vendor checks](../results/pytorch-level12/ctest-vendors.log) · [SGEMM regression](../results/pytorch-level12/torch-blas-regression.log) · [XMX regression](../results/pytorch-level12/torch-mm-regression.log)

## Replay

```bash
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0
export PYTHONDONTWRITEBYTECODE=1
deadline=$(date -d '+5 minutes' +%s)
guard=(python results/algo/strassen-panels/guard.py --deadline "$deadline" --admit-mib 1500 --)
"${guard[@]}" build-baselines/baselines/blas-level12-compare /tmp/level12.jsonl 9791 25
"${guard[@]}" build-baselines/baselines/blas-level12-compare /tmp/structured.jsonl 9791 25 --structured
"${guard[@]}" python pytorch/check_level12.py build-pytorch/pytorch/libpractical_matmul_xpu.so --seed 9791
```

[Vendor build](../baselines/README.md) · [PyTorch extension build](README.md) · [Toolchain and source hashes](../results/pytorch-level12/toolchain.log) · [Exploratory configurations and timing logs](../results/pytorch-level12/pilots)
