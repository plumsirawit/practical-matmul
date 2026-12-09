# PyTorch BLAS backend research

The target is a local inference and training backend for this laptop's Intel Arc. The first stage extends the existing guarded XMX operator to FP32 GEMM with alpha and beta scaling, strided and transposed inputs, broadcast addends, and strided batches. PyTorch keeps ownership of tensors and the device context. The kernels, plan cache, dispatch logic, and tuning loop run through the C++ Level Zero runtime.

## Using the BLAS operators

Build and load the extension as described in the [XPU operator instructions](README.md). The local module exports `mm`, `matmul`, `addmm`, `bmm`, `baddbmm`, and `linear` with a `policy` keyword.

| Policy | Behavior |
| --- | --- |
| `auto` | Chooses native configurations covered by the measured dispatch policy and calls PyTorch for other cases |
| `native` | Uses the eligible native XMX, GEMV, or FP32 SGEMM kernel, including shapes still under performance evaluation |
| `fp32` | Uses eligible native FP32 kernels for comparison |

The Python adapter delegates training, autocast, compilation, unsupported dtypes, and the general broadcasted-rank `matmul` cases to PyTorch. Native SGEMM writes a fresh contiguous result. The alpha-zero path skips the product, beta-zero skips the addend, and the descriptor handles transpose views and supported zero batch strides. XMX is an opt-in mixed-precision candidate under the existing full-output tolerance. The PyTorch wrapper supplies each operator's usual shape semantics.

For inference with stable weights, `PreparedLinear` captures a weight and bias snapshot. It stores the right operand in row-major GEMM layout and caches XMX packing by tensor identity and version. Subsequent calls pack just the activations and preserve the prepared weight's tile flags. A PyTorch-tracked in-place update invalidates the packed weight. The cache stores at most one prepared right operand per supported problem shape. A new source module or updated training weights can be captured with a new snapshot.

```python
import torch
from practical_matmul_xpu import PreparedLinear, load

load("build-pytorch/pytorch/libpractical_matmul_xpu.so")
projection = torch.nn.Linear(1024, 4096, device="xpu").eval()
prepared = PreparedLinear.from_linear(projection)
with torch.inference_mode():
    x = torch.randn((1024, 1024), device="xpu")
    y = prepared(x)
```

## Tuning and acceptance

`tune-prepared` screens subgroup geometry, B pitch skew, and workgroup traversal. It checks exact and dense inputs before timing the complete prepared-weight dispatch. It moves to neighboring pitches around the first leader and saves a plan after an independent dense check. The PyTorch harness rechecks the resulting plans in the real tensor/context integration, including weight cache replacement and mutation, full FP64 comparisons, and small MLP blocks with GELU. The absolute speeds in the standalone screening and in PyTorch can differ.

```bash
out=results/pytorch-blas/tuning/1024-1024-4096
deadline=$(date -d '+5 minutes' +%s)
python results/algo/strassen-panels/guard.py --deadline "$deadline" --admit-mib 1800 -- \
  build-pytorch/pytorch/tune-prepared 1024,1024,4096 "$out" build-pytorch/kernel-cache 9712 75

ONEAPI_DEVICE_SELECTOR=level_zero:gpu PYTHONDONTWRITEBYTECODE=1 \
  python pytorch/check_blas.py build-pytorch/pytorch/libpractical_matmul_xpu.so --seed 9661
```

The first benchmark includes dense FP32 decode and prefill shapes, attention-size `bmm`, and a two-projection MLP. It interleaves stock PyTorch, automatic dispatch, forced native trials, and prepared-weight execution where applicable. Timings use resident inputs and include the eager dispatch, output allocation, and completion waits.

## Laptop results

The native tuning campaign produced 239 candidate records and validated the winners on nine shapes. Three independent PyTorch processes then ran 25 warmed samples per method and case under IEEE oneDNN matmul settings. The reported times are medians of process medians. Creating the weight snapshot and its first pack are setup costs excluded from the warmed prepared-weight times. [Tuning records and replay plans](../results/pytorch-blas/tuning) · [Matched PyTorch samples and errors](../results/pytorch-blas/matched.jsonl)

| Workload | Stock PyTorch | Local path | Paired speedup |
| --- | ---: | ---: | ---: |
| Linear 1×1024×4096 | 0.265 ms | 0.201 ms, native GEMV | 1.29–1.33× |
| Linear 512×1024×4096 | 1.210 ms | 0.807 ms, prepared XMX | 1.47–1.50× |
| Linear 1024×1024×4096 | 2.325 ms | 1.335 ms, prepared XMX | 1.74–1.77× |
| Linear 2048³ | 4.556 ms | 2.456 ms, prepared XMX | 1.84–1.86× |
| MLP, 128 rows | 0.668 ms | 0.623 ms, prepared XMX | 1.04–1.09× |
| MLP, 512 rows | 2.443 ms | 1.757 ms, prepared XMX | 1.39× |
| MLP, 1024 rows | 4.910 ms | 3.056 ms, prepared XMX | 1.60–1.62× |

The MLP uses 1024→4096→1024 projections with bias and PyTorch GELU. The tiled FP32 `bmm` screen took 52–81 µs across the three attention-size inputs. Subgroup block I/O brought the corresponding matched native medians to 41–49 µs. Stock PyTorch took 34–42 µs, so batch operations default to PyTorch. The unprepared 2048³ linear path showed a roughly 44 ms median in the first pilot and 3.4 ms in the matched campaign. Its automatic path uses PyTorch for transposed weights. [Pilots and timing variability](../results/pytorch-blas/pilots)

## Coverage to build out

The [Level 1 and Level 2 study](LEVEL12.md) adds native FP32 vector and matrix-vector operations and measures them against the installed libraries.

| Stage | Acceptance target |
| --- | --- |
| GEMM and linear inference | Dense and noncontiguous SGEMM, batch and broadcast semantics, deterministic reference checks, repeated per-shape wins, and measured model blocks |
| Low precision and stream integration | Native BF16/FP16 inputs with specified accumulation, producer/consumer dependencies through PyTorch streams, graph-safe dispatch |
| Additional BLAS families | Rotations and index reductions, packed and banded layouts, and Level 3 symmetric and triangular operations |
| Model backend | Backward paths, fused epilogues and a measured operator-selection pass on real inference and training workloads |

The wider oneDNN replacement scope also includes operations such as convolution and normalization. Those require operator coverage and workload benchmarks beyond the BLAS layer. [PyTorch Intel XPU operator coverage](https://github.com/intel/torch-xpu-ops)
