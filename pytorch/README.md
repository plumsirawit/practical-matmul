# Local PyTorch XPU operator

For `linear`, `addmm`, and batched GEMM, see [PyTorch BLAS backend research](BLAS.md). The [Level 1 and Level 2 guide](LEVEL12.md) covers vector operations, matrix-vector products, rank-one updates, and triangular solves.

`practical_matmul_xpu.mm(a, b)` opts into the saved guarded XMX plans for contiguous, 64-byte-aligned FP32 squares of order 1024 or 2048 on this laptop's Intel Arc. The wrapper calls `torch.mm` for other shapes, dtypes, layouts, devices, training operations, autocast, and compiled graphs. The extension registers its own operator namespace through the PyTorch dispatcher. Ordinary `torch.mm` calls continue through PyTorch. [PyTorch custom XPU operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops_sycl.html)

The C++ adapter obtains the Level Zero device and context from the current PyTorch XPU stream. It uses PyTorch's existing device pointers and allocates the output with PyTorch. SYCL supplies the native handles and waits for pending work in that stream. The GEMM itself uses raw Level Zero, including allocation of scratch, command recording, submission, and completion. The first call loads the tested native modules and subsequent calls bind the current tensor addresses. Each call waits for the native queue before returning. This makes the initial integration synchronous and avoids host staging.

The XMX plans use FP16 components and FP32 accumulation with an FP32 fallback for wide inputs. This operator makes the mixed-precision choice explicit and replays the same plan manifests used in the standalone study. The manifests bind to this device, driver, and compiler. [Standalone results and numerical contract](../results/autoresearch/2026-12-09/README.md)

## Build and load

Run these commands from the repository root with the Python interpreter that imports the intended XPU build of PyTorch.

```bash
cmake -S . -B build-pytorch -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/latest/bin/icpx \
  -DGEMM_BUILD_TORCH_XPU=ON
cmake --build build-pytorch --parallel 4
PYTHONPATH="$PWD/pytorch${PYTHONPATH:+:$PYTHONPATH}" python
```

```python
import torch
from practical_matmul_xpu import load, mm

load("build-pytorch/pytorch/libpractical_matmul_xpu.so")
with torch.inference_mode():
    a, b = [torch.randn((1024, 1024), device="xpu") for _ in range(2)]
    c = mm(a, b)
```

The laptop's packaged PyTorch 2.15.0 expected `libpti_view.so.0` at import, while the system package supplied SONAME 1. The tested workaround extracts the matching SONAME from Intel's PTI 0.17 wheel into the build directory. Run this before building or loading if the compatible library is missing. [Intel PTI distribution](https://pypi.org/project/intel-pti/0.17.0/)

```bash
mkdir -p build/pytorch-pti
python -m pip download --no-deps --only-binary=:all: --index-url https://pypi.org/simple \
  --dest build/pytorch-pti intel-pti==0.17.0
printf '%s  %s\n' 1a3327b8683af72e60e1ea8f754160fb12ffb8a15e57941f7e3672bcc540e2fc \
  build/pytorch-pti/intel_pti-0.17.0-py2.py3-none-manylinux_2_28_x86_64.whl | sha256sum -c
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile

directory = Path("build/pytorch-pti")
with ZipFile(next(directory.glob("intel_pti-0.17.0-*.whl"))) as wheel:
    member = "intel_pti-0.17.0.data/data/lib/libpti_view.so.0"
    (directory / "libpti_view.so.0").write_bytes(wheel.read(member))
PY
export LD_LIBRARY_PATH="$PWD/build/pytorch-pti${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## Check and benchmark

`check.py` checks exact integer outputs and per-output FP64 tolerances, changed tensor allocations, an out-of-range input, and dependencies on a non-default XPU stream. It also checks fallback for training, autocast, noncontiguous or unaligned tensors, and unsupported sizes and dtypes. Timings interleave the wrapper and the installed `torch.mm` with preexisting GPU inputs. Each sample includes Python dispatch, output allocation, GEMM, and completion on the current XPU stream.

```bash
ONEAPI_DEVICE_SELECTOR=level_zero:gpu PYTHONDONTWRITEBYTECODE=1 \
  python pytorch/check.py build-pytorch/pytorch/libpractical_matmul_xpu.so --seed 9561
```

Three independent processes on PyTorch 2.15.0 ran 30 warmed samples per method and shape. Stock PyTorch used `highest` float32 precision and the IEEE oneDNN matmul setting.

| Shape | Local XMX | Stock `torch.mm` | Paired speedup range |
| --- | ---: | ---: | ---: |
| 1024³ | 0.429 ms | 0.631 ms | 1.46–1.50× |
| 2048³ | 2.778 ms | 4.437 ms | 1.60–1.63× |

The times are medians of the three process medians. Every selected native result passed the full output check. Training and autocast fallback checks passed, as did all 45 tests in the standalone C++ build. These are isolated eager operations. Model latency can differ because the local operator synchronizes both the producing PyTorch stream and its native submission. [Raw PyTorch samples and errors](../results/pytorch-xpu/torch-mm.jsonl) · [Standalone test log](../results/pytorch-xpu/ctest-core.log)
