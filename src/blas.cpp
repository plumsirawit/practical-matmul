#include "gemm/blas.hpp"

#include <cmath>
#include <limits>

namespace gemm {
namespace {
template<class... T>
void arguments(const Kernel& kernel, T... values) {
    uint32_t index = 0;
    (argument(kernel, index++, values), ...);
}

void set_group(const Kernel& kernel, uint32_t x, uint32_t y) {
    check(zeKernelSetGroupSize(kernel.get(), x, y, 1), "zeKernelSetGroupSize(SGEMM)");
}

void check_extent(MatrixStrides strides, uint32_t rows, uint32_t columns, uint32_t batches) {
    const size_t last = add(add(multiply(rows - 1, strides.row), multiply(columns - 1, strides.column)),
                            multiply(batches - 1, strides.batch));
    multiply(add(last, 1), sizeof(float));
}
}

Sgemm::Sgemm(const Runtime& runtime, const Compiler& compiler) : runtime_(runtime) {
    const auto kernels = fs::path(GEMM_SOURCE_DIR) / "kernels";
    const auto source = read_file(kernels / "blas_gemm.cl") + "\n" + read_file(kernels / "blas_batched.cl");
    Build build;
    compiler.build(source, "strided-sgemm", {}, Clock::now() + std::chrono::seconds(30), build);
    std::string log;
    module_ = runtime.module(build.binary, log);
    tiled_ = create_kernel(module_, "sgemm_tiled");
    gemv_ = create_kernel(module_, "sgemv_weight_rows");
    batch_block_ = create_kernel(module_, "sgemm_batch_block");
    transpose_ = create_kernel(module_, "transpose_weights");
    epilogue_ = create_kernel(module_, "sgemm_epilogue");
    set_group(tiled_, 16, 8);
    set_group(gemv_, 16, 8);
    set_group(batch_block_, 16, 4);
    set_group(transpose_, 16, 8);
    set_group(epilogue_, 128, 1);
}

bool Sgemm::accepts_xmx(const GemmProblem& p) {
    return p.alpha != 0.0f && p.batches == 1 && p.a.row_major(p.shape.m) &&
           (p.b.row_major(p.shape.p) || p.b.transposed(p.shape.m));
}

bool Sgemm::accepts_gemv(const GemmProblem& p) {
    return p.shape.n <= 4 && p.a.row_major(p.shape.m) && p.b.transposed(p.shape.m);
}

bool Sgemm::accepts_batch_block(const GemmProblem& p) {
    const auto [rows, k, columns] = p.shape;
    return p.batches > 1 && rows >= 4 && rows <= (1U << 24) && k <= 512 && k % 16 == 0 &&
           columns % 16 == 0 && columns <= (1U << 22) - 16 && p.a.row_major(k) &&
           p.b.row_major(columns) && p.a.batch % 16 == 0 && p.b.batch % 16 == 0;
}

void Sgemm::execute(const GemmProblem& p, GemmOperands operands, const ExecutionPlan* xmx, bool reuse_right) {
    const auto [rows, k, columns] = p.shape;
    const auto [a, b, out] = operands.matrices;
    if (!rows || !k || !columns || !p.batches || k > UINT32_MAX - 15 || !out ||
        (p.alpha != 0.0f && (!a || !b)) || (p.beta != 0.0f && !operands.addend) ||
        !std::isfinite(p.alpha) || !std::isfinite(p.beta))
        throw std::invalid_argument("unsupported SGEMM dimensions, buffers or scalar parameters");
    check_extent(p.a, rows, k, p.batches);
    check_extent(p.b, k, columns, p.batches);
    check_extent(p.addend, rows, columns, p.batches);
    const size_t elements = multiply(rows, columns);
    multiply(multiply(elements, p.batches), sizeof(float));
    if (xmx && (!accepts_xmx(p) || xmx->shape() != p.shape))
        throw std::invalid_argument("XMX plan does not match the SGEMM request");
    if (reuse_right && (!xmx || !p.b.row_major(columns)))
        throw std::invalid_argument("right reuse requires contiguous prepacked input");

    const auto dispatch = [&](const Kernel& kernel, size_t x, uint32_t y, uint32_t z) {
        const auto& limits = runtime_.device().compute;
        if (x > limits.maxGroupCountX || y > limits.maxGroupCountY || z > limits.maxGroupCountZ)
            throw std::invalid_argument("SGEMM exceeds the Level Zero dispatch limits");
        launch(list_, kernel, {static_cast<uint32_t>(x), y, z});
    };
    if (list_.get()) check(zeCommandListReset(list_.get()), "zeCommandListReset(SGEMM)");
    else list_ = runtime_.list();
    const auto [cr, cc, cb] = p.addend;
    if (xmx) {
        const float* inner_b = b;
        if (!p.b.row_major(columns)) {
            const auto bytes = multiply(multiply(k, columns), sizeof(float));
            if (!right_ || right_->size() < bytes)
                right_.emplace(runtime_.context(), runtime_.device(), bytes, AllocationKind::device);
            auto* packed = static_cast<float*>(right_->data());
            arguments(transpose_, b, packed, k, columns);
            dispatch(transpose_, ceil_div(k, 16), ceil_div(columns, 16), 1);
            barrier(list_);
            inner_b = packed;
        }
        xmx->append(list_, {a, inner_b, out}, reuse_right);
        if (p.alpha != 1.0f || p.beta != 0.0f) {
            arguments(epilogue_, out, operands.addend, rows, columns, p.alpha, p.beta, cr, cc);
            dispatch(epilogue_, elements / 128 + (elements % 128 != 0), 1, 1);
        }
    } else if (accepts_gemv(p)) {
        arguments(gemv_, a, b, operands.addend, out, rows, k, columns,
                  p.alpha, p.beta, p.a.batch, p.b.batch, cr, cc, cb);
        dispatch(gemv_, ceil_div(columns, 8), rows, p.batches);
    } else if (accepts_batch_block(p) && reinterpret_cast<uintptr_t>(a) % 64 == 0 &&
               reinterpret_cast<uintptr_t>(b) % 64 == 0 && reinterpret_cast<uintptr_t>(out) % 64 == 0) {
        arguments(batch_block_, a, b, operands.addend, out, rows, k, columns,
                  p.alpha, p.beta, p.a.batch, p.b.batch, cr, cc, cb);
        dispatch(batch_block_, columns / 16, ceil_div(rows, 32), p.batches);
    } else {
        arguments(tiled_, a, b, operands.addend, out, rows, k, columns, p.alpha, p.beta,
                  p.a.row, p.a.column, p.a.batch, p.b.row, p.b.column, p.b.batch, cr, cc, cb);
        dispatch(tiled_, ceil_div(columns, 16), ceil_div(rows, 16), p.batches);
    }
    barrier(list_);
    close(list_);
    runtime_.submit(list_);
}
}
