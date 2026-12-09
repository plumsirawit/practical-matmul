#include "gemm/level12.hpp"

#include <algorithm>
#include <cmath>

namespace gemm {
namespace {
size_t groups_for(size_t n, size_t per_group) {
    return (n - 1) / per_group + 1;
}

void check_vector(VectorInput input, size_t n) {
    if (!input.data) throw std::invalid_argument("missing input vector");
    multiply(add(multiply(n - 1, input.stride), 1), sizeof(float));
}

void check_matrix(MatrixInput a, uint32_t rows, uint32_t columns) {
    if (!a.data) throw std::invalid_argument("missing input matrix");
    multiply(add(add(multiply(rows - 1, a.row), multiply(columns - 1, a.column)), 1), sizeof(float));
}

void check_output(const float* out, uint64_t elements, float alpha, float beta) {
    if (!out || !elements || !std::isfinite(alpha) || !std::isfinite(beta))
        throw std::invalid_argument("invalid BLAS output or scalars");
    multiply(elements, sizeof(float));
}
}

Level12::Level12(const Runtime& runtime, const Compiler& compiler, VectorLaunch config)
    : runtime_(runtime), config_(config) {
    const auto& limit = runtime.device().compute;
    if ((config.workgroup != 64 && config.workgroup != 128 && config.workgroup != 256) ||
        config.workgroup > std::min(limit.maxGroupSizeX, limit.maxTotalGroupSize) ||
        !config.reduction_groups || config.reduction_groups > 2048 ||
        (config.column_chunk != 64 && config.column_chunk != 128 && config.column_chunk != 256))
        throw std::invalid_argument("unsupported vector BLAS launch configuration");
    Build build;
    const auto src = read_file(fs::path(GEMM_SOURCE_DIR) / "kernels/blas_level12.cl");
    compiler.build(src, "blas-level12", {}, Clock::now() + std::chrono::seconds(30), build);
    std::string log;
    module_ = runtime.module(build.binary, log);
    axpby_ = create_kernel(module_, "saxpby");
    reduction_ = create_kernel(module_, "reduce_vectors");
    reduce_partials_ = create_kernel(module_, "reduce_vector_partials");
    row_gemv_ = create_kernel(module_, "sgemv_rows");
    column_gemv_ = create_kernel(module_, "sgemv_columns");
    column_partials_ = create_kernel(module_, "sgemv_column_partials");
    column_finish_ = create_kernel(module_, "sgemv_column_finish");
    ger_ = create_kernel(module_, "sger_out");
    trsv_ = create_kernel(module_, "strsv_local");
    for (auto* kernel : {&axpby_, &reduction_, &reduce_partials_, &row_gemv_, &column_gemv_,
                         &column_partials_, &column_finish_, &ger_, &trsv_})
        check(zeKernelSetGroupSize(kernel->get(), config.workgroup, 1, 1), "zeKernelSetGroupSize(vector BLAS)");
    list_ = config.immediate ? runtime.immediate_list() : runtime.list();
}

void* Level12::scratch(size_t bytes) {
    if (!partials_ || partials_->size() < bytes)
        partials_.emplace(runtime_.context(), runtime_.device(), bytes, AllocationKind::device);
    return partials_->data();
}

void Level12::dispatch(const Kernel& first, size_t groups, const Kernel* finish,
                       uint32_t split, uint32_t finish_groups) {
    check_cancelled();
    const auto& limits = runtime_.device().compute;
    if (groups > limits.maxGroupCountX || finish_groups > limits.maxGroupCountX || split > limits.maxGroupCountY)
        throw std::invalid_argument("vector BLAS dispatch exceeds group-count limit");
    if (!config_.immediate) check(zeCommandListReset(list_.get()), "zeCommandListReset(vector BLAS)");
    try {
        launch(list_, first, {static_cast<uint32_t>(groups), split, 1});
        if (finish) {
            barrier(list_);
            launch(list_, *finish, {finish_groups, 1, 1});
        }
    } catch (...) {
        if (config_.immediate) runtime_.wait_immediate(list_);
        throw;
    }
    if (config_.immediate) runtime_.wait_immediate(list_);
    else {
        close(list_);
        runtime_.submit(list_);
    }
}

void Level12::axpby(uint64_t n, float alpha, VectorInput x, float beta, VectorInput y, float* out) {
    check_output(out, n, alpha, beta);
    if (alpha != 0.0f) check_vector(x, n);
    if (beta != 0.0f) check_vector(y, n);
    arguments(axpby_, x.data, y.data, out, n, x.stride, y.stride, alpha, beta);
    dispatch(axpby_, groups_for(n, config_.workgroup * 4));
}

void Level12::reduce(VectorReduction op, uint64_t n, VectorInput x, VectorInput y, float* out) {
    if (!n || n > INT32_MAX || op > VectorReduction::norm)
        throw std::invalid_argument("unsupported reduction length or operation");
    check_output(out, 1, 1, 0);
    check_vector(x, n);
    if (op == VectorReduction::dot) check_vector(y, n);
    const auto groups = n <= 2048 ? 1U : static_cast<uint32_t>(
        std::min<size_t>(groups_for(n, config_.workgroup * 4), config_.reduction_groups));
    auto* partials = groups > 1 ? scratch(multiply(config_.reduction_groups, sizeof(float) * 4)) : nullptr;
    const auto operation = static_cast<uint32_t>(op);
    arguments(reduction_, x.data, y.data, partials, out, n, x.stride, y.stride, operation);
    if (groups > 1) arguments(reduce_partials_, partials, out, groups, operation);
    dispatch(reduction_, groups, groups > 1 ? &reduce_partials_ : nullptr);
}

void Level12::gemv(uint32_t rows, uint32_t columns, float alpha, MatrixInput a, VectorInput x,
                   float beta, VectorInput y, float* out, MatrixKind matrix, bool unit) {
    check_output(out, rows, alpha, beta);
    if (!columns || matrix > MatrixKind::triangular_upper || (matrix != MatrixKind::general && rows != columns) ||
        (unit && matrix < MatrixKind::triangular_lower))
        throw std::invalid_argument("unsupported GEMV dimensions or matrix structure");
    if (alpha != 0.0f) {
        check_matrix(a, rows, columns);
        check_vector(x, columns);
    }
    if (beta != 0.0f) check_vector(y, rows);
    if (matrix == MatrixKind::general && a.row == 1 && a.column != 1 && rows >= 256) {
        const auto groups = static_cast<uint32_t>(groups_for(rows, config_.workgroup));
        const auto splits = static_cast<uint32_t>(groups_for(columns, config_.column_chunk));
        const auto bytes = multiply(multiply(rows, splits), sizeof(float));
        if (alpha != 0.0f && splits > 1 && bytes <= 32 * 1024 * 1024) {
            auto* workspace = scratch(bytes);
            arguments(column_partials_, a.data, x.data, workspace, rows, columns, a.column, x.stride,
                      config_.column_chunk);
            arguments(column_finish_, workspace, y.data, out, rows, splits, y.stride, alpha, beta);
            dispatch(column_partials_, groups, &column_finish_, splits, groups);
        } else {
            arguments(column_gemv_, a.data, x.data, y.data, out, rows, columns,
                      a.column, x.stride, y.stride, alpha, beta);
            dispatch(column_gemv_, groups);
        }
    } else {
        arguments(row_gemv_, a.data, x.data, y.data, out, rows, columns, a.row, a.column, x.stride, y.stride,
                  alpha, beta, static_cast<uint32_t>(matrix), static_cast<uint32_t>(unit));
        dispatch(row_gemv_, groups_for(rows, config_.workgroup / 16));
    }
}

void Level12::ger(uint32_t rows, uint32_t columns, float alpha, VectorInput x, VectorInput y,
                  float beta, MatrixInput a, float* out) {
    const auto elements = multiply(rows, columns);
    check_output(out, elements, alpha, beta);
    if (alpha != 0.0f) {
        check_vector(x, rows);
        check_vector(y, columns);
    }
    if (beta != 0.0f) check_matrix(a, rows, columns);
    arguments(ger_, x.data, y.data, a.data, out, columns,
              x.stride, y.stride, a.row, a.column, alpha, beta);
    dispatch(ger_, groups_for(columns, config_.workgroup * 4), nullptr, rows);
}

void Level12::trsv(uint32_t order, MatrixInput a, VectorInput rhs, float* out, bool upper, bool unit) {
    if (!order || order > 512) throw std::invalid_argument("local TRSV supports orders from 1 to 512");
    check_output(out, order, 1, 0);
    check_vector(rhs, order);
    check_matrix(a, order, order);
    arguments(trsv_, a.data, rhs.data, out, order, a.row, a.column, rhs.stride,
              static_cast<uint32_t>(upper), static_cast<uint32_t>(unit));
    dispatch(trsv_, 1);
}
}
