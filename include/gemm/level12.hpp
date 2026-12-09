#pragma once

#include "gemm/compiler.hpp"
#include "gemm/runtime.hpp"

#include <optional>

namespace gemm {

struct VectorInput {
    const float* data;
    uint64_t stride;
};

struct MatrixInput {
    const float* data;
    uint64_t row, column;
};

enum class VectorReduction : uint32_t { dot, absolute_sum, norm };
enum class MatrixKind : uint32_t { general, symmetric_lower, symmetric_upper, triangular_lower, triangular_upper };

struct VectorLaunch {
    uint32_t workgroup = 128;
    uint32_t reduction_groups = 256;
    bool immediate = false;
    uint32_t column_chunk = 128;
};

// Output is contiguous and disjoint from the inputs. Callers order producers,
// keep storage alive through completion, and serialize calls on an instance.
class Level12 {
public:
    Level12(const Runtime& runtime, const Compiler& compiler, VectorLaunch config = {});
    void axpby(uint64_t n, float alpha, VectorInput x, float beta, VectorInput y, float* out);
    void reduce(VectorReduction op, uint64_t n, VectorInput x, VectorInput y, float* out);
    void gemv(uint32_t rows, uint32_t columns, float alpha, MatrixInput a, VectorInput x,
              float beta, VectorInput y, float* out, MatrixKind matrix = MatrixKind::general, bool unit = false);
    void ger(uint32_t rows, uint32_t columns, float alpha, VectorInput x, VectorInput y,
             float beta, MatrixInput a, float* out);
    void trsv(uint32_t order, MatrixInput a, VectorInput rhs, float* out, bool upper, bool unit);

private:
    void dispatch(const Kernel& first, size_t groups, const Kernel* finish = nullptr,
                  uint32_t split = 1, uint32_t finish_groups = 1);
    void* scratch(size_t bytes);

    const Runtime& runtime_;
    const VectorLaunch config_;
    Module module_;
    Kernel axpby_, reduction_, reduce_partials_, row_gemv_, column_gemv_, column_partials_, column_finish_, ger_, trsv_;
    std::optional<Buffer> partials_;
    List list_;
};
}
