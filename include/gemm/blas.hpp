#pragma once

#include "gemm/plan.hpp"

namespace gemm {

// Strides are in elements. A zero stride broadcasts that dimension.
struct MatrixStrides {
    uint64_t row, column, batch;
    bool row_major(uint32_t columns) const { return row == columns && column == 1; }
    bool transposed(uint32_t rows) const { return row == 1 && column == rows; }
};

struct GemmProblem {
    Shape shape;
    uint32_t batches;
    MatrixStrides a, b, addend;
    float alpha, beta;
};

struct GemmOperands {
    DeviceMatrices matrices;
    const float* addend;
};

// FP32 output is contiguous and disjoint from the inputs. The caller owns the
// input spans, orders producers, and serializes access to the execution state.
class Sgemm {
public:
    Sgemm(const Runtime& runtime, const Compiler& compiler);
    static bool accepts_xmx(const GemmProblem& problem);
    static bool accepts_gemv(const GemmProblem& problem);
    static bool accepts_batch_block(const GemmProblem& problem);
    void execute(const GemmProblem& problem, GemmOperands operands, const ExecutionPlan* xmx = nullptr,
                 bool reuse_right = false);

private:
    const Runtime& runtime_;
    Module module_;
    Kernel tiled_, gemv_, batch_block_, transpose_, epilogue_;
    std::optional<Buffer> right_;
    List list_;
};
}
