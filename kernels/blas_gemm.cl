#pragma OPENCL EXTENSION cl_intel_subgroups : enable

static inline size_t offset(ulong row_stride, ulong column_stride, ulong batch_stride,
                            uint row, uint column, uint batch) {
    return row * row_stride + column * column_stride + batch * batch_stride;
}

static inline float finish(float product, float alpha, float beta, __global const float *addend,
                           size_t add_index) {
    const float scaled = alpha == 0.0f ? 0.0f : alpha * product;
    return beta == 0.0f ? scaled : fma(beta, addend[add_index], scaled);
}

__attribute__((reqd_work_group_size(16, 8, 1)))
__kernel void sgemm_tiled(__global const float *a, __global const float *b,
                          __global const float *addend, __global float *out,
                          uint rows, uint reduction, uint columns, float alpha, float beta,
                          ulong ar, ulong ac, ulong ab, ulong br, ulong bc, ulong bb,
                          ulong cr, ulong cc, ulong cb) {
    const uint x = get_local_id(0), y = get_local_id(1), batch = get_group_id(2);
    const uint row_start = get_group_id(1) * 16, col_start = get_group_id(0) * 16;
    const uint col = col_start + x;
    __local float lhs[16][17], rhs[16][17];
    float first = 0.0f, second = 0.0f;
    if (alpha != 0.0f) {
        for (uint k = 0; k < reduction; k += 16) {
            for (uint r = y; r < 16; r += 8) {
                const uint a_row = row_start + (ar == 1 ? x : r);
                const uint a_k = k + (ar == 1 ? r : x);
                lhs[a_row - row_start][a_k - k] = a_row < rows && a_k < reduction ?
                    a[offset(ar, ac, ab, a_row, a_k, batch)] : 0.0f;
                const uint b_k = k + (br == 1 ? x : r);
                const uint b_col = col_start + (br == 1 ? r : x);
                rhs[b_k - k][b_col - col_start] = b_col < columns && b_k < reduction ?
                    b[offset(br, bc, bb, b_k, b_col, batch)] : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
            for (uint i = 0; i < 16; ++i) {
                first = fma(lhs[y][i], rhs[i][x], first);
                second = fma(lhs[y + 8][i], rhs[i][x], second);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    const uint row = row_start + y;
    if (col < columns && row < rows)
        out[((size_t)batch * rows + row) * columns + col] =
            finish(first, alpha, beta, addend, offset(cr, cc, cb, row, col, batch));
    if (col < columns && row + 8 < rows)
        out[((size_t)batch * rows + row + 8) * columns + col] =
            finish(second, alpha, beta, addend, offset(cr, cc, cb, row + 8, col, batch));
}

// A subgroup cooperates on one dot product with a physically contiguous weight row.
__attribute__((reqd_work_group_size(16, 8, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void sgemv_weight_rows(__global const float *a, __global const float *b,
                                __global const float *addend, __global float *out,
                                uint rows, uint reduction, uint columns, float alpha, float beta,
                                ulong ab, ulong bb, ulong cr, ulong cc, ulong cb) {
    const uint col = get_group_id(0) * 8 + get_sub_group_id();
    const uint row = get_group_id(1), batch = get_group_id(2);
    const uint lane = get_sub_group_local_id();
    if (col >= columns) return;
    float sum = 0.0f;
    if (alpha != 0.0f) {
        const __global float *x = a + batch * ab + (size_t)row * reduction;
        const __global float *weight = b + batch * bb + (size_t)col * reduction;
        for (uint k = lane; k < reduction; k += 16) sum = fma(x[k], weight[k], sum);
        for (uint step = 8; step > 0; step /= 2) sum += intel_sub_group_shuffle_xor(sum, step);
    }
    if (lane == 0)
        out[((size_t)batch * rows + row) * columns + col] =
            finish(sum, alpha, beta, addend, offset(cr, cc, cb, row, col, batch));
}

__attribute__((reqd_work_group_size(16, 8, 1)))
__kernel void transpose_weights(__global const float *weights, __global float *aligned,
                                 uint reduction, uint columns) {
    __local float tile[16][17];
    const uint x = get_local_id(0), y = get_local_id(1);
    const uint k = get_group_id(0) * 16, c = get_group_id(1) * 16;
    for (uint r = y; r < 16; r += 8)
        tile[r][x] = c + r < columns && k + x < reduction ?
            weights[(size_t)(c + r) * reduction + k + x] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint r = y; r < 16; r += 8)
        if (k + r < reduction && c + x < columns)
            aligned[(size_t)(k + r) * columns + c + x] = tile[x][r];
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void sgemm_epilogue(__global float *out, __global const float *addend,
                             uint rows, uint columns, float alpha, float beta, ulong cr, ulong cc) {
    const size_t index = get_global_id(0);
    if (index >= (size_t)rows * columns) return;
    out[index] = finish(out[index], alpha, beta, addend, (index / columns) * cr + (index % columns) * cc);
}
