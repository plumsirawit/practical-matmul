#ifndef cl_intel_subgroup_2d_block_io
#error Intel subgroup block I/O is required
#endif

__attribute__((reqd_work_group_size(16, 4, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void sgemm_batch_block(__global const float *a, __global const float *b,
                                __global const float *addend, __global float *out,
                                uint rows, uint reduction, uint columns, float alpha, float beta,
                                ulong ab, ulong bb, ulong cr, ulong cc, ulong cb) {
    const uint batch = get_group_id(2);
    const uint row = ((uint)get_group_id(1) * 4 + get_sub_group_id()) * 8;
    const uint col = (uint)get_group_id(0) * 16;
    if (row >= rows) return;
    float sums[8] = {0.0f};
    if (alpha != 0.0f) {
        __global void *lhs = (__global void *)(a + batch * ab);
        __global void *rhs = (__global void *)(b + batch * bb);
        for (uint k = 0; k < reduction; k += 16) {
            uint av[8], bv[16];
            intel_sub_group_2d_block_read_32b_8r16x1c(lhs, reduction * 4, rows, reduction * 4,
                (int2)(k, row), av);
            intel_sub_group_2d_block_read_32b_16r16x1c(rhs, columns * 4, reduction, columns * 4,
                (int2)(col, k), bv);
#pragma unroll
            for (uint i = 0; i < 16; ++i) {
#pragma unroll
                for (uint r = 0; r < 8; ++r)
                    sums[r] = fma(intel_sub_group_shuffle(as_float(av[r]), i), as_float(bv[i]), sums[r]);
            }
        }
    }
    __global float *dst = out + (size_t)batch * rows * columns;
    if (alpha == 1.0f && beta == 0.0f) {
        uint bits[8];
#pragma unroll
        for (uint r = 0; r < 8; ++r) bits[r] = as_uint(sums[r]);
        intel_sub_group_2d_block_write_32b_8r16x1c(dst, columns * 4, rows, columns * 4,
            (int2)(col, row), bits);
    } else {
        const uint x = col + get_sub_group_local_id();
#pragma unroll
        for (uint r = 0; r < 8; ++r) {
            if (row + r < rows)
                dst[(size_t)(row + r) * columns + x] =
                    finish(sums[r], alpha, beta, addend, offset(cr, cc, cb, row + r, x, batch));
        }
    }
}
