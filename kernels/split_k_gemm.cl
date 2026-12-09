#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#if DIM_P % 4 == 0 && DIM_P >= 16
#ifndef cl_intel_subgroup_2d_block_io
#error Intel subgroup 2D block I/O is required for the aligned split-K kernel
#endif
#define B_BLOCK_IO 1
#endif

// One workgroup computes a stripe of one output row. Each subgroup takes
// a contiguous set of reduction tiles and contributes one partial stripe.
__attribute__((reqd_work_group_size(16, GROUP_Y, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_split_k(__global const float *restrict a,
                           __global const float *restrict b,
                           __global float *restrict c) {
    const uint subgroup = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const size_t row = get_group_id(1);
    const uint col0 = (uint)get_group_id(0) * (16 * NR);
    const uint tiles = (DIM_M + 15) / 16;
    const uint per_subgroup = (tiles + GROUP_Y - 1) / GROUP_Y;
    const uint first = subgroup * per_subgroup;
    const uint last = min(first + per_subgroup, tiles);
    __local float partial[GROUP_Y][16 * NR];
    float sum[NR] = {0.0f};

    for (uint tile = first; tile < last; ++tile) {
        const uint k0 = tile * 16;
        const float a_lane = k0 + lane < DIM_M ? a[row * DIM_M + k0 + lane] : 0.0f;
        uint rhs[NR][16];
#pragma unroll
        for (uint j = 0; j < NR; ++j) {
#ifdef B_BLOCK_IO
            intel_sub_group_2d_block_read_32b_16r16x1c((__global void *)b, DIM_P * 4u, DIM_M, DIM_P * 4u,
                                                      (int2)(col0 + 16 * j, k0), rhs[j]);
#else
            const uint col = col0 + lane + 16 * j;
#pragma unroll
            for (uint k = 0; k < 16; ++k) {
                rhs[j][k] = col < DIM_P && k0 + k < DIM_M
                    ? as_uint(b[(size_t)(k0 + k) * DIM_P + col]) : 0;
            }
#endif
        }
#pragma unroll
        for (uint k = 0; k < 16; ++k) {
            const float lhs = intel_sub_group_shuffle(a_lane, k);
#pragma unroll
            for (uint j = 0; j < NR; ++j) sum[j] = fma(lhs, as_float(rhs[j][k]), sum[j]);
        }
    }

#pragma unroll
    for (uint j = 0; j < NR; ++j) partial[subgroup][lane + 16 * j] = sum[j];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (subgroup == 0) {
#pragma unroll
        for (uint j = 0; j < NR; ++j) {
            const uint col = col0 + lane + 16 * j;
            if (col < DIM_P) {
                float total = partial[0][lane + 16 * j];
#pragma unroll
                for (uint y = 1; y < GROUP_Y; ++y) total += partial[y][lane + 16 * j];
                c[row * DIM_P + col] = total;
            }
        }
    }
}
