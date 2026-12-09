#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable

// A row is uniform across the subgroup and B is coalesced along lanes.
__attribute__((reqd_work_group_size(16, GROUP_Y, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_subgroup(__global const float *restrict a,
                            __global const float *restrict b,
                            __global float *restrict c) {
    const size_t row0 = (get_group_id(1) * GROUP_Y + get_sub_group_id()) * MR;
    const size_t col0 = get_group_id(0) * (16 * NR) + get_sub_group_local_id();
    size_t a_row[MR];
    size_t b_col[NR];
#pragma unroll
    for (uint i = 0; i < MR; ++i) a_row[i] = min(row0 + i, (size_t)DIM_N - 1) * DIM_M;
#pragma unroll
    for (uint j = 0; j < NR; ++j) b_col[j] = min(col0 + j * 16, (size_t)DIM_P - 1);

    float accum[MR][NR] = {{0.0f}};
#if UNROLL == 4
#pragma unroll 4
#else
#pragma unroll 1
#endif
    for (size_t k = 0; k < DIM_M; ++k) {
        float rhs[NR];
#pragma unroll
        for (uint j = 0; j < NR; ++j) rhs[j] = b[k * (size_t)DIM_P + b_col[j]];
#pragma unroll
        for (uint i = 0; i < MR; ++i) {
            const float lhs = a[a_row[i] + k];
#pragma unroll
            for (uint j = 0; j < NR; ++j) accum[i][j] = fma(lhs, rhs[j], accum[i][j]);
        }
    }
#pragma unroll
    for (uint i = 0; i < MR; ++i) {
#pragma unroll
        for (uint j = 0; j < NR; ++j) {
            const size_t col = col0 + j * 16;
            if (row0 + i < DIM_N && col < DIM_P)
                c[(row0 + i) * (size_t)DIM_P + col] = accum[i][j];
        }
    }
}
