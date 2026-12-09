__attribute__((reqd_work_group_size(16, GROUP_Y, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_xmx_tileguard(__global const uint *restrict packed_a,
                                 __global const uint *restrict packed_b,
                                 __global float *restrict c,
                                 __global const float *restrict a,
                                 __global const float *restrict b,
                                 __global const uint *flags) {
    const uint row = ((uint)get_group_id(1) * GROUP_Y + get_sub_group_id()) * MR;
    const uint col = (uint)get_group_id(0) * 16 * NR;
    if (row >= FULL_N || col >= FULL_P) return;
    const __global uint *selected = flags + row / 8;
#pragma unroll
    for (uint i = 1; i < MR / 8; ++i) {
        if (row + 8 * i < PACK_N) {
            const __global uint *candidate = flags + row / 8 + i;
            if (*candidate) selected = candidate;
        }
    }
#pragma unroll
    for (uint j = 0; j < NR; ++j) {
        if (col + 16 * j < PACK_P) {
            const __global uint *candidate = flags + PACK_N / 8 + col / 16 + j;
            if (*candidate) selected = candidate;
        }
    }
    gemm_xmx_guarded(packed_a, packed_b, c, a, b, selected);
}
