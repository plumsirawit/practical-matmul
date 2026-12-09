__attribute__((reqd_work_group_size(16, GROUP_Y, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_xmx_guarded(__global const uint *restrict packed_a,
                               __global const uint *restrict packed_b,
                               __global float *restrict c,
                               __global const float *restrict a,
                               __global const float *restrict b,
                               __global const uint *fallback) {
    if (!fallback[0]) {
        gemm_xmx_packed(packed_a, packed_b, c);
        return;
    }
#if FULL_M == DIM_M && FULL_P == DIM_P
    gemm_block_advanced(a, b, c);
#else
    // The original pitch may be ragged, while the packed leaf assumes an aligned surface.
    const uint row = ((uint)get_group_id(1) * GROUP_Y + get_sub_group_id()) * MR;
    const uint col = (uint)get_group_id(0) * 16 * NR + get_sub_group_local_id();
    for (uint r = 0; r < MR && row + r < FULL_N; ++r) {
        for (uint j = 0; j < NR && col + 16 * j < FULL_P; ++j) {
            const uint x = col + 16 * j;
            float result = 0.0f;
            for (uint k = 0; k < FULL_M; ++k)
                result = fma(a[(size_t)(row + r) * FULL_M + k], b[(size_t)k * FULL_P + x], result);
            c[(size_t)(row + r) * FULL_P + x] = result;
        }
    }
#endif
}
