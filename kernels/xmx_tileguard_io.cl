static inline void gemm_xmx_guarded_io(__global const uint *packed_a,
                                      __global const uint *packed_b,
                                      __global float *c,
                                      __global const float *a,
                                      __global const float *b,
                                      __global const uint *fallback) {
#if (FULL_M == DIM_M && FULL_P == DIM_P) || FULL_M < 16 || FULL_P < 16
    gemm_xmx_guarded(packed_a, packed_b, c, a, b, fallback);
#else
    if (!fallback[0]) {
        gemm_xmx_packed(packed_a, packed_b, c);
        return;
    }

    const uint row = ((uint)get_group_id(1) * GROUP_Y + get_sub_group_id()) * MR;
    const uint col = (uint)get_group_id(0) * 16 * NR;
    enum { a_step = FULL_M % 4 == 0 ? 1 : 4, b_step = FULL_P % 4 == 0 ? 1 : 4 };
    Surface a_views[a_step], b_views[b_step];
#pragma unroll
    for (uint r = 0; r < a_step; ++r) a_views[r] = make_surface(a, FULL_M, FULL_N, a_step, r);
#pragma unroll
    for (uint r = 0; r < b_step; ++r) b_views[r] = make_surface(b, FULL_P, FULL_M, b_step, r);

    float result[MR][NR] = {{0.0f}};
    for (uint k = 0; k < FULL_M; k += TILE) {
        OperandTile data;
#if FULL_M % 4 == 0
        const Surface view = a_views[0];
        LOAD_A(view.base, view.width, view.height, view.pitch, (int2)(k, row), data.lhs[0]);
#else
        // Read each interleaved FP32 row residue into the contiguous XMX tile's row order.
#pragma unroll
        for (uint r = 0; r < 4; ++r) {
            const Surface view = a_views[r];
            uint rows[MR / 4];
#if MR == 8
            intel_sub_group_2d_block_read_32b_2r16x1c(view.base, view.width, view.height, view.pitch,
                                                   (int2)(k + view.prefix, row / 4), rows);
#else
            intel_sub_group_2d_block_read_32b_4r16x1c(view.base, view.width, view.height, view.pitch,
                                                   (int2)(k + view.prefix, row / 4), rows);
#endif
#pragma unroll
            for (uint i = 0; i < MR / 4; ++i) data.lhs[0][4 * i + r] = rows[i];
        }
#endif
#pragma unroll
        for (uint j = 0; j < NR; ++j) {
#if FULL_P % 4 == 0
            const Surface view = b_views[0];
            LOAD_B(view.base, view.width, view.height, view.pitch, (int2)(col + 16 * j, k), data.rhs[j]);
#else
#pragma unroll
            for (uint r = 0; r < 4; ++r) {
                const Surface view = b_views[r];
                uint rows[TILE / 4];
                LOAD_B_STRIDED(view.base, view.width, view.height, view.pitch,
                               (int2)(col + 16 * j + view.prefix, k / 4), rows);
#pragma unroll
                for (uint i = 0; i < TILE / 4; ++i) data.rhs[j][4 * i + r] = rows[i];
            }
#endif
        }
        accumulate(&data, result);
    }

    const uint lane = get_sub_group_local_id();
#pragma unroll
    for (uint i = 0; i < MR; ++i) {
#pragma unroll
        for (uint j = 0; j < NR; ++j) {
            const uint x = col + 16 * j + lane;
            if (row + i < FULL_N && x < FULL_P) c[(size_t)(row + i) * FULL_P + x] = result[i][j];
        }
    }
#endif
}
