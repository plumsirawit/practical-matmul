// Appended to block_advanced_gemm.cl. All seven products share the XY geometry
// and occupy independent regions selected by the workgroup's Z coordinate.
__attribute__((reqd_work_group_size(16, GROUP_Y, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_strassen_panel_batch(__global const float *restrict a,
                                       __global const float *restrict b,
                                       __global float *restrict c) {
    const uint product = get_global_id(2);
    a += product * (size_t)PANEL_STRIDE_A;
    b += product * (size_t)PANEL_STRIDE_B;
    c += product * (size_t)PANEL_STRIDE_C;
    const uint subgroup = (uint)get_group_id(1) * GROUP_Y + get_sub_group_id();
    const uint residue = subgroup % A_STEP;
    const uint row = (subgroup / A_STEP) * MR;
    const uint col = (uint)get_group_id(0) * (16 * NR);
    const Surface aa = make_surface(a, DIM_M, DIM_N, A_STEP, residue);
    Surface bb[B_STEP];
#pragma unroll
    for (uint r = 0; r < B_STEP; ++r) bb[r] = make_surface(b, DIM_P, DIM_M, B_STEP, r);
    float result[MR][NR] = {{0.0f}};

#if DOUBLE_BUFFER
    OperandTile even, odd;
    load_tile(aa, bb, row, col, 0, &even);
    for (uint base = 0; base + TILE < DIM_M; base += 2 * TILE) {
        load_tile(aa, bb, row, col, base + TILE, &odd);
        accumulate(&even, result);
        if (base + 2 * TILE < DIM_M) load_tile(aa, bb, row, col, base + 2 * TILE, &even);
        accumulate(&odd, result);
    }
#if ((DIM_M + TILE - 1) / TILE) % 2 != 0
    accumulate(&even, result);
#endif
#else
    for (uint base = 0; base < DIM_M; base += TILE) {
#if PREFETCH_DISTANCE > 0
        if (base + PREFETCH_DISTANCE * TILE < DIM_M)
            prefetch_tile(aa, bb, row, col, base + PREFETCH_DISTANCE * TILE);
#endif
        OperandTile current;
        load_tile(aa, bb, row, col, base, &current);
        accumulate(&current, result);
    }
#endif

#if A_STEP == 4 || DIM_P % 4 == 0
    const Surface cc = make_surface(c, DIM_P, DIM_N, A_STEP, residue);
#pragma unroll
    for (uint j = 0; j < NR; ++j) {
#pragma unroll
        for (uint i = 0; i < MR; i += STORE_ROWS) {
            uint rows[STORE_ROWS];
#pragma unroll
            for (uint r = 0; r < STORE_ROWS; ++r) rows[r] = as_uint(result[i + r][j]);
            STORE_C(cc.base, cc.width, cc.height, cc.pitch,
                    (int2)(col + 16 * j + cc.prefix, row + i), rows);
        }
    }
#else
    const uint lane = get_sub_group_local_id();
#pragma unroll
    for (uint i = 0; i < MR; ++i) {
        const uint r = row + i;
#pragma unroll
        for (uint j = 0; j < NR; ++j) {
            const uint x = col + 16 * j + lane;
            if (r < DIM_N && x < DIM_P) c[(size_t)r * DIM_P + x] = result[i][j];
        }
    }
#endif
}
