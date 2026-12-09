// Appended to block_advanced_gemm.cl. DIM_M is one half of the full K.
static inline void load_coefficient_tile(const Surface a[2], const Surface b[2], uint point,
                                         uint row, uint col, uint base, OperandTile *data) {
#if EVALUATE
    load_tile(a[0], &b[0], row, col, base, data);
    OperandTile second;
    load_tile(a[1], &b[1], row, col, base, &second);
    const uint sign = point << 31;
#pragma unroll
    for (uint q = 0; q < A_CHUNKS; ++q) {
#pragma unroll
        for (uint i = 0; i < MR; ++i)
            data->lhs[q][i] = as_uint(as_float(data->lhs[q][i]) + as_float(second.lhs[q][i] ^ sign));
    }
#pragma unroll
    for (uint j = 0; j < NR; ++j) {
#pragma unroll
        for (uint k = 0; k < TILE; ++k)
            data->rhs[j][k] = as_uint(as_float(data->rhs[j][k]) + as_float(second.rhs[j][k] ^ sign));
    }
#else
    load_tile(a[point], &b[point], row, col, base, data);
#endif
}

__attribute__((reqd_work_group_size(16, GROUP_Y * 2, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_coefficient_local(__global const float *restrict a,
                                     __global const float *restrict b,
                                     __global float *restrict c) {
    // Adjacent subgroups produce the two contributions to the same output tile.
    const uint subgroup = get_sub_group_id();
    const uint point = subgroup % 2, tile_row = subgroup / 2;
    const uint row = ((uint)get_group_id(1) * GROUP_Y + tile_row) * MR;
    const uint col = (uint)get_group_id(0) * 16 * NR;
    const Surface aa[2] = {
        {(__global void *)a, DIM_M * 4, DIM_N, DIM_M * 8, 0},
        {(__global void *)(a + DIM_M), DIM_M * 4, DIM_N, DIM_M * 8, 0}
    };
    const Surface bb[2] = {
        make_surface(b, DIM_P, DIM_M, 1, 0),
        make_surface(b + (size_t)DIM_M * DIM_P, DIM_P, DIM_M, 1, 0)
    };
    float result[MR][NR] = {0};
#if DOUBLE_BUFFER
    uint base = 0;
    OperandTile even, odd;
    load_coefficient_tile(aa, bb, point, row, col, 0, &even);
    for (; base + TILE < DIM_M; base += 2 * TILE) {
        load_coefficient_tile(aa, bb, point, row, col, base + TILE, &odd);
        accumulate(&even, result);
        if (base + 2 * TILE < DIM_M)
            load_coefficient_tile(aa, bb, point, row, col, base + 2 * TILE, &even);
        accumulate(&odd, result);
    }
    if (base < DIM_M) accumulate(&even, result);
#else
    for (uint base = 0; base < DIM_M; base += TILE) {
#if PREFETCH_DISTANCE > 0
        const uint next = base + PREFETCH_DISTANCE * TILE;
        if (next < DIM_M) {
#if EVALUATE
            prefetch_tile(aa[0], &bb[0], row, col, next);
            prefetch_tile(aa[1], &bb[1], row, col, next);
#else
            prefetch_tile(aa[point], &bb[point], row, col, next);
#endif
        }
#endif
        OperandTile current;
        load_coefficient_tile(aa, bb, point, row, col, base, &current);
        accumulate(&current, result);
    }
#endif

    // Only the second contribution uses SLM. The first stays in registers.
    __local float second[GROUP_Y * MR][16 * NR];
    const uint lane = get_sub_group_local_id();
    if (point == 1) {
#pragma unroll
        for (uint i = 0; i < MR; ++i) {
#pragma unroll
            for (uint j = 0; j < NR; ++j)
                second[tile_row * MR + i][16 * j + lane] = result[i][j];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (point == 0) {
        const Surface cc = make_surface(c, DIM_P, DIM_N, 1, 0);
#pragma unroll
        for (uint j = 0; j < NR; ++j) {
#pragma unroll
            for (uint i = 0; i < MR; i += STORE_ROWS) {
                uint rows[STORE_ROWS];
#pragma unroll
                for (uint r = 0; r < STORE_ROWS; ++r) {
                    const float combined = result[i + r][j] + second[tile_row * MR + i + r][16 * j + lane];
                    rows[r] = as_uint(EVALUATE ? 0.5f * combined : combined);
                }
                STORE_C(cc.base, cc.width, cc.height, cc.pitch, (int2)(col + 16 * j, row + i), rows);
            }
        }
    }
}
