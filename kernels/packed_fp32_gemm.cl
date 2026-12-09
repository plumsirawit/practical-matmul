// Uses the existing advanced leaf tile helpers with independent packed pitches.
__attribute__((reqd_work_group_size(16, GROUP_Y, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_packed_fp32(__global const float *restrict a,
                               __global const float *restrict b,
                               __global float *restrict c) {
    const uint row = ((uint)get_group_id(1) * GROUP_Y + get_sub_group_id()) * MR;
    const uint col = (uint)get_group_id(0) * 16 * NR;
    const Surface aa = {(__global void *)a, 4 * PACK_M, FULL_N, 4 * PITCH_A, 0};
    const Surface bb[1] = {{(__global void *)b, 4 * PACK_P, PACK_M, 4 * PITCH_B, 0}};
    float result[MR][NR] = {0};

#if DOUBLE_BUFFER
    OperandTile first, second;
    load_tile(aa, bb, row, col, 0, &first);
    for (uint k = 0; k + TILE < DIM_M; k += 2 * TILE) {
        load_tile(aa, bb, row, col, k + TILE, &second);
        accumulate(&first, result);
        if (k + 2 * TILE < DIM_M) load_tile(aa, bb, row, col, k + 2 * TILE, &first);
        accumulate(&second, result);
    }
#if ((DIM_M + TILE - 1) / TILE) % 2
    accumulate(&first, result);
#endif
#else
    for (uint k = 0; k < DIM_M; k += TILE) {
#if PREFETCH_DISTANCE > 0
        if (k + PREFETCH_DISTANCE * TILE < DIM_M)
            prefetch_tile(aa, bb, row, col, k + PREFETCH_DISTANCE * TILE);
#endif
        OperandTile data;
        load_tile(aa, bb, row, col, k, &data);
        accumulate(&data, result);
    }
#endif

#if FULL_P % 4 == 0
#pragma unroll
    for (uint j = 0; j < NR; ++j) {
#pragma unroll
        for (uint i = 0; i < MR; i += STORE_ROWS) {
            uint values[STORE_ROWS];
#pragma unroll
            for (uint r = 0; r < STORE_ROWS; ++r) values[r] = as_uint(result[i + r][j]);
            STORE_C(c, 4 * FULL_P, FULL_N, 4 * FULL_P, (int2)(col + 16 * j, row + i), values);
        }
    }
#else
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
