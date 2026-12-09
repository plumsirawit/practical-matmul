// Each work-item holds an MR-by-NR output tile in private accumulators.
#define ROWS (GROUP_Y * MR)
#define COLS (GROUP_X * NR)

__attribute__((reqd_work_group_size(GROUP_X, GROUP_Y, 1)))
__kernel void gemm_blocked(__global const float *restrict a,
                           __global const float *restrict b,
                           __global float *restrict c) {
    const uint x = get_local_id(0);
    const uint y = get_local_id(1);
    const uint lid = y * GROUP_X + x;
    const size_t row0 = get_group_id(1) * ROWS;
    const size_t col0 = get_group_id(0) * COLS;
    __local float aa[TILE][ROWS + 1];
    __local float bb[TILE][COLS];
    float accum[MR][NR] = {{0.0f}};

    for (size_t base = 0; base < DIM_M; base += TILE) {
#pragma unroll
        for (uint l = lid; l < ROWS * TILE; l += GROUP_X * GROUP_Y) {
            const uint r = l / TILE;
            const uint k = l % TILE;
            aa[k][r] = row0 + r < DIM_N && base + k < DIM_M
                ? a[(row0 + r) * (size_t)DIM_M + base + k] : 0.0f;
        }
#pragma unroll
        for (uint l = lid; l < TILE * COLS; l += GROUP_X * GROUP_Y) {
            const uint k = l / COLS;
            const uint j = l % COLS;
            bb[k][j] = base + k < DIM_M && col0 + j < DIM_P
                ? b[(base + k) * (size_t)DIM_P + col0 + j] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#if UNROLL == 4
#pragma unroll 4
#else
#pragma unroll 1
#endif
        for (uint k = 0; k < TILE; ++k) {
            float rhs[NR];
#pragma unroll
            for (uint j = 0; j < NR; ++j) rhs[j] = bb[k][x + j * GROUP_X];
#pragma unroll
            for (uint i = 0; i < MR; ++i) {
                const float lhs = aa[k][y * MR + i];
#pragma unroll
                for (uint j = 0; j < NR; ++j) accum[i][j] = fma(lhs, rhs[j], accum[i][j]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#pragma unroll
    for (uint i = 0; i < MR; ++i) {
        const size_t row = row0 + y * MR + i;
#pragma unroll
        for (uint j = 0; j < NR; ++j) {
            const size_t col = col0 + x + j * GROUP_X;
            if (row < DIM_N && col < DIM_P) c[row * (size_t)DIM_P + col] = accum[i][j];
        }
    }
}
