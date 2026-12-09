__attribute__((reqd_work_group_size(TILE, TILE, 1)))
__kernel void gemm_tiled(__global const float *a, __global const float *b,
                         __global float *c) {
    const size_t col = get_global_id(0);
    const size_t row = get_global_id(1);
    const uint x = get_local_id(0);
    const uint y = get_local_id(1);
    __local float a_tile[TILE][TILE];
    __local float b_tile[TILE][TILE];
    float sum = 0.0f;
    for (size_t base = 0; base < DIM_M; base += TILE) {
        const size_t ak = base + x;
        const size_t bk = base + y;
        a_tile[y][x] = row < DIM_N && ak < DIM_M ? a[row * (size_t)DIM_M + ak] : 0.0f;
        b_tile[y][x] = bk < DIM_M && col < DIM_P ? b[bk * (size_t)DIM_P + col] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
#if UNROLL == 4
#pragma unroll 4
#else
#pragma unroll 1
#endif
        for (uint k = 0; k < TILE; ++k)
            sum += a_tile[y][k] * b_tile[k][x];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < DIM_N && col < DIM_P) c[row * (size_t)DIM_P + col] = sum;
}
