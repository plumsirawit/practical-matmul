__kernel void gemm_naive(__global const float *a, __global const float *b,
                         __global float *c) {
    const size_t col = get_global_id(0);
    const size_t row = get_global_id(1);
    if (row >= DIM_N || col >= DIM_P) return;

    float sum = 0.0f;
    for (size_t k = 0; k < DIM_M; ++k)
        sum += a[row * (size_t)DIM_M + k] * b[k * (size_t)DIM_P + col];
    c[row * (size_t)DIM_P + col] = sum;
}
