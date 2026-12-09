static inline void encode(float values[POINTS]) {
#if EVALUATE
#pragma unroll
    for (uint width = 1; width < POINTS; width *= 2) {
#pragma unroll
        for (uint i = 0; i < POINTS; i += 2 * width) {
#pragma unroll
            for (uint j = 0; j < width; ++j) {
                const float x = values[i + j], y = values[i + j + width];
                values[i + j] = x + y;
                values[i + j + width] = x - y;
            }
        }
    }
#endif
}

__kernel void pack_middle(__global const float *a, __global const float *b, __global float *scratch) {
    const size_t e = get_global_id(0);
    if (e < (size_t)FULL_N * LEAF_M) {
        const size_t row = e / LEAF_M, k = e % LEAF_M;
        float values[POINTS];
#pragma unroll
        for (uint t = 0; t < POINTS; ++t) {
            const size_t index = k + (size_t)t * LEAF_M;
            values[t] = index < FULL_M ? a[row * FULL_M + index] : 0.0f;
        }
        encode(values);
#pragma unroll
        for (uint t = 0; t < POINTS; ++t)
            scratch[t * (size_t)STRIDE_A + e] = values[t];
    }
    if (e < (size_t)LEAF_M * FULL_P) {
        const size_t k = e / FULL_P, col = e % FULL_P;
        float values[POINTS];
#pragma unroll
        for (uint t = 0; t < POINTS; ++t) {
            const size_t index = k + (size_t)t * LEAF_M;
            values[t] = index < FULL_M ? b[index * FULL_P + col] : 0.0f;
        }
        encode(values);
#pragma unroll
        for (uint t = 0; t < POINTS; ++t)
            scratch[POINTS * (size_t)STRIDE_A + t * (size_t)STRIDE_B + e] = values[t];
    }
}

__kernel void project_middle(__global const float *products, __global float *c) {
    const size_t e = get_global_id(0);
    if (e >= (size_t)FULL_N * FULL_P) return;
    float value = products[e];
#pragma unroll
    for (uint t = 1; t < POINTS; ++t) value += products[t * (size_t)STRIDE_C + e];
#if EVALUATE
    value *= 1.0f / POINTS;
#endif
    c[e] = value;
}
