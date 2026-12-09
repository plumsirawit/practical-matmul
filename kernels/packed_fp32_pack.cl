__kernel void pack_fp32(__global const float *a, __global const float *b,
                        __global float *packed_a, __global float *packed_b) {
    const size_t i = get_global_id(0);
    if (i < PLANE_A && i < (size_t)FULL_N * PACK_M) {
        const uint row = i / PACK_M, k = i % PACK_M;
        packed_a[(size_t)row * PITCH_A + k] = k < FULL_M ? a[(size_t)row * FULL_M + k] : 0.0f;
    }
    if (i < (size_t)PACK_M * PACK_P) {
        const uint k = i / PACK_P, col = i % PACK_P;
        packed_b[(size_t)k * PITCH_B + col] =
            k < FULL_M && col < FULL_P ? b[(size_t)k * FULL_P + col] : 0.0f;
    }
}
