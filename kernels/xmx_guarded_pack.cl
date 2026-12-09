__kernel void reset_xmx_guard(__global uint *fallback) {
    fallback[0] = 0;
}

static inline bool outside_xmx_range(float value) {
    return (as_uint(value) & 0x7fffffffu) > 0x41800000u; // Magnitude greater than 16, including nonfinite values.
}

__kernel void pack_xmx_guarded(__global const float *a, __global const float *b,
                              __global uint *packed_a, __global uint *packed_b,
                              volatile __global uint *fallback) {
    const size_t i = get_global_id(0);
#if FULL_M > 8192
    if (i == 0) atomic_or(fallback, 1u);
#else
    bool outside = false;
    if (i < PLANE_A) {
        const uint row = 2 * ((i / 16) % (PACK_N / 2));
        const uint k = (i / (8 * (size_t)PACK_N)) * 16 + i % 16;
        const size_t offset = (size_t)row * FULL_M + k;
        const float first = row < FULL_N && k < FULL_M ? a[offset] : 0.0f;
        const float second = row + 1 < FULL_N && k < FULL_M ? a[offset + FULL_M] : 0.0f;
        outside = outside_xmx_range(first) || outside_xmx_range(second);
        store_pair(packed_a + i, PLANE_A, first, second);
    }
    if (i < (size_t)(PACK_M / 2) * PACK_P) {
        const uint pair = i / PACK_P, col = i % PACK_P;
        const uint k = 2 * pair;
        const size_t offset = (size_t)k * FULL_P + col;
        const float first = k < FULL_M && col < FULL_P ? b[offset] : 0.0f;
        const float second = k + 1 < FULL_M && col < FULL_P ? b[offset + FULL_P] : 0.0f;
        outside |= outside_xmx_range(first) || outside_xmx_range(second);
        store_pair(packed_b + (size_t)pair * PITCH_B + col, PLANE_B, first, second);
    }
    if (outside) atomic_or(fallback, 1u);
#endif
}
