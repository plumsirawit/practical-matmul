#if PLANES == 2
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline uint2 split_fp16(float value) {
    const half high = convert_half_rte(value);
    const half low = convert_half_rte((value - (float)high) * 4096.0f);
    return (uint2)(as_ushort(high), as_ushort(low));
}

static inline void store_pair(__global uint *packed, size_t stride, float first, float second) {
    const uint2 words = split_fp16(first) | (split_fp16(second) << 16);
    packed[0] = words.s0;
    packed[stride] = words.s1;
}
#else
static inline uint bf16(float value) {
    const uint bits = as_uint(value);
    const uint magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) return (bits >> 16) | (magnitude > 0x7f800000u ? 0x40u : 0u);
    const uint rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
    return (rounded & 0x7fffu) == 0x7f80u ? rounded - 1 : rounded;
}

static inline uint3 split_bf16(float value) {
    const uint high = bf16(value);
    const float residual = value - as_float(high << 16);
    const uint mid = bf16(residual);
    const uint low = bf16(residual - as_float(mid << 16));
    return (uint3)(high, mid, low);
}

static inline void store_pair(__global uint *packed, size_t stride, float first, float second) {
    const uint3 words = split_bf16(first) | (split_bf16(second) << 16);
    packed[0] = words.s0;
    packed[stride] = words.s1;
    packed[2 * stride] = words.s2;
}
#endif

__kernel void pack_xmx(__global const float *a, __global const float *b,
                       __global uint *packed_a, __global uint *packed_b) {
    const size_t i = get_global_id(0);
    if (i < PLANE_A) {
        const uint row = 2 * ((i / 16) % (PACK_N / 2));
        const uint k = (i / (8 * (size_t)PACK_N)) * 16 + i % 16;
        const size_t offset = (size_t)row * FULL_M + k;
        const float first = row < FULL_N && k < FULL_M ? a[offset] : 0.0f;
        const float second = row + 1 < FULL_N && k < FULL_M ? a[offset + FULL_M] : 0.0f;
        store_pair(packed_a + i, PLANE_A, first, second);
    }
    if (i < (size_t)(PACK_M / 2) * PACK_P) {
        const uint pair = i / PACK_P, col = i % PACK_P;
        const uint k = 2 * pair;
        const size_t offset = (size_t)k * FULL_P + col;
        const float first = k < FULL_M && col < FULL_P ? b[offset] : 0.0f;
        const float second = k + 1 < FULL_M && col < FULL_P ? b[offset + FULL_P] : 0.0f;
        store_pair(packed_b + (size_t)pair * PITCH_B + col, PLANE_B, first, second);
    }
}
