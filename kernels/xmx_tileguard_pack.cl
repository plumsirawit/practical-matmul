__kernel void pack_xmx_tileguard(__global const float *a, __global const float *b,
                                __global uint *packed_a, __global uint *packed_b,
                                __global uint *fallback) {
    const uint group = get_group_id(0);
    const uint thread = get_local_id(0);
#if FULL_M > 8192
    if (thread == 0) fallback[group] = 1;
#else
    volatile __local uint invalid;
    if (thread == 0) invalid = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    bool outside = false;
    if (group < PACK_N / 8) {
        for (uint i = thread; i < 4 * PACK_M; i += get_local_size(0)) {
            const uint tile = i / 64, lane = i % 16;
            const uint row = group * 8 + 2 * ((i / 16) % 4);
            const uint k = tile * 16 + lane;
            const size_t from = (size_t)row * FULL_M + k;
            const float first = row < FULL_N && k < FULL_M ? a[from] : 0.0f;
            const float second = row + 1 < FULL_N && k < FULL_M ? a[from + FULL_M] : 0.0f;
            outside |= outside_xmx_range(first) || outside_xmx_range(second);
            const size_t to = (size_t)tile * (8 * PACK_N) + row * 8 + lane;
            store_pair(packed_a + to, PLANE_A, first, second);
        }
    } else {
        const uint col_start = (group - PACK_N / 8) * 16;
        for (uint i = thread; i < 8 * PACK_M; i += get_local_size(0)) {
            const uint pair = i / 16, col = col_start + i % 16;
            const uint k = 2 * pair;
            const size_t from = (size_t)k * FULL_P + col;
            const float first = k < FULL_M && col < FULL_P ? b[from] : 0.0f;
            const float second = k + 1 < FULL_M && col < FULL_P ? b[from + FULL_P] : 0.0f;
            outside |= outside_xmx_range(first) || outside_xmx_range(second);
            store_pair(packed_b + (size_t)pair * PITCH_B + col, PLANE_B, first, second);
        }
    }
    if (outside) atomic_or(&invalid, 1u);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (thread == 0) fallback[group] = invalid;
#endif
}
