static inline block_value grid_read(__global const float *data) {
#if VECTOR_WIDTH == 4
    return vload4(0, data);
#else
    return *data;
#endif
}

static inline void grid_write(__global float *data, block_value value) {
#if VECTOR_WIDTH == 4
    vstore4(value, 0, data);
#else
    *data = value;
#endif
}

__kernel void strassen_grid_pack_a(__global const float *a, __global float *packed) {
    const uint col = get_global_id(0) * VECTOR_WIDTH;
    const uint row = get_global_id(1);
    if (row >= PACKED_N || col >= HALF_M) return;
    block_value out[7] = {0};
    if (row < HALF_N) {
        const size_t top = (size_t)row * (2 * HALF_M) + col;
        const size_t bottom = top + (size_t)HALF_N * (2 * HALF_M);
        const block_value in[4] = {grid_read(a + top), grid_read(a + top + HALF_M),
            grid_read(a + bottom), grid_read(a + bottom + HALF_M)};
        form_a(in, out);
    }
#pragma unroll
    for (uint p = 0; p < 7; ++p)
        grid_write(packed + p * (size_t)STRIDE_A + (size_t)row * HALF_M + col, out[p]);
}

__kernel void strassen_grid_pack_b(__global const float *b, __global float *packed, uint first_col) {
    const uint col = get_global_id(0) * VECTOR_WIDTH;
    const uint row = get_global_id(1);
    if (row >= HALF_M || col >= PANEL_P) return;
    block_value out[7] = {0};
    const uint original_col = first_col + col;
    if (original_col < HALF_P) {
        const size_t top = (size_t)row * (2 * HALF_P) + original_col;
        const size_t bottom = top + (size_t)HALF_M * (2 * HALF_P);
        const block_value in[4] = {grid_read(b + top), grid_read(b + top + HALF_P),
            grid_read(b + bottom), grid_read(b + bottom + HALF_P)};
        form_b(in, out);
    }
#pragma unroll
    for (uint p = 0; p < 7; ++p)
        grid_write(packed + p * (size_t)STRIDE_B + (size_t)row * PANEL_P + col, out[p]);
}

__kernel void strassen_grid_recombine(__global const float *products, __global float *c,
                                      uint first_row, uint first_col) {
    const uint col = get_global_id(0) * VECTOR_WIDTH;
    const uint row = get_global_id(1);
    const uint original_row = first_row + row, original_col = first_col + col;
    if (row >= PANEL_N || col >= PANEL_P || original_row >= HALF_N || original_col >= HALF_P) return;
    block_value in[7], out[4];
#pragma unroll
    for (uint p = 0; p < 7; ++p)
        in[p] = grid_read(products + p * (size_t)STRIDE_C + (size_t)row * PANEL_P + col);
    form_c(in, out);
    const size_t top = (size_t)original_row * (2 * HALF_P) + original_col;
    const size_t bottom = top + (size_t)HALF_N * (2 * HALF_P);
    grid_write(c + top, out[0]);
    grid_write(c + top + HALF_P, out[1]);
    grid_write(c + bottom, out[2]);
    grid_write(c + bottom + HALF_P, out[3]);
}
