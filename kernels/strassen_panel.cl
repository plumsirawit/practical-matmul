// The C++ lowering prepends the exact Strassen input and output forms.
static inline block_value panel_read(__global const float *data) {
#if VECTOR_WIDTH == 4
    return vload4(0, data);
#else
    return *data;
#endif
}

static inline void panel_write(__global float *data, block_value value) {
#if VECTOR_WIDTH == 4
    vstore4(value, 0, data);
#else
    *data = value;
#endif
}

__kernel void strassen_panel_pack(__global const float *a, __global const float *b,
                                  __global float *scratch, uint first_row) {
    const uint col = get_global_id(0) * VECTOR_WIDTH;
    const uint row = get_global_id(1);
    if (row < PANEL_N && col < HALF_M) {
        block_value out[7] = {0};
        const uint original_row = first_row + row;
        if (original_row < HALF_N) {
            const size_t top = (size_t)original_row * (2 * HALF_M) + col;
            const size_t bottom = top + (size_t)HALF_N * (2 * HALF_M);
            const block_value in[4] = {panel_read(a + top), panel_read(a + top + HALF_M),
                panel_read(a + bottom), panel_read(a + bottom + HALF_M)};
            form_a(in, out);
        }
#pragma unroll
        for (uint p = 0; p < 7; ++p)
            panel_write(scratch + p * (size_t)STRIDE_A + (size_t)row * HALF_M + col, out[p]);
    }
    if (first_row == 0 && row < HALF_M && col < HALF_P) {
        const size_t top = (size_t)row * (2 * HALF_P) + col;
        const size_t bottom = top + (size_t)HALF_M * (2 * HALF_P);
        const block_value in[4] = {panel_read(b + top), panel_read(b + top + HALF_P),
            panel_read(b + bottom), panel_read(b + bottom + HALF_P)};
        block_value out[7];
        form_b(in, out);
#pragma unroll
        for (uint p = 0; p < 7; ++p)
            panel_write(scratch + 7 * (size_t)STRIDE_A + p * (size_t)STRIDE_B +
                        (size_t)row * HALF_P + col, out[p]);
    }
}

__kernel void strassen_panel_recombine(__global const float *products, __global float *c, uint first_row) {
    const uint col = get_global_id(0) * VECTOR_WIDTH;
    const uint row = get_global_id(1);
    const uint original_row = first_row + row;
    if (row >= PANEL_N || original_row >= HALF_N || col >= HALF_P) return;
    block_value in[7], out[4];
#pragma unroll
    for (uint p = 0; p < 7; ++p)
        in[p] = panel_read(products + p * (size_t)STRIDE_C + (size_t)row * HALF_P + col);
    form_c(in, out);
    const size_t top = (size_t)original_row * (2 * HALF_P) + col;
    const size_t bottom = top + (size_t)HALF_N * (2 * HALF_P);
    panel_write(c + top, out[0]);
    panel_write(c + top + HALF_P, out[1]);
    panel_write(c + bottom, out[2]);
    panel_write(c + bottom + HALF_P, out[3]);
}
