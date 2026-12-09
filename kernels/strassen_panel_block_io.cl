#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#ifndef cl_intel_subgroup_2d_block_io
#error Intel subgroup 2D block I/O is required
#endif

static inline block_value panel_load(__global const float *data, uint cols, uint rows, uint pitch,
                                     uint x, uint y) {
    uint values[8];
    intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)data, 4 * cols, rows, 4 * pitch,
                                            (int2)(x, y), values);
    return as_float8(vload8(0, values));
}

static inline void panel_store(__global float *data, uint cols, uint rows, uint pitch,
                               uint x, uint y, block_value value) {
    uint values[8];
    vstore8(as_uint8(value), 0, values);
    intel_sub_group_2d_block_write_32b_8r16x1c(data, 4 * cols, rows, 4 * pitch, (int2)(x, y), values);
}

__attribute__((reqd_work_group_size(16, 4, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void strassen_panel_pack(__global const float *a, __global const float *b,
                                  __global float *scratch, uint first_row) {
    const uint x = get_group_id(0) * 16;
    const uint y = (get_group_id(1) * 4 + get_sub_group_id()) * 8;
    if (y < PANEL_N && x < HALF_M) {
        const uint rows = min((uint)PANEL_N, HALF_N - first_row);
        const __global float *top = a + (size_t)first_row * (2 * HALF_M);
        const __global float *bottom = top + (size_t)HALF_N * (2 * HALF_M);
        const block_value in[4] = {
            panel_load(top, HALF_M, rows, 2 * HALF_M, x, y),
            panel_load(top + HALF_M, HALF_M, rows, 2 * HALF_M, x, y),
            panel_load(bottom, HALF_M, rows, 2 * HALF_M, x, y),
            panel_load(bottom + HALF_M, HALF_M, rows, 2 * HALF_M, x, y)
        };
        block_value out[7];
        form_a(in, out);
#pragma unroll
        for (uint p = 0; p < 7; ++p)
            panel_store(scratch + p * (size_t)STRIDE_A, HALF_M, PANEL_N, HALF_M, x, y, out[p]);
    }
    if (first_row == 0 && y < HALF_M && x < HALF_P) {
        const __global float *bottom = b + (size_t)HALF_M * (2 * HALF_P);
        const block_value in[4] = {
            panel_load(b, HALF_P, HALF_M, 2 * HALF_P, x, y),
            panel_load(b + HALF_P, HALF_P, HALF_M, 2 * HALF_P, x, y),
            panel_load(bottom, HALF_P, HALF_M, 2 * HALF_P, x, y),
            panel_load(bottom + HALF_P, HALF_P, HALF_M, 2 * HALF_P, x, y)
        };
        block_value out[7];
        form_b(in, out);
        __global float *packed = scratch + 7 * (size_t)STRIDE_A;
#pragma unroll
        for (uint p = 0; p < 7; ++p)
            panel_store(packed + p * (size_t)STRIDE_B, HALF_P, HALF_M, HALF_P, x, y, out[p]);
    }
}

__attribute__((reqd_work_group_size(16, 4, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void strassen_panel_recombine(__global const float *products, __global float *c, uint first_row) {
    const uint x = get_group_id(0) * 16;
    const uint y = (get_group_id(1) * 4 + get_sub_group_id()) * 8;
    const uint rows = min((uint)PANEL_N, HALF_N - first_row);
    if (y >= rows || x >= HALF_P) return;
    block_value in[7], out[4];
#pragma unroll
    for (uint p = 0; p < 7; ++p)
        in[p] = panel_load(products + p * (size_t)STRIDE_C, HALF_P, PANEL_N, HALF_P, x, y);
    form_c(in, out);
    __global float *top = c + (size_t)first_row * (2 * HALF_P);
    __global float *bottom = top + (size_t)HALF_N * (2 * HALF_P);
    panel_store(top, HALF_P, rows, 2 * HALF_P, x, y, out[0]);
    panel_store(top + HALF_P, HALF_P, rows, 2 * HALF_P, x, y, out[1]);
    panel_store(bottom, HALF_P, rows, 2 * HALF_P, x, y, out[2]);
    panel_store(bottom + HALF_P, HALF_P, rows, 2 * HALF_P, x, y, out[3]);
}
