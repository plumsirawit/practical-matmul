static inline block_value read_contiguous(__global const float *data) {
#if VECTOR_WIDTH == 4
    return vload4(0, data);
#else
    return *data;
#endif
}

static inline void store_contiguous(__global float *data, block_value value) {
#if VECTOR_WIDTH == 4
    vstore4(value, 0, data);
#else
    *data = value;
#endif
}

static inline void block_store(__global float *data, uint row, uint col, block_value value) {
    if (row < FULL_N && col < FULL_P) store_contiguous(data + (size_t)row * FULL_P + col, value);
}

#if PACK_OPERANDS
static inline block_value block_read(__global const float *data, uint row, uint col, uint rows, uint cols) {
    return row < rows && col < cols ? read_contiguous(data + (size_t)row * cols + col) : (block_value)0.0f;
}

__kernel void algebra_pack(__global const float *a, __global const float *b, __global float *scratch) {
    const uint col = get_global_id(0) * VECTOR_WIDTH, row = get_global_id(1);
    if (row < HALF_N && col < HALF_M) {
        const block_value in[4] = {
            block_read(a, row, col, FULL_N, FULL_M),
            block_read(a, row, col + HALF_M, FULL_N, FULL_M),
            block_read(a, row + HALF_N, col, FULL_N, FULL_M),
            block_read(a, row + HALF_N, col + HALF_M, FULL_N, FULL_M)
        };
        block_value out[7];
        form_a(in, out);
#pragma unroll
        for (uint p = 0; p < 7; ++p) {
#if PACK_OPERANDS == 5
            const uint slot = left_forms[p].w;
#else
            const uint slot = p;
#endif
            if (slot < PACK_OPERANDS)
                store_contiguous(scratch + slot * (size_t)STRIDE_A + (size_t)row * HALF_M + col, out[p]);
        }
    }
    if (row < HALF_M && col < HALF_P) {
        const block_value in[4] = {
            block_read(b, row, col, FULL_M, FULL_P),
            block_read(b, row, col + HALF_P, FULL_M, FULL_P),
            block_read(b, row + HALF_M, col, FULL_M, FULL_P),
            block_read(b, row + HALF_M, col + HALF_P, FULL_M, FULL_P)
        };
        block_value out[7];
        form_b(in, out);
#pragma unroll
        for (uint p = 0; p < 7; ++p) {
#if PACK_OPERANDS == 5
            const uint slot = right_forms[p].w;
#else
            const uint slot = p;
#endif
            if (slot < PACK_OPERANDS)
                store_contiguous(scratch + PACK_OPERANDS * (size_t)STRIDE_A +
                                 slot * (size_t)STRIDE_B + (size_t)row * HALF_P + col, out[p]);
        }
    }
}
#endif

__kernel void algebra_recombine(__global const float *products, __global float *c) {
    const uint col = get_global_id(0) * VECTOR_WIDTH, row = get_global_id(1);
    if (row >= HALF_N || col >= HALF_P) return;
    block_value in[7], out[4];
#pragma unroll
    for (uint p = 0; p < 7; ++p)
        in[p] = read_contiguous(products + p * (size_t)STRIDE_C + (size_t)row * HALF_P + col);
    form_c(in, out);
    block_store(c, row, col, out[0]);
    block_store(c, row, col + HALF_P, out[1]);
    block_store(c, row + HALF_N, col, out[2]);
    block_store(c, row + HALF_N, col + HALF_P, out[3]);
}
