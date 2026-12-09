// Uses the block I/O primitives and arithmetic from block_advanced_gemm.cl.
typedef struct {
    Surface first, second;
    uint sign_bit;
    bool has_second;
} BlockOperand;

static inline Surface quadrant(__global const float *data, uint rows, uint cols, uint block) {
    const size_t offset = (size_t)(block / 2) * rows * (2 * cols) + (block % 2) * cols;
    const uint prefix = offset % 16;
    return (Surface){(__global void *)(data + offset - prefix), (cols + prefix) * 4u,
                     rows, 2 * cols * 4u, prefix};
}

static inline BlockOperand operand(__global const float *data, uint rows, uint cols, uchar4 form) {
    const bool has_second = form.y < 4;
    const Surface first = quadrant(data, rows, cols, form.x);
    const Surface second = has_second ? quadrant(data, rows, cols, form.y) : first;
    return (BlockOperand){first, second, form.z ? 0x80000000u : 0u, has_second};
}

#if HYBRID_INPUT
static inline BlockOperand hybrid_operand(__global const float *data, __global const float *packed,
                                          ulong stride, uint rows, uint cols, uchar4 form) {
    const Surface base = form.w < 5 ? make_surface(packed + form.w * stride, cols, rows, 1, 0) :
                                      quadrant(data, rows, cols, form.x);
    return (BlockOperand){base, base, 0, false};
}
#endif

static inline void fused_load(BlockOperand a, BlockOperand b, uint row, uint col, uint base,
                              OperandTile *data) {
#pragma unroll
    for (uint q = 0; q < A_CHUNKS; ++q) {
        const uint x = base + q * 16;
        const Surface aa = a.first;
        LOAD_A(aa.base, aa.width, aa.height, aa.pitch, (int2)(x + aa.prefix, row), data->lhs[q]);
        if (a.has_second) {
            uint extra[MR];
            const Surface next = a.second;
            LOAD_A(next.base, next.width, next.height, next.pitch, (int2)(x + next.prefix, row), extra);
#pragma unroll
            for (uint i = 0; i < MR; ++i)
                data->lhs[q][i] = as_uint(as_float(data->lhs[q][i]) + as_float(extra[i] ^ a.sign_bit));
        }
    }
#pragma unroll
    for (uint j = 0; j < NR; ++j) {
        const uint x = col + 16 * j;
        const Surface bb = b.first;
        LOAD_B(bb.base, bb.width, bb.height, bb.pitch, (int2)(x + bb.prefix, base), data->rhs[j]);
        if (b.has_second) {
            uint extra[TILE];
            const Surface next = b.second;
            LOAD_B(next.base, next.width, next.height, next.pitch, (int2)(x + next.prefix, base), extra);
#pragma unroll
            for (uint k = 0; k < TILE; ++k)
                data->rhs[j][k] = as_uint(as_float(data->rhs[j][k]) + as_float(extra[k] ^ b.sign_bit));
        }
    }
}

#if PREFETCH_DISTANCE > 0
static inline void fused_prefetch(BlockOperand a, BlockOperand b, uint row, uint col, uint base) {
#pragma unroll
    for (uint q = 0; q < A_CHUNKS; ++q) {
        const uint x = base + q * 16;
        const Surface aa = a.first, next = a.second;
        PREFETCH_A(aa.base, aa.width, aa.height, aa.pitch, (int2)(x + aa.prefix, row));
        if (a.has_second)
            PREFETCH_A(next.base, next.width, next.height, next.pitch, (int2)(x + next.prefix, row));
    }
#pragma unroll
    for (uint j = 0; j < NR; ++j) {
        const uint x = col + 16 * j;
        const Surface bb = b.first, next = b.second;
        PREFETCH_B(bb.base, bb.width, bb.height, bb.pitch, (int2)(x + bb.prefix, base));
        if (b.has_second)
            PREFETCH_B(next.base, next.width, next.height, next.pitch, (int2)(x + next.prefix, base));
    }
}
#endif

#if LOCAL_OUTPUT
#define PRODUCT_SUBGROUPS 7
#else
#define PRODUCT_SUBGROUPS 1
#endif

__attribute__((reqd_work_group_size(16, GROUP_Y * PRODUCT_SUBGROUPS, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_strassen_fused(__global const float *restrict a,
                                  __global const float *restrict b,
                                  __global float *restrict c
#if HYBRID_INPUT && LOCAL_OUTPUT
                                  , __global const float *restrict packed
#endif
) {
    const uint local_subgroup = get_sub_group_id();
    const uint row_group = local_subgroup / PRODUCT_SUBGROUPS;
#if LOCAL_OUTPUT
    const uint product = local_subgroup % 7;
#else
    const uint product = get_group_id(2);
#endif
    const uint row = ((uint)get_group_id(1) * GROUP_Y + row_group) * MR;
    const uint col = (uint)get_group_id(0) * (16 * NR);
#if HYBRID_INPUT
#if !LOCAL_OUTPUT
    __global const float *packed = c;
    c += 5 * ((size_t)INPUT_STRIDE_A + (size_t)INPUT_STRIDE_B);
#endif
    const BlockOperand aa = hybrid_operand(a, packed, INPUT_STRIDE_A, DIM_N, DIM_M, left_forms[product]);
    const BlockOperand bb = hybrid_operand(b, packed + 5 * (size_t)INPUT_STRIDE_A, INPUT_STRIDE_B,
                                          DIM_M, DIM_P, right_forms[product]);
#else
    const BlockOperand aa = operand(a, DIM_N, DIM_M, left_forms[product]);
    const BlockOperand bb = operand(b, DIM_M, DIM_P, right_forms[product]);
#endif
    float result[MR][NR] = {{0.0f}};

#if DOUBLE_BUFFER
    OperandTile even, odd;
    fused_load(aa, bb, row, col, 0, &even);
    for (uint base = 0; base + TILE < DIM_M; base += 2 * TILE) {
        fused_load(aa, bb, row, col, base + TILE, &odd);
        accumulate(&even, result);
        if (base + 2 * TILE < DIM_M) fused_load(aa, bb, row, col, base + 2 * TILE, &even);
        accumulate(&odd, result);
    }
#if ((DIM_M + TILE - 1) / TILE) % 2 != 0
    accumulate(&even, result);
#endif
#else
    for (uint base = 0; base < DIM_M; base += TILE) {
#if PREFETCH_DISTANCE > 0
        if (base + PREFETCH_DISTANCE * TILE < DIM_M)
            fused_prefetch(aa, bb, row, col, base + PREFETCH_DISTANCE * TILE);
#endif
        OperandTile current;
        fused_load(aa, bb, row, col, base, &current);
        accumulate(&current, result);
    }
#endif

#if LOCAL_OUTPUT
    __local float tiles[7][GROUP_Y * MR][16 * NR];
    const uint lane = get_sub_group_local_id();
#pragma unroll
    for (uint i = 0; i < MR; ++i) {
#pragma unroll
        for (uint j = 0; j < NR; ++j)
            tiles[product][row_group * MR + i][16 * j + lane] = result[i][j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint i = local_subgroup * 16 + lane; i < GROUP_Y * MR * 16 * NR;
         i += GROUP_Y * PRODUCT_SUBGROUPS * 16) {
        const uint ty = i / (16 * NR), tx = i % (16 * NR);
        const uint y = (uint)get_group_id(1) * GROUP_Y * MR + ty, x = col + tx;
        if (y < DIM_N && x < DIM_P) {
            float in[7], out[4];
#pragma unroll
            for (uint p = 0; p < 7; ++p) in[p] = tiles[p][ty][tx];
            form_c(in, out);
            const size_t top = (size_t)y * (2 * DIM_P) + x;
            const size_t bottom = top + (size_t)DIM_N * (2 * DIM_P);
            c[top] = out[0];
            c[top + DIM_P] = out[1];
            c[bottom] = out[2];
            c[bottom + DIM_P] = out[3];
        }
    }
#else
    const Surface cc = make_surface(c + product * (size_t)OUTPUT_STRIDE, DIM_P, DIM_N, 1, 0);
#pragma unroll
    for (uint j = 0; j < NR; ++j) {
#pragma unroll
        for (uint i = 0; i < MR; i += STORE_ROWS) {
            uint rows[STORE_ROWS];
#pragma unroll
            for (uint r = 0; r < STORE_ROWS; ++r) rows[r] = as_uint(result[i + r][j]);
            STORE_C(cc.base, cc.width, cc.height, cc.pitch, (int2)(col + 16 * j, row + i), rows);
        }
    }
#endif
}
