#ifndef cl_intel_subgroup_matrix_multiply_accumulate
#error Intel subgroup matrix multiply-accumulate is required
#endif

#if PLANES == 2
#define XMX_MAD intel_sub_group_f16_f16_matrix_mad_k16
#else
#define XMX_MAD intel_sub_group_bf16_bf16_matrix_mad_k16
#endif
#define XMX_ROWS (MR / 8)

static inline int8 read_b(__global const uint *b, uint k, uint col) {
    uint data[8];
    intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)b, 4 * PACK_P, PACK_M / 2,
        4 * PITCH_B, (int2)(col, k / 2), data);
    return as_int8(vload8(0, data));
}

__attribute__((reqd_work_group_size(16, GROUP_Y, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_xmx_packed(__global const uint *restrict a,
                              __global const uint *restrict b,
                              __global float *restrict c) {
    const uint row = ((uint)get_group_id(1) * GROUP_Y + get_sub_group_id()) * MR;
    const uint col = (uint)get_group_id(0) * 16 * NR;
    if (row >= FULL_N || col >= FULL_P) return;
    float8 high[XMX_ROWS][NR] = {0};
    float8 correction[XMX_ROWS][NR] = {0};
    for (uint k = 0; k < PACK_M; k += 16) {
        short8 lhs[PLANES][XMX_ROWS];
        int8 rhs[PLANES][NR];
#pragma unroll
        for (uint plane = 0; plane < PLANES; ++plane) {
            const __global uint *local_a = a + plane * (size_t)PLANE_A + (size_t)(k / 16) * (8 * PACK_N);
            const __global uint *local_b = b + plane * (size_t)PLANE_B;
#if PREFETCH_DISTANCE > 0
            const uint next = k + 16 * PREFETCH_DISTANCE;
            if (next < PACK_M) {
#pragma unroll
                for (uint j = 0; j < NR; ++j)
                    intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)local_b, 4 * PACK_P,
                        PACK_M / 2, 4 * PITCH_B, (int2)(col + 16 * j, next / 2));
            }
#endif
#pragma unroll
            for (uint i = 0; i < XMX_ROWS; ++i)
                lhs[plane][i] = as_short8(intel_sub_group_block_read4(local_a + (row + 8 * i) * 8));
#pragma unroll
            for (uint j = 0; j < NR; ++j)
                rhs[plane][j] = read_b(local_b, k, col + 16 * j);
        }
#pragma unroll
        for (uint i = 0; i < XMX_ROWS; ++i) {
#pragma unroll
            for (uint j = 0; j < NR; ++j) {
                high[i][j] = XMX_MAD(lhs[0][i], rhs[0][j], high[i][j]);
                float8 tail = correction[i][j];
#if PLANES == 3
                tail = XMX_MAD(lhs[0][i], rhs[2][j], tail);
                tail = XMX_MAD(lhs[1][i], rhs[1][j], tail);
                tail = XMX_MAD(lhs[2][i], rhs[0][j], tail);
#endif
                tail = XMX_MAD(lhs[0][i], rhs[1][j], tail);
                correction[i][j] = XMX_MAD(lhs[1][i], rhs[0][j], tail);
            }
        }
    }
#pragma unroll
    for (uint i = 0; i < XMX_ROWS; ++i) {
#pragma unroll
        for (uint j = 0; j < NR; ++j) {
#if PLANES == 2
            const float8 value = fma(correction[i][j], (float8)(0x1p-12f), high[i][j]);
#else
            const float8 value = high[i][j] + correction[i][j];
#endif
            const uint y = row + 8 * i, x = col + 16 * j;
#if FULL_P % 4 == 0
            uint data[8];
            vstore8(as_uint8(value), 0, data);
            intel_sub_group_2d_block_write_32b_8r16x1c(c, 4 * FULL_P, FULL_N,
                4 * FULL_P, (int2)(x, y), data);
#else
            const uint lane = get_sub_group_local_id();
#pragma unroll
            for (uint r = 0; r < 8; ++r)
                if (x + lane < FULL_P && y + r < FULL_N)
                    c[(size_t)(y + r) * FULL_P + x + lane] = value[r];
#endif
        }
    }
}
