#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#ifndef cl_intel_subgroup_2d_block_io
#error Intel subgroup 2D block I/O is required
#endif

// A non-aligned row pitch is viewed as four aligned surfaces, one per
// row index modulo four. Moving each base down to 64-byte alignment
// adds a prefix to its X coordinate without copying any matrix data.
#if DIM_M % 4 == 0
#define A_STEP 1
#else
#define A_STEP 4
#endif

#if defined(BLOCK_STORE) && (A_STEP == 4 || DIM_P % 4 == 0)
#define USE_BLOCK_STORE 1
#if MR == 4
#define STORE_C intel_sub_group_2d_block_write_32b_4r16x1c
#define STORE_ROWS 4
#else
#define STORE_C intel_sub_group_2d_block_write_32b_8r16x1c
#define STORE_ROWS 8
#endif
#endif

#if MR == 4
#define LOAD_A intel_sub_group_2d_block_read_32b_4r16x1c
#elif MR == 8
#define LOAD_A intel_sub_group_2d_block_read_32b_8r16x1c
#else
#define LOAD_A intel_sub_group_2d_block_read_32b_16r16x1c
#endif

#if TILE == 8
#define LOAD_B intel_sub_group_2d_block_read_32b_8r16x1c
#define LOAD_B_STRIDED intel_sub_group_2d_block_read_32b_2r16x1c
#else
#define LOAD_B intel_sub_group_2d_block_read_32b_16r16x1c
#define LOAD_B_STRIDED intel_sub_group_2d_block_read_32b_4r16x1c
#endif

__attribute__((reqd_work_group_size(16, GROUP_Y, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_block_io(__global const float *restrict a,
                            __global const float *restrict b,
                            __global float *restrict c) {
    const uint subgroup = (uint)get_group_id(1) * GROUP_Y + get_sub_group_id();
    const uint a_residue = subgroup % A_STEP;
    const uint a_prefix = (a_residue * DIM_M) % 16;
    const uint row_base = (subgroup / A_STEP) * (MR * A_STEP) + a_residue;
    const uint col_base = (uint)get_group_id(0) * (16 * NR);
    __global void *a_view = (__global void *)(a + a_residue * DIM_M - a_prefix);
    const uint a_height = (DIM_N + A_STEP - 1 - a_residue) / A_STEP;
    const uint a_width = (DIM_M + a_prefix) * sizeof(float);
    const uint a_pitch = A_STEP * DIM_M * sizeof(float);
    float accum[MR][NR] = {{0.0f}};

    for (uint base = 0; base < DIM_M; base += TILE) {
        uint lhs[MR];
        uint rhs[NR][TILE];
        LOAD_A(a_view, a_width, a_height, a_pitch, (int2)(base + a_prefix, row_base / A_STEP), lhs);
#pragma unroll
        for (uint j = 0; j < NR; ++j) {
#if DIM_P % 4 == 0
            LOAD_B((__global void *)b, DIM_P * sizeof(float), DIM_M, DIM_P * sizeof(float),
                   (int2)(col_base + 16 * j, base), rhs[j]);
#else
#pragma unroll
            for (uint residue = 0; residue < 4; ++residue) {
                const uint prefix = (residue * DIM_P) % 16;
                __global void *view = (__global void *)(b + residue * DIM_P - prefix);
                uint rows[TILE / 4];
                LOAD_B_STRIDED(view, (DIM_P + prefix) * sizeof(float), (DIM_M + 3 - residue) / 4,
                               4 * DIM_P * sizeof(float), (int2)(col_base + 16 * j + prefix, base / 4), rows);
#pragma unroll
                for (uint i = 0; i < TILE / 4; ++i) rhs[j][i * 4 + residue] = rows[i];
            }
#endif
        }
#pragma unroll
        for (uint k = 0; k < TILE; ++k) {
#pragma unroll
            for (uint i = 0; i < MR; ++i) {
                const float value = as_float(intel_sub_group_shuffle(lhs[i], k));
#pragma unroll
                for (uint j = 0; j < NR; ++j) accum[i][j] = fma(value, as_float(rhs[j][k]), accum[i][j]);
            }
        }
    }
#ifdef USE_BLOCK_STORE
    const uint c_prefix = (a_residue * DIM_P) % 16;
    __global void *c_view = (__global void *)(c + a_residue * DIM_P - c_prefix);
    const uint c_width = (DIM_P + c_prefix) * sizeof(float);
    const uint c_pitch = A_STEP * DIM_P * sizeof(float);
#pragma unroll
    for (uint j = 0; j < NR; ++j) {
#pragma unroll
        for (uint i = 0; i < MR; i += STORE_ROWS) {
            uint rows[STORE_ROWS];
#pragma unroll
            for (uint r = 0; r < STORE_ROWS; ++r) rows[r] = as_uint(accum[i + r][j]);
            STORE_C(c_view, c_width, a_height, c_pitch,
                    (int2)(col_base + 16 * j + c_prefix, row_base / A_STEP + i), rows);
        }
    }
#else
#pragma unroll
    for (uint i = 0; i < MR; ++i) {
        const uint row = row_base + i * A_STEP;
#pragma unroll
        for (uint j = 0; j < NR; ++j) {
            const uint col = col_base + j * 16 + get_sub_group_local_id();
            if (row < DIM_N && col < DIM_P) c[(size_t)row * DIM_P + col] = accum[i][j];
        }
    }
#endif
}
