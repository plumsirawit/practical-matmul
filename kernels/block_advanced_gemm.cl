#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#ifndef cl_intel_subgroup_2d_block_io
#error Intel subgroup 2D block I/O is required
#endif

#if DIM_M % 4 == 0
#define A_STEP 1
#else
#define A_STEP 4
#endif
#if DIM_P % 4 == 0
#define B_STEP 1
#else
#define B_STEP 4
#endif

#if MR == 4
#define LOAD_A intel_sub_group_2d_block_read_32b_4r16x1c
#define PREFETCH_A intel_sub_group_2d_block_prefetch_32b_4r16x1c
#define STORE_C intel_sub_group_2d_block_write_32b_4r16x1c
#define STORE_ROWS 4
#elif MR == 8
#define LOAD_A intel_sub_group_2d_block_read_32b_8r16x1c
#define PREFETCH_A intel_sub_group_2d_block_prefetch_32b_8r16x1c
#define STORE_C intel_sub_group_2d_block_write_32b_8r16x1c
#define STORE_ROWS 8
#else
#define LOAD_A intel_sub_group_2d_block_read_32b_16r16x1c
#define PREFETCH_A intel_sub_group_2d_block_prefetch_32b_16r16x1c
#define STORE_C intel_sub_group_2d_block_write_32b_8r16x1c
#define STORE_ROWS 8
#endif

#if TILE == 8
#define LOAD_B intel_sub_group_2d_block_read_32b_8r16x1c
#define LOAD_B_STRIDED intel_sub_group_2d_block_read_32b_2r16x1c
#define PREFETCH_B intel_sub_group_2d_block_prefetch_32b_8r16x1c
#define PREFETCH_B_STRIDED intel_sub_group_2d_block_prefetch_32b_2r16x1c
#elif TILE == 16
#define LOAD_B intel_sub_group_2d_block_read_32b_16r16x1c
#define LOAD_B_STRIDED intel_sub_group_2d_block_read_32b_4r16x1c
#define PREFETCH_B intel_sub_group_2d_block_prefetch_32b_16r16x1c
#define PREFETCH_B_STRIDED intel_sub_group_2d_block_prefetch_32b_4r16x1c
#else
#define LOAD_B intel_sub_group_2d_block_read_32b_32r16x1c
#define LOAD_B_STRIDED intel_sub_group_2d_block_read_32b_8r16x1c
#define PREFETCH_B intel_sub_group_2d_block_prefetch_32b_32r16x1c
#define PREFETCH_B_STRIDED intel_sub_group_2d_block_prefetch_32b_8r16x1c
#endif

#define A_CHUNKS ((TILE + 15) / 16)

typedef struct {
    __global void *base;
    int width;
    int height;
    int pitch;
    int prefix;
} Surface;

// Interleave physical rows when necessary so the hardware row pitch is
// 16-byte aligned. The X prefix preserves the start of the logical row.
static inline Surface make_surface(__global const float *base, uint width, uint height,
                                   uint step, uint residue) {
    const size_t offset = (size_t)residue * width;
    const uint prefix = offset % 16;
    return (Surface){(__global void *)(base + offset - prefix),
                     (width + prefix) * 4u, (height + step - 1 - residue) / step,
                     width * step * 4u, prefix};
}

typedef struct {
    uint lhs[A_CHUNKS][MR];
    uint rhs[NR][TILE];
} OperandTile;

static inline void load_tile(Surface a, const Surface b[B_STEP],
                             uint row, uint col, uint base, OperandTile *data) {
#pragma unroll
    for (uint q = 0; q < A_CHUNKS; ++q)
        LOAD_A(a.base, a.width, a.height, a.pitch, (int2)(base + q * 16 + a.prefix, row), data->lhs[q]);
#pragma unroll
    for (uint j = 0; j < NR; ++j) {
#if B_STEP == 1
        const Surface view = b[0];
        LOAD_B(view.base, view.width, view.height, view.pitch,
               (int2)(col + 16 * j, base), data->rhs[j]);
#else
#pragma unroll
        for (uint r = 0; r < B_STEP; ++r) {
            const Surface view = b[r];
            uint rows[TILE / B_STEP];
            LOAD_B_STRIDED(view.base, view.width, view.height, view.pitch,
                           (int2)(col + 16 * j + view.prefix, base / B_STEP), rows);
#pragma unroll
            for (uint k = 0; k < TILE / B_STEP; ++k) data->rhs[j][k * B_STEP + r] = rows[k];
        }
#endif
    }
}

#if PREFETCH_DISTANCE > 0
static inline void prefetch_tile(Surface a, const Surface b[B_STEP], uint row, uint col, uint base) {
#pragma unroll
    for (uint q = 0; q < A_CHUNKS; ++q)
        PREFETCH_A(a.base, a.width, a.height, a.pitch, (int2)(base + q * 16 + a.prefix, row));
#pragma unroll
    for (uint j = 0; j < NR; ++j) {
#if B_STEP == 1
        const Surface view = b[0];
        PREFETCH_B(view.base, view.width, view.height, view.pitch, (int2)(col + 16 * j, base));
#else
#pragma unroll
        for (uint r = 0; r < B_STEP; ++r) {
            const Surface view = b[r];
            PREFETCH_B_STRIDED(view.base, view.width, view.height, view.pitch,
                               (int2)(col + 16 * j + view.prefix, base / B_STEP));
        }
#endif
    }
}
#endif

static inline void accumulate(const OperandTile *data, float result[MR][NR]) {
#pragma unroll
    for (uint k = 0; k < TILE; ++k) {
#pragma unroll
        for (uint i = 0; i < MR; ++i) {
            const float a = as_float(intel_sub_group_shuffle(data->lhs[k / 16][i], k % 16));
#pragma unroll
            for (uint j = 0; j < NR; ++j) result[i][j] = fma(a, as_float(data->rhs[j][k]), result[i][j]);
        }
    }
}

__attribute__((reqd_work_group_size(16, GROUP_Y, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_block_advanced(__global const float *restrict a,
                                  __global const float *restrict b,
                                  __global float *restrict c) {
    const uint subgroup = (uint)get_group_id(1) * GROUP_Y + get_sub_group_id();
    const uint residue = subgroup % A_STEP;
    const uint row = (subgroup / A_STEP) * MR;
    const uint col = (uint)get_group_id(0) * (16 * NR);
    const Surface aa = make_surface(a, DIM_M, DIM_N, A_STEP, residue);
    Surface bb[B_STEP];
#pragma unroll
    for (uint r = 0; r < B_STEP; ++r) bb[r] = make_surface(b, DIM_P, DIM_M, B_STEP, r);
    float result[MR][NR] = {{0.0f}};

#if DOUBLE_BUFFER
    OperandTile even, odd;
    load_tile(aa, bb, row, col, 0, &even);
    for (uint base = 0; base + TILE < DIM_M; base += 2 * TILE) {
        load_tile(aa, bb, row, col, base + TILE, &odd);
        accumulate(&even, result);
        if (base + 2 * TILE < DIM_M) load_tile(aa, bb, row, col, base + 2 * TILE, &even);
        accumulate(&odd, result);
    }
#if ((DIM_M + TILE - 1) / TILE) % 2 != 0
    accumulate(&even, result);
#endif
#else
    for (uint base = 0; base < DIM_M; base += TILE) {
#if PREFETCH_DISTANCE > 0
        if (base + PREFETCH_DISTANCE * TILE < DIM_M)
            prefetch_tile(aa, bb, row, col, base + PREFETCH_DISTANCE * TILE);
#endif
        OperandTile current;
        load_tile(aa, bb, row, col, base, &current);
        accumulate(&current, result);
    }
#endif

#if A_STEP == 4 || DIM_P % 4 == 0
    const Surface cc = make_surface(c, DIM_P, DIM_N, A_STEP, residue);
#pragma unroll
    for (uint j = 0; j < NR; ++j) {
#pragma unroll
        for (uint i = 0; i < MR; i += STORE_ROWS) {
            uint rows[STORE_ROWS];
#pragma unroll
            for (uint r = 0; r < STORE_ROWS; ++r) rows[r] = as_uint(result[i + r][j]);
            STORE_C(cc.base, cc.width, cc.height, cc.pitch,
                    (int2)(col + 16 * j + cc.prefix, row + i), rows);
        }
    }
#else
    const uint lane = get_sub_group_local_id();
#pragma unroll
    for (uint i = 0; i < MR; ++i) {
        const uint r = row + i;
#pragma unroll
        for (uint j = 0; j < NR; ++j) {
            const uint x = col + 16 * j + lane;
            if (r < DIM_N && x < DIM_P) c[(size_t)r * DIM_P + x] = result[i][j];
        }
    }
#endif
}
