#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#ifndef cl_intel_subgroup_matrix_multiply_accumulate
#error Intel subgroup matrix multiply-accumulate is required
#endif

// One 8-by-16-by-16 matrix multiply with FP16 sources and FP32 accumulation.
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xmx_probe(__global const ushort *a, __global const ushort *b,
                        __global float *c) {
    const uint lane = get_sub_group_local_id();
    short8 a_rows;
    int8 b_column;
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
        a_rows[i] = as_short(a[i * 16 + lane]);
        const uint word = (uint)b[(2 * i) * 16 + lane] | ((uint)b[(2 * i + 1) * 16 + lane] << 16);
        b_column[i] = as_int(word);
    }
    const float8 result = intel_sub_group_f16_f16_matrix_mad_k16(a_rows, b_column, (float8)(0.0f));
#pragma unroll
    for (uint i = 0; i < 8; ++i) c[i * 16 + lane] = result[i];
}
