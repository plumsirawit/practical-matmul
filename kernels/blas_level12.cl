#pragma OPENCL EXTENSION cl_intel_subgroups : enable

static inline float4 load_four(__global const float *x, ulong i, ulong n, ulong stride) {
    if (stride == 1 && n - i >= 4) return vload4(0, x + i);
    float4 value = 0.0f;
    for (uint j = 0; j < min(4ul, n - i); ++j) value[j] = x[(i + j) * stride];
    return value;
}

__kernel void saxpby(__global const float *x, __global const float *y, __global float *out,
                      ulong n, ulong incx, ulong incy, float alpha, float beta) {
    const ulong i = (ulong)get_global_id(0) * 4;
    if (i >= n) return;
    const float4 a = alpha == 0.0f ? 0.0f : alpha * load_four(x, i, n, incx);
    const float4 value = beta == 0.0f ? a : fma((float4)beta, load_four(y, i, n, incy), a);
    if (n - i >= 4) vstore4(value, 0, out + i);
    else for (uint j = 0; j < n - i; ++j) out[i + j] = value[j];
}

static inline float4 subgroup_sum(float4 value) {
    for (uint step = 8; step > 0; step /= 2) value += intel_sub_group_shuffle_xor(value, step);
    return value;
}

static inline float4 workgroup_sum(float4 value, __local float4 *partial) {
    const uint lane = get_sub_group_local_id(), group = get_sub_group_id();
    value = subgroup_sum(value);
    if (lane == 0) partial[group] = value;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (group == 0) value = subgroup_sum(lane < get_num_sub_groups() ? partial[lane] : (float4)0.0f);
    return value;
}

static inline float reduce_result(float4 value, uint operation) {
    if (operation != 2 || isnan(value.x)) return value.x;
    // Reconstruct the norm of three disjoint exponent ranges.
    return hypot(hypot(sqrt(value.x), sqrt(value.y) * 0x1p80f), sqrt(value.z) * 0x1p-96f);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void reduce_vectors(__global const float *x, __global const float *y,
                              __global float4 *partial, __global float *out,
                              ulong n, ulong incx, ulong incy, uint operation) {
    const ulong stride = (ulong)get_global_size(0) * 4;
    float4 sum = 0.0f;
    __local float4 lanes[16];
    for (ulong i = (ulong)get_global_id(0) * 4; i < n; i += stride) {
        const float4 value = load_four(x, i, n, incx);
        if (operation == 0) {
            sum = fma(value, load_four(y, i, n, incy), sum);
        } else if (operation == 1) {
            sum += fabs(value);
        } else {
            const float4 absolute = fabs(value);
            const int4 large = isgreater(absolute, (float4)0x1p40f);
            const int4 small = isless(absolute, (float4)0x1p-60f);
            const float4 middle = select(absolute, (float4)0.0f, large | small);
            const float4 high = select((float4)0.0f, absolute, large) * 0x1p-80f;
            const float4 low = select((float4)0.0f, absolute, small) * 0x1p96f;
            sum += (float4)(dot(middle, middle), dot(high, high), dot(low, low), 0.0f);
        }
    }
    if (operation != 2) sum = (float4)(sum.x + sum.y + sum.z + sum.w, 0, 0, 0);
    sum = workgroup_sum(sum, lanes);
    if (get_local_id(0) == 0) {
        if (get_num_groups(0) == 1) out[0] = reduce_result(sum, operation);
        else partial[get_group_id(0)] = sum;
    }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void reduce_vector_partials(__global const float4 *partial, __global float *out,
                                     uint groups, uint operation) {
    __local float4 lanes[16];
    float4 sum = 0.0f;
    for (uint i = get_local_id(0); i < groups; i += get_local_size(0)) sum += partial[i];
    sum = workgroup_sum(sum, lanes);
    if (get_local_id(0) == 0) out[0] = reduce_result(sum, operation);
}

static inline float gemv_finish(float sum, uint row, __global const float *y,
                                ulong incy, float alpha, float beta) {
    const float product = alpha == 0.0f ? 0.0f : alpha * sum;
    return beta == 0.0f ? product : fma(beta, y[(ulong)row * incy], product);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void sgemv_rows(__global const float *a, __global const float *x, __global const float *y,
                         __global float *out, uint rows, uint columns,
                         ulong ar, ulong ac, ulong incx, ulong incy,
                         float alpha, float beta, uint matrix, uint unit) {
    const uint lane = get_sub_group_local_id();
    const ulong row = (ulong)get_group_id(0) * get_num_sub_groups() + get_sub_group_id();
    if (row >= rows) return;
    float sum = 0.0f;
    if (alpha != 0.0f) {
        if (matrix == 0) {
            if (ac == 1 && incx == 1) {
                float4 totals = 0.0f;
                const __global float *weights = a + row * ar;
                for (ulong i = (ulong)lane * 4; i < columns; i += 16 * 4)
                    totals = fma(load_four(weights, i, columns, 1), load_four(x, i, columns, 1), totals);
                sum = totals.x + totals.y + totals.z + totals.w;
            } else {
                for (ulong i = lane; i < columns; i += 16) sum = fma(a[row * ar + i * ac], x[i * incx], sum);
            }
        } else {
            const bool lower = matrix == 1 || matrix == 3;
            const bool triangular = matrix >= 3;
            const ulong begin = triangular && !lower ? row : 0;
            const ulong end = triangular && lower ? row + 1 : columns;
            for (ulong i = begin + lane; i < end; i += 16) {
                const bool stored = triangular || (lower ? row >= i : row <= i);
                const float w = unit && row == i ? 1.0f : a[stored ? row * ar + i * ac : i * ar + row * ac];
                sum = fma(w, x[i * incx], sum);
            }
        }
        for (uint step = 8; step > 0; step /= 2) sum += intel_sub_group_shuffle_xor(sum, step);
    }
    if (lane == 0) out[row] = gemv_finish(sum, row, y, incy, alpha, beta);
}

__kernel void sgemv_columns(__global const float *a, __global const float *x, __global const float *y,
                            __global float *out, uint rows, uint columns,
                            ulong ac, ulong incx, ulong incy, float alpha, float beta) {
    const uint row = get_global_id(0);
    if (row >= rows) return;
    float sum = 0.0f;
    if (alpha != 0.0f) {
        for (ulong i = 0; i < columns; ++i) sum = fma(a[row + i * ac], x[i * incx], sum);
    }
    out[row] = gemv_finish(sum, row, y, incy, alpha, beta);
}

__kernel void sgemv_column_partials(__global const float *a, __global const float *x, __global float *work,
                                     uint rows, uint columns, ulong ac, ulong incx, uint chunk) {
    const ulong row = get_global_id(0);
    if (row >= rows) return;
    const ulong first = (ulong)get_group_id(1) * chunk;
    const ulong last = min(first + chunk, (ulong)columns);
    float sum = 0.0f;
    for (ulong i = first; i < last; ++i) sum = fma(a[row + i * ac], x[i * incx], sum);
    work[(ulong)get_group_id(1) * rows + row] = sum;
}

__kernel void sgemv_column_finish(__global const float *work, __global const float *y, __global float *out,
                                   uint rows, uint splits, ulong incy, float alpha, float beta) {
    const ulong row = get_global_id(0);
    if (row >= rows) return;
    float sum = 0.0f;
    for (uint split = 0; split < splits; ++split) sum += work[(ulong)split * rows + row];
    out[row] = gemv_finish(sum, row, y, incy, alpha, beta);
}

__kernel void sger_out(__global const float *x, __global const float *y, __global const float *a,
                       __global float *out, uint columns,
                       ulong incx, ulong incy, ulong ar, ulong ac, float alpha, float beta) {
    const ulong row = get_group_id(1), col = (ulong)get_global_id(0) * 4;
    if (col >= columns) return;
    const float4 addend = beta == 0.0f ? 0.0f : beta * load_four(a + row * ar, col, columns, ac);
    const float4 value = alpha == 0.0f ? addend :
        fma((float4)(alpha * x[row * incx]), load_four(y, col, columns, incy), addend);
    __global float *dst = out + row * columns + col;
    if (columns - col >= 4) vstore4(value, 0, dst);
    else for (uint i = 0; i < columns - col; ++i) dst[i] = value[i];
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void strsv_local(__global const float *a, __global const float *rhs, __global float *out,
                          uint n, ulong ar, ulong ac, ulong stride, uint upper, uint unit) {
    __local float solution[512];
    __local float4 partial[16];
    const uint thread = get_local_id(0), threads = get_local_size(0);
    if (ar == 1 && ac != 1) {
        // Eliminate a column at a time to keep contiguous matrix loads.
        for (uint i = thread; i < n; i += threads) solution[i] = rhs[i * stride];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint step = 0; step < n; ++step) {
            const uint pivot = upper ? n - 1 - step : step;
            if (thread == 0 && !unit) solution[pivot] /= a[pivot + pivot * ac];
            barrier(CLK_LOCAL_MEM_FENCE);
            const float x = solution[pivot];
            const uint begin = upper ? 0 : pivot + 1, end = upper ? pivot : n;
            for (uint i = begin + thread; i < end; i += threads)
                solution[i] = fma(-a[i + pivot * ac], x, solution[i]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    } else {
        for (uint step = 0; step < n; ++step) {
            const uint row = upper ? n - 1 - step : step;
            const uint begin = upper ? row + 1 : 0, end = upper ? n : row;
            float sum = 0.0f;
            for (uint k = begin + thread; k < end; k += threads)
                sum = fma(a[row * ar + k * ac], solution[k], sum);
            const float accumulation = workgroup_sum((float4)(sum, 0, 0, 0), partial).x;
            if (thread == 0) {
                const float difference = rhs[row * stride] - accumulation;
                solution[row] = unit ? difference : difference / a[row * ar + row * ac];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    for (uint i = thread; i < n; i += threads) out[i] = solution[i];
}
