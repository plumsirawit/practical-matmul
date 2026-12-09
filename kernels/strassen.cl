// Product layout (A operand, B operand):
// P1=(A11+A22)(B11+B22), P2=(A21+A22)B11, P3=A11(B12-B22),
// P4=A22(B21-B11), P5=(A11+A12)B22, P6=(A21-A11)(B11+B12),
// P7=(A12-A22)(B21+B22).
static inline void pack_range(__global const float *a, __global const float *b,
                              __global float *scratch, ulong stride,
                              uint first, uint count) {
    const size_t col = get_global_id(0);
    const size_t row = get_global_id(1);
    if (row >= HALF_ORDER || col >= HALF_ORDER) return;
    const size_t block = row * HALF_ORDER + col;
    const size_t top = row * (size_t)MATRIX_ORDER + col;
    const size_t bottom = top + HALF_ORDER * (size_t)MATRIX_ORDER;
    const float a11 = a[top], a12 = a[top + HALF_ORDER];
    const float a21 = a[bottom], a22 = a[bottom + HALF_ORDER];
    const float b11 = b[top], b12 = b[top + HALF_ORDER];
    const float b21 = b[bottom], b22 = b[bottom + HALF_ORDER];
    const float left[7] = {a11 + a22, a21 + a22, a11, a22, a11 + a12, a21 - a11, a12 - a22};
    const float right[7] = {b11 + b22, b11, b12 - b22, b21 - b11, b22, b11 + b12, b21 + b22};
#pragma unroll
    for (uint i = 0; i < count; ++i) {
        scratch[i * stride + block] = left[first + i];
        scratch[(BATCH_PRODUCTS + i) * stride + block] = right[first + i];
    }
}

__kernel void strassen_pack_first(__global const float *a, __global const float *b,
                                  __global float *scratch, ulong stride) {
    pack_range(a, b, scratch, stride, 0, BATCH_PRODUCTS);
}

#if BATCH_PRODUCTS < 7
__kernel void strassen_pack_last(__global const float *a, __global const float *b,
                                 __global float *scratch, ulong stride) {
    pack_range(a, b, scratch, stride, BATCH_PRODUCTS, 7 - BATCH_PRODUCTS);
}
#endif

__kernel void strassen_recombine(__global const float *products, __global float *out, ulong stride) {
    const size_t col = get_global_id(0);
    const size_t row = get_global_id(1);
    if (row >= HALF_ORDER || col >= HALF_ORDER) return;
    const size_t i = row * HALF_ORDER + col;
    const size_t top = row * (size_t)MATRIX_ORDER + col;
    const size_t bottom = top + HALF_ORDER * (size_t)MATRIX_ORDER;
    const float p1 = products[i], p2 = products[stride + i], p3 = products[2 * stride + i];
    const float p4 = products[3 * stride + i], p5 = products[4 * stride + i];
    const float p6 = products[5 * stride + i], p7 = products[6 * stride + i];
    out[top] = ((p1 + p4) - p5) + p7;
    out[top + HALF_ORDER] = p3 + p5;
    out[bottom] = p2 + p4;
    out[bottom + HALF_ORDER] = ((p1 - p2) + p3) + p6;
}
