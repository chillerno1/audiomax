#ifndef AM_KERNEL_ABI_H
#define AM_KERNEL_ABI_H

// Row-major A[M,K], B[N,K], C[M,N]. Buffer slots: A, B, C, bias, params.
// NAX uses 128 threads per group. Output tiles (rows x columns) are 64x64
// for standard kernels, 32x64 for short, and 64x128 for wide.
// FP16 and BF16 inputs accumulate in FP32 and accept input-type or FP32 bias.
// Decode supports M = 1..4 with one SIMDgroup per output column.
#define AM_GEMM_DECODE_COLS 4u
#define AM_GEMM_BIAS 1u
#define AM_GEMM_BIAS_F32 2u
#define AM_GEMM_RESIDUAL 4u

typedef struct {
    unsigned int M;
    unsigned int N;
    unsigned int K;
    unsigned int flags;
} AMGemmParams;

#endif
