#ifndef AM_KERNEL_ABI_H
#define AM_KERNEL_ABI_H

// Row-major A[M,K], B[N,K], C[M,N]. Buffer slots: A, B, C, bias, params.
// Dispatch ceil(N/64) x ceil(M/64) x 1 threadgroups of 128 x 1 x 1 threads.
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
