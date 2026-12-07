#ifndef AM_KERNEL_ABI_H
#define AM_KERNEL_ABI_H

// Row-major A[M,K], B[N,K], C[M,N]. Buffer slots: A, B, C, bias, params.
// Dispatch ceil(N/64) x ceil(M/64) x 1 threadgroups of 128 x 1 x 1 threads.
// The FP16 variants use FP32 accumulation and accept either FP16 or FP32 bias.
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
