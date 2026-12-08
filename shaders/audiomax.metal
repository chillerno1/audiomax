#include "kernel_abi.h"
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

template <typename T, typename Out, bool Residual = false, uint Rows = 32, uint Step = 64, uint Cols = 32>
inline void am_gemm_mpp(
    device T* A, device T* B, device Out* C, const device void* bias,
    AMGemmParams p, uint2 group, uint simd
) {
    constexpr uint step = Step;
    constexpr uint cols = Cols;
    const uint m = group.y * (2 * Rows) + (simd >> 1) * Rows;
    const uint n = group.x * (2 * cols) + (simd & 1) * cols;
    if (m >= p.M || n >= p.N) return;

    auto a = tensor<device T, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(p.K, p.M));
    auto b = tensor<device T, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(
        Rows, cols, step, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using Left = decltype(a.template slice<step, Rows>(0, 0));
    using Right = decltype(b.template slice<step, cols>(0, 0));
    auto result = op.template get_destination_cooperative_tensor<Left, Right, float>();
    #pragma unroll
    for (uint16_t i = 0; i < result.get_capacity(); ++i) result[i] = 0.0f;

    // Dynamic slices constrain the actual extents of edge tiles. Static slices
    // are used only when all their elements are inside the source tensors.
    uint bulk = p.K / step * step;
    if (p.M - m >= Rows && p.N - n >= cols) {
        for (uint k = 0; k < bulk; k += step) {
            auto sa = a.template slice<step, Rows>(k, m);
            auto sb = b.template slice<step, cols>(k, n);
            op.run(sa, sb, result);
        }
        if (bulk < p.K) {
            auto sa = a.slice(bulk, m);
            auto sb = b.slice(bulk, n);
            op.run(sa, sb, result);
        }
    } else {
        for (uint k = 0; k < p.K; k += step) {
            auto sa = a.slice(k, m);
            auto sb = b.slice(k, n);
            op.run(sa, sb, result);
        }
    }

    #pragma unroll
    for (uint16_t i = 0; i < result.get_capacity(); ++i) {
        auto index = result.get_multidimensional_index(i);
        uint col = n + index[0];
        uint row = m + index[1];
        if (col < p.N && row < p.M) {
            size_t offset = size_t(row) * p.N + col;
            float value = result[i];
            if (p.flags & AM_GEMM_BIAS) {
                if ((p.flags & AM_GEMM_BIAS_F32) || is_same_v<T, float>)
                    value += static_cast<const device float*>(bias)[col];
                else if constexpr (is_same_v<T, bfloat>)
                    value += float(static_cast<const device bfloat*>(bias)[col]);
                else
                    value += float(static_cast<const device half*>(bias)[col]);
            }
            if (Residual || (p.flags & AM_GEMM_RESIDUAL)) value += float(C[offset]);
            C[offset] = Out(value);
        }
    }
}

#define AM_MPP_KERNEL(name, input, output, residual, rows, step) \
kernel void name( \
    device input* A [[buffer(0)]], device input* B [[buffer(1)]], \
    device output* C [[buffer(2)]], const device void* bias [[buffer(3)]], \
    constant AMGemmParams& p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]] \
) { am_gemm_mpp<input, output, residual, rows, step>(A, B, C, bias, p, group, simd); }

AM_MPP_KERNEL(am_gemm_f16_nax, half, half, false, 32, 64)
AM_MPP_KERNEL(am_gemm_f16_nax_residual, half, half, true, 32, 64)
AM_MPP_KERNEL(am_gemm_f16_f32_nax, half, float, false, 32, 64)
AM_MPP_KERNEL(am_gemm_f32, float, float, false, 32, 64)

AM_MPP_KERNEL(am_gemm_f16_nax_short, half, half, false, 16, 128)
AM_MPP_KERNEL(am_gemm_f16_nax_step128, half, half, false, 32, 128)

AM_MPP_KERNEL(am_gemm_bf16_nax, bfloat, bfloat, false, 32, 64)
AM_MPP_KERNEL(am_gemm_bf16_f32_nax, bfloat, float, false, 32, 64)

#undef AM_MPP_KERNEL

kernel void am_gemm_bf16_f32_nax_wide(device bfloat* a [[buffer(0)]], device bfloat* b [[buffer(1)]],
    device float* c [[buffer(2)]], const device void* bias [[buffer(3)]], constant AMGemmParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]]) {
    am_gemm_mpp<bfloat, float, false, 32, 128, 64>(a, b, c, bias, p, group, simd);
}

// The AR hidden-width projections have aligned rows of 512 bfloat4s.
template <uint Rows>
inline void am_dot_bf16_2048(const device bfloat4* x, const device bfloat4* w,
    thread float (&acc)[Rows], uint lane) {
    for (uint k = lane; k < 512; k += 64) {
        #pragma unroll
        for (uint u = 0; u < 2; ++u) {
            const uint i = k + 32 * u;
            const float4 weight = float4(w[i]);
            #pragma unroll
            for (uint r = 0; r < Rows; ++r)
                acc[r] += dot(float4(x[r * 512 + i]), weight);
        }
    }
}

// One SIMDgroup per output column. Reuse each weight load for every input row.
template <typename Out, uint Rows>
inline void am_gemm_bf16_skinny(
    const device bfloat* A, const device bfloat* B, device Out* C,
    const device void* bias, constant AMGemmParams& p, uint col, uint lane
) {
    const device bfloat* weights = B + size_t(col) * p.K;
    float acc[Rows] = {};
    if (p.K == 2048 && ((reinterpret_cast<ulong>(weights) | reinterpret_cast<ulong>(A)) & 7) == 0) {
        am_dot_bf16_2048<Rows>(reinterpret_cast<const device bfloat4*>(A),
            reinterpret_cast<const device bfloat4*>(weights), acc, lane);
    } else {
        // Peel the first few elements so even a ragged or offset weight row can
        // use aligned vector loads through the middle. The final lanes cover the tail.
        const uint misalignment = uint(reinterpret_cast<ulong>(weights) & 7);
        const uint lead = min(((8 - misalignment) & 7) / 2, p.K);
        const uint vectors = (p.K - lead) / 4;
        const auto w4 = reinterpret_cast<const device bfloat4*>(weights + lead);
        const bool vector_a = ((reinterpret_cast<ulong>(A + lead) & 7) == 0) && p.K % 4 == 0;
        for (uint k = lane; k < vectors; k += 32) {
            const float4 weight = float4(w4[k]);
            #pragma unroll
            for (uint row = 0; row < Rows; ++row) {
                const auto input = A + size_t(row) * p.K + lead;
                float4 x;
                if (vector_a) {
                    x = float4(reinterpret_cast<const device bfloat4*>(input)[k]);
                } else {
                    const auto ptr = input + 4 * k;
                    x = float4(float(ptr[0]), float(ptr[1]), float(ptr[2]), float(ptr[3]));
                }
                acc[row] += dot(x, weight);
            }
        }
        const uint edge = lane < lead ? lane : vectors * 4 + lane;
        if (edge < p.K) {
            const float weight = float(weights[edge]);
            #pragma unroll
            for (uint row = 0; row < Rows; ++row)
                acc[row] = fma(float(A[size_t(row) * p.K + edge]), weight, acc[row]);
        }
    }
    #pragma unroll
    for (uint row = 0; row < Rows; ++row) {
        const float sum = simd_sum(acc[row]);
        if (lane != 0) continue;
        const size_t index = size_t(row) * p.N + col;
        float value = sum;
        if (p.flags & AM_GEMM_BIAS)
            value += (p.flags & AM_GEMM_BIAS_F32) ? static_cast<const device float*>(bias)[col]
                                                : float(static_cast<const device bfloat*>(bias)[col]);
        if (p.flags & AM_GEMM_RESIDUAL) value += float(C[index]);
        C[index] = Out(value);
    }
}

#define AM_BF16_DECODE_KERNEL(name, output) \
kernel void name( \
    const device bfloat* A [[buffer(0)]], const device bfloat* B [[buffer(1)]], \
    device output* C [[buffer(2)]], const device void* bias [[buffer(3)]], \
    constant AMGemmParams& p [[buffer(4)]], uint group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { \
    const uint col = group * AM_GEMM_DECODE_COLS + simd; \
    if (col >= p.N) return; \
    switch (p.M) { \
        case 1: am_gemm_bf16_skinny<output, 1>(A, B, C, bias, p, col, lane); break; \
        case 2: am_gemm_bf16_skinny<output, 2>(A, B, C, bias, p, col, lane); break; \
        case 3: am_gemm_bf16_skinny<output, 3>(A, B, C, bias, p, col, lane); break; \
        case 4: am_gemm_bf16_skinny<output, 4>(A, B, C, bias, p, col, lane); break; \
    } \
}

AM_BF16_DECODE_KERNEL(am_gemm_bf16_decode, bfloat)
AM_BF16_DECODE_KERNEL(am_gemm_bf16_f32_decode, float)

#undef AM_BF16_DECODE_KERNEL

// Compute both GLU halves in one dispatch and apply the activation before the
// intermediate leaves registers. Bias is rounded to T as in the unfused path.
template <typename T, uint K, uint N, uint Step, bool Relaxed, typename Activation>
inline void am_gemm_glu(device T* input, device T* weights, device T* output,
    const device T* bias, uint rows, uint2 group, uint simd, Activation activate) {
    #pragma clang fp contract(off)
    static_assert(K % Step == 0 && N % 64 == 0);
    constexpr uint tile = 32;
    const uint m = group.y * 64 + (simd >> 1) * tile;
    const uint n = group.x * 64 + (simd & 1) * tile;
    if (m >= rows) return;

    auto a = tensor<device T, dextents<int, 2>, tensor_inline>(input, dextents<int, 2>(K, rows));
    auto b = tensor<device T, extents<int, K, 2 * N>, tensor_inline>(weights, extents<int, K, 2 * N>());
    constexpr auto desc = matmul2d_descriptor(tile, tile, Step, false, true, Relaxed,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using Tile = decltype(a.template slice<Step, tile>(0, 0));
    auto value = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
    auto gate = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
    #pragma unroll
    for (uint i = 0; i < value.get_capacity(); ++i) value[i] = gate[i] = 0;
    for (uint k = 0; k < K; k += Step) {
        auto wv = b.template slice<Step, tile>(k, n);
        auto wg = b.template slice<Step, tile>(k, n + N);
        if (rows - m >= tile) {
            auto x = a.template slice<Step, tile>(k, m);
            op.run(x, wv, value);
            op.run(x, wg, gate);
        } else {
            auto x = a.slice(k, m);
            op.run(x, wv, value);
            op.run(x, wg, gate);
        }
    }
    #pragma unroll
    for (uint i = 0; i < value.get_capacity(); ++i) {
        const auto ij = value.get_multidimensional_index(i);
        const uint row = m + ij[1], col = n + ij[0];
        if (row < rows)
            output[row * N + col] = T(value[i] + bias[col]) * activate(T(gate[i] + bias[col + N]));
    }
}

#include "t5gemma.metal"
#include "dit.metal"
#include "same_l.metal"
#include "sa3_small.metal"
#include "yue2_common.metal"
#include "yue2_ar.metal"
#include "yue2_q8.metal"
#include "yue2_flow.metal"
#include "yue2_vae.metal"
