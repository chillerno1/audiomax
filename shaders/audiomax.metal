#include "kernel_abi.h"
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

template <typename T, typename Out, bool Residual = false, uint Rows = 32, uint Step = 64>
inline void am_gemm_mpp(
    device T* A, device T* B, device Out* C, const device void* bias,
    constant AMGemmParams& p, uint2 group, uint simd
) {
    constexpr uint step = Step;
    constexpr uint cols = 32;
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
                value += ((p.flags & AM_GEMM_BIAS_F32) || is_same_v<T, float>)
                    ? static_cast<const device float*>(bias)[col]
                    : float(static_cast<const device half*>(bias)[col]);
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

#undef AM_MPP_KERNEL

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
