#include "kernel_abi.h"
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

template <typename T, typename Out, bool Residual = false>
inline void am_gemm_mpp(
    device T* A, device T* B, device Out* C, const device void* bias,
    constant AMGemmParams& p, uint2 group, uint simd
) {
    constexpr uint tile = 32;
    constexpr uint step = 64;
    const uint m = group.y * 64 + (simd >> 1) * tile;
    const uint n = group.x * 64 + (simd & 1) * tile;
    if (m >= p.M || n >= p.N) return;

    auto a = tensor<device T, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(p.K, p.M));
    auto b = tensor<device T, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(
        tile, tile, step, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using Tile = decltype(a.template slice<step, tile>(0, 0));
    auto result = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
    #pragma unroll
    for (uint16_t i = 0; i < result.get_capacity(); ++i) result[i] = 0.0f;

    // Dynamic slices constrain the actual extents of edge tiles. Static slices
    // are used only when all their elements are inside the source tensors.
    uint bulk = p.K / step * step;
    if (p.M - m >= tile && p.N - n >= tile) {
        for (uint k = 0; k < bulk; k += step) {
            auto sa = a.template slice<step, tile>(k, m);
            auto sb = b.template slice<step, tile>(k, n);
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

#define AM_MPP_KERNEL(name, input, output, residual) \
kernel void name( \
    device input* A [[buffer(0)]], device input* B [[buffer(1)]], \
    device output* C [[buffer(2)]], const device void* bias [[buffer(3)]], \
    constant AMGemmParams& p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]] \
) { am_gemm_mpp<input, output, residual>(A, B, C, bias, p, group, simd); }

AM_MPP_KERNEL(am_gemm_f16_nax, half, half, false)
AM_MPP_KERNEL(am_gemm_f16_nax_residual, half, half, true)
AM_MPP_KERNEL(am_gemm_f16_f32_nax, half, float, false)
AM_MPP_KERNEL(am_gemm_f32, float, float, false)

#undef AM_MPP_KERNEL

#include "t5gemma.metal"
#include "dit.metal"
#include "same_l.metal"
