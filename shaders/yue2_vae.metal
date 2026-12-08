#include "yue2_vae_abi.h"

// All decoder widths are multiples of four. X spans neighboring channel packs.
template <typename Out>
kernel void am_vae_snake_impl(
    const device float4* input [[buffer(0)]], device Out* output [[buffer(1)]],
    const device float4* alpha [[buffer(2)]], const device float4* beta_inv [[buffer(3)]],
    constant AMVaeRows& p [[buffer(4)]], uint2 pos [[thread_position_in_grid]]
) {
    #pragma clang fp contract(off)
    if (pos.y >= p.rows + 2 * p.padding) return;
    const uint width = p.width / 4;
    const uint i = pos.y * width + pos.x;
    const uint row = pos.y - p.padding;
    if (row >= p.rows) {
        output[i] = 0;
        return;
    }
    const float4 x = input[row * width + pos.x];
    const float4 s = precise::sin(alpha[pos.x] * x);
    output[i] = Out(x + beta_inv[pos.x] * (s * s));
}

#define AM_VAE_SNAKE(name, Out) \
template [[host_name(name)]] kernel void am_vae_snake_impl<Out>( \
    const device float4*, device Out*, const device float4*, const device float4*, constant AMVaeRows&, uint2);
AM_VAE_SNAKE("am_vae_snake", float4)
AM_VAE_SNAKE("am_vae_snake_half", half4)
#undef AM_VAE_SNAKE

kernel void am_vae_unfold(
    const device float4* input [[buffer(0)]], device float4* columns [[buffer(1)]],
    constant AMVaeUnfold& p [[buffer(2)]], uint3 pos [[thread_position_in_grid]]
) {
    if (pos.y >= p.rows) return;
    const uint width = p.width / 4;
    const int source = int(p.start + pos.y) + (int(pos.z) - 3) * int(p.dilation);
    columns[(pos.y * 7 + pos.z) * width + pos.x] =
        uint(source) < p.input_rows ? input[uint(source) * width + pos.x] : float4(0);
}

// Seven shifted views of the padded Snake activation share the same packed
// weight matrix. Accumulate taps in im2col order, then apply bias and Snake2.
template <typename T>
kernel void am_vae_conv7_impl(device T* input [[buffer(0)]], device T* weights [[buffer(1)]],
    device T* hidden [[buffer(2)]], const device float* bias [[buffer(3)]],
    const device float* alpha [[buffer(4)]], const device float* beta_inv [[buffer(5)]],
    constant AMVaeUnfold& p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    constexpr uint rows = 32, cols = 32, step = 64;
    const uint m = group.y * (2 * rows) + (simd >> 1) * rows;
    const uint n = group.x * (2 * cols) + (simd & 1) * cols;
    if (m >= p.rows || n >= p.width) return;
    constexpr auto desc = matmul2d_descriptor(rows, cols, step, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = tensor<device T, dextents<int, 2>, tensor_inline>(
        input, dextents<int, 2>(p.width, p.input_rows + 6 * p.dilation));
    auto b = tensor<device T, dextents<int, 2>, tensor_inline>(
        weights, dextents<int, 2>(7 * p.width, p.width));
    using Left = decltype(a.template slice<step, rows>(0, 0));
    using Right = decltype(b.template slice<step, cols>(0, 0));
    auto result = op.template get_destination_cooperative_tensor<Left, Right, float>();
    for (uint16_t i = 0; i < result.get_capacity(); ++i) result[i] = 0;
    for (uint tap = 0; tap < 7; ++tap) {
        const uint source = p.start + m + tap * p.dilation;
        for (uint k = 0; k < p.width; k += step) {
            auto w = b.template slice<step, cols>(tap * p.width + k, n);
            if (p.rows - m >= rows) {
                auto x = a.template slice<step, rows>(k, source);
                op.run(x, w, result);
            } else {
                auto x = a.slice(k, source);
                op.run(x, w, result);
            }
        }
    }
    for (uint16_t i = 0; i < result.get_capacity(); ++i) {
        const auto index = result.get_multidimensional_index(i);
        const uint col = n + index[0];
        const uint row = m + index[1];
        if (row < p.rows) {
            const float x = result[i] + bias[col];
            const float s = precise::sin(alpha[col] * x);
            hidden[row * p.width + col] = T(x + beta_inv[col] * (s * s));
        }
    }
}

#define AM_VAE_CONV7(name, T) \
template [[host_name(name)]] kernel void am_vae_conv7_impl<T>(device T*, device T*, device T*, \
    const device float*, const device float*, const device float*, constant AMVaeUnfold&, uint2, uint);
AM_VAE_CONV7("am_vae_conv7", float)
AM_VAE_CONV7("am_vae_conv7_half", half)
#undef AM_VAE_CONV7

// X indexes channel packs, Y input rows, and Z phases of the stride.
kernel void am_vae_overlap(
    const device float4* columns [[buffer(0)]], device float4* output [[buffer(1)]],
    const device float4* bias [[buffer(2)]], constant AMVaeOverlap& p [[buffer(3)]],
    uint3 pos [[thread_position_in_grid]]
) {
    const uint row = pos.y * p.stride + pos.z;
    if (row >= p.output_rows) return;
    const uint phase = pos.z + p.padding;
    const bool next = phase >= p.stride;
    const uint tap = next ? phase - p.stride : phase;
    const uint col = p.first_offset + pos.y + uint(next);
    const uint width = p.width / 4;
    const uint fan = 2 * p.stride * width;
    float4 value(0);
    if (col - 1 < p.col_rows)
        value += columns[(col - 1) * fan + (tap + p.stride) * width + pos.x];
    if (col < p.col_rows)
        value += columns[col * fan + tap * width + pos.x];
    output[(p.output_start + row) * width + pos.x] = value + bias[pos.x];
}

// A SIMDgroup contracts one 64-channel window into both stereo outputs.
kernel void am_vae_stereo(
    const device float* input [[buffer(0)]], const device float* weights [[buffer(1)]],
    device float* pcm [[buffer(2)]], constant uint& rows [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = group * 4 + simd;
    if (row >= rows) return;
    constexpr uint fan = 7 * 64;
    float left = 0.0f, right = 0.0f;
    for (uint tap = 0; tap < 7; ++tap) {
        const int source = int(row) + int(tap) - 3;
        if (uint(source) >= rows) continue;
        const uint w = tap * 64 + lane;
        const device float* x = input + uint(source) * 64 + lane;
        left = fma(x[0], weights[w], left);
        left = fma(x[32], weights[w + 32], left);
        right = fma(x[0], weights[fan + w], right);
        right = fma(x[32], weights[fan + w + 32], right);
    }
    left = simd_sum(left);
    right = simd_sum(right);
    if (lane == 0) {
        pcm[row] = left;
        pcm[rows + row] = right;
    }
}
