#include "yue2_vae_abi.h"

kernel void am_vae_snake(
    const device float* input [[buffer(0)]], device float* output [[buffer(1)]],
    const device float* alpha [[buffer(2)]], const device float* beta_inv [[buffer(3)]],
    constant AMVaeRows& p [[buffer(4)]], uint i [[thread_position_in_grid]]
) {
    #pragma clang fp contract(off)
    if (i >= p.rows * p.width) return;
    const uint channel = i % p.width;
    const float x = input[i];
    const float s = precise::sin(alpha[channel] * x);
    output[i] = x + beta_inv[channel] * (s * s);
}

// One thread per patch element. Tap-major packing keeps adjacent channels
// contiguous in both the input and the unfolded GEMM rows.
kernel void am_vae_unfold(
    const device float* input [[buffer(0)]], device float* columns [[buffer(1)]],
    constant AMVaeUnfold& p [[buffer(2)]], uint i [[thread_position_in_grid]]
) {
    const uint fan = 7 * p.width;
    if (i >= p.rows * fan) return;
    const uint row = p.start + i / fan;
    const uint tap = (i % fan) / p.width;
    const int source = int(row) + (int(tap) - 3) * int(p.dilation);
    columns[i] = uint(source) < p.input_rows ? input[uint(source) * p.width + i % p.width] : 0.0f;
}

// The kernel is exactly twice the stride. Each sample gathers up to two
// rows of the transpose GEMM, whose columns are packed [tap, channel].
kernel void am_vae_overlap(
    const device float* columns [[buffer(0)]], device float* output [[buffer(1)]],
    const device float* bias [[buffer(2)]], constant AMVaeOverlap& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.output_rows * p.width) return;
    const uint channel = i % p.width;
    const uint input_pos = p.output_start + i / p.width + p.padding;
    const int col = int(input_pos / p.stride) - int(p.first_col);
    const uint tap = input_pos % p.stride;
    const uint fan = 2 * p.stride * p.width;
    float value = 0.0f;
    if (uint(col - 1) < p.col_rows)
        value += columns[uint(col - 1) * fan + (tap + p.stride) * p.width + channel];
    if (uint(col) < p.col_rows)
        value += columns[uint(col) * fan + tap * p.width + channel];
    output[p.output_start * p.width + i] = value + bias[channel];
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
