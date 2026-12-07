#include "sa3_small_abi.h"

AM_DIT_GLU_PROJ(am_dit_small_glu_proj, AM_DIT_SMALL_EMBED_DIM, AM_DIT_SMALL_FF_INNER)
AM_DIT_NORM(am_dit_small_norm, AM_DIT_SMALL_EMBED_DIM, false, false)
AM_DIT_NORM(am_dit_small_norm_residual, AM_DIT_SMALL_EMBED_DIM, true, false)
AM_DIT_NORM(am_dit_small_norm_local, AM_DIT_SMALL_EMBED_DIM, false, true)
AM_DIT_RESIDUAL(am_dit_small_residual, AM_DIT_SMALL_EMBED_DIM)
AM_DIT_PREPEND(am_dit_small_prepend, AM_DIT_SMALL_EMBED_DIM)
AM_DIT_STRIP(am_dit_small_strip, AM_DIT_SMALL_EMBED_DIM)
AM_DIT_PACK(am_dit_small_pack, AM_DIT_SMALL_EMBED_DIM, AM_DIT_SMALL_NUM_HEADS, false)
AM_DIT_ATTENTION(am_dit_small_attention, 4, AM_DIT_SMALL_EMBED_DIM, AM_DIT_SMALL_NUM_HEADS, false)
AM_DIT_ATTENTION(am_dit_small_attention_short, 2, AM_DIT_SMALL_EMBED_DIM, AM_DIT_SMALL_NUM_HEADS, false)

namespace same_s {
constant constexpr uint dim = AM_SAME_S_DIM;
constant constexpr uint head_dim = AM_SAME_L_HEAD_DIM;
constant constexpr uint chunk = AM_SAME_S_EFFECTIVE_CHUNK;
constant constexpr uint shift = AM_SAME_S_SHIFT;
constant constexpr uint stride = AM_SAME_L_STRIDE;
constant constexpr uint sub_chunk = AM_SAME_L_SUB_CHUNK_SIZE;

[[host_name("am_same_s_input")]]
kernel void input(const device float* latents [[buffer(0)]], device float* rows [[buffer(1)]],
    const device float* running_std [[buffer(2)]], constant AMSameLLayout& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= p.rows * p.channels) return;
    const uint row = min(p.start + i / p.channels, p.channel_stride - 1);
    rows[i] = latents[(i % p.channels) * p.channel_stride + row] * running_std[0];
}

[[host_name("am_same_s_interleave")]]
kernel void interleave(const device float* projected [[buffer(0)]], const device float* new_token [[buffer(1)]],
    device float* state [[buffer(2)]], constant uint& tokens [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= tokens * dim) return;
    const uint token = i / dim, col = i % dim;
    state[i] = token % sub_chunk == 0 ? projected[(token / sub_chunk) * dim + col] : new_token[col];
}

[[host_name("am_same_s_shift")]]
kernel void shift_windows(const device float* state [[buffer(0)]], device float* shifted [[buffer(1)]],
    constant uint& tokens [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= (tokens + 2 * shift) * dim) return;
    const uint row = i / dim, col = i % dim;
    // Copy the first and last latent groups to both ends of the sequence.
    const uint source = row < shift ? row : row < tokens + shift ? row - shift : row - 2 * shift;
    shifted[i] = state[source * dim + col];
}

[[host_name("am_same_s_dyt")]]
kernel void dyt(const device float* input [[buffer(0)]], device float* output [[buffer(1)]],
    const device float* alpha [[buffer(2)]], const device float* gamma [[buffer(3)]],
    const device float* beta [[buffer(4)]], constant uint& tokens [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
    same_l::dyt_impl<dim>(input, output, alpha, gamma, beta, tokens, i);
}

[[host_name("am_same_s_qk")]]
kernel void qk(device float* qkv [[buffer(0)]], const device float2* rope [[buffer(1)]],
    const device float* qa [[buffer(2)]], const device float* qg [[buffer(3)]],
    const device float* qb [[buffer(4)]], const device float* ka [[buffer(5)]],
    const device float* kg [[buffer(6)]], const device float* kb [[buffer(7)]],
    constant uint& tokens [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    same_l::qk_impl<dim, AM_SAME_S_NUM_HEADS, chunk>(qkv, rope, qa, qg, qb, ka, kg, kb, tokens, i);
}

[[host_name("am_same_s_attention")]]
kernel void attention(const device float2* qkv [[buffer(0)]], device float2* output [[buffer(1)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint pairs = head_dim / 2, row = dim / 2;
    threadgroup float2 k1[chunk * pairs], k2[chunk * pairs], v[chunk * pairs];
    const uint base = group.x * chunk, head = group.y * pairs;
    for (uint i = tid; i < chunk * pairs; i += 256) {
        const uint key = ((base + i / pairs) * 5) * row + head + i % pairs;
        k1[i] = qkv[key + row];
        k2[i] = qkv[key + 4 * row];
        v[i] = qkv[key + 2 * row];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint query = group.z * 8 + simd;
    if (query >= chunk) return;
    const uint at = (base + query) * 5 * row + head + lane;
    const float2 q1 = qkv[at] * 0.125f, q2 = qkv[at + 3 * row] * 0.125f;
    float m1 = -INFINITY, m2 = -INFINITY, sum1 = 0, sum2 = 0;
    float2 a1 = 0, a2 = 0;
    for (uint j = lane; j < chunk * pairs; j += pairs) {
        const float s1 = simd_sum(dot(q1, k1[j])), s2 = simd_sum(dot(q2, k2[j]));
        const float next1 = max(m1, s1), next2 = max(m2, s2);
        const float old1 = fast::exp(m1 - next1), old2 = fast::exp(m2 - next2);
        const float w1 = fast::exp(s1 - next1), w2 = fast::exp(s2 - next2);
        sum1 = fma(sum1, old1, w1);
        sum2 = fma(sum2, old2, w2);
        a1 = fma(a1, old1, w1 * v[j]);
        a2 = fma(a2, old2, w2 * v[j]);
        m1 = next1;
        m2 = next2;
    }
    output[(base + query) * row + head + lane] = a1 / sum1 - a2 / sum2;
}

[[host_name("am_same_s_attention_fast")]]
kernel void attention_fast(const device float* qkv [[buffer(0)]], device float* output [[buffer(1)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // Key storage can hold the first path's output after the final tile barrier.
    threadgroup float k1[chunk * head_dim], k2[32 * head_dim], v[32 * head_dim];
    same_l::attention_mlx<dim, chunk, 192, true>(qkv, output, (group.x + 1) * chunk, group, tid, simd, lane, k1, k2, v, k1);
}

#define AM_SAME_S_GLU(name, step, relaxed) \
[[host_name(#name)]] \
kernel void name(device float* input [[buffer(0)]], device float* weights [[buffer(1)]], \
    device float* out [[buffer(2)]], const device float* bias [[buffer(3)]], \
    constant uint& rows [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]]) { \
    am_gemm_glu<float, dim, AM_SAME_S_FF_INNER, step, relaxed>( \
        input, weights, out, bias, rows, group, simd, same_l::GateActivation{false}); \
}

AM_SAME_S_GLU(am_same_s_glu_fp32, 64, false)
AM_SAME_S_GLU(am_same_s_glu_fast, 16, true)
#undef AM_SAME_S_GLU

// Gather the three Conv1d taps after dropping latent slots and shift padding.
[[host_name("am_same_s_mapping_rows")]]
kernel void mapping_rows(const device float* state [[buffer(0)]], device float* rows [[buffer(1)]],
    constant uint& patches [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= patches * 3 * dim) return;
    const int patch = int(i / (3 * dim)) + int((i / dim) % 3) - 1;
    if (patch < 0 || patch >= int(patches)) {
        rows[i] = 0;
        return;
    }
    const uint token = shift + uint(patch) / stride * sub_chunk + uint(patch) % stride + 1;
    rows[i] = state[token * dim + i % dim];
}
} // namespace same_s
