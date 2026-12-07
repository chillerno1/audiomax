#include "t5gemma_abi.h"

kernel void am_t5_embed(
    const device int* ids [[buffer(0)]],
    const device half* weight [[buffer(1)]],
    device half* x [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint col = group.x * 128 + lane;
    const uint row = group.y;
    x[row * AM_T5_HIDDEN + col] = weight[uint(ids[row]) * AM_T5_HIDDEN + col] * half(AM_T5_EMBED_SCALE);
}

kernel void am_t5_rms(
    const device half* x [[buffer(0)]],
    const device half* weight [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint& residual [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    x += group * AM_T5_HIDDEN;
    out += group * AM_T5_HIDDEN;
    constexpr uint count = AM_T5_HIDDEN / 32;
    float values[count];
    float sum = 0;
    #pragma unroll
    for (uint i = 0; i < count; ++i) {
        values[i] = float(x[i * 32 + lane]);
        sum += values[i] * values[i];
    }
    const float scale = precise::rsqrt(simd_sum(sum) / float(AM_T5_HIDDEN) + AM_T5_RMS_EPS);
    #pragma unroll
    for (uint i = 0; i < count; ++i) {
        const uint col = i * 32 + lane;
        const half norm = half(values[i] * scale * (1.0f + float(weight[col])));
        out[col] = residual ? out[col] + norm : norm;
    }
}

kernel void am_t5_rope(
    device half* q [[buffer(0)]],
    device half* k [[buffer(1)]],
    const device float* trig [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    #pragma clang fp contract(off)
    const uint pair = group.x * 128 + lane;
    const uint d = pair % (AM_T5_HEAD_DIM / 2);
    const uint pos = group.y % AM_T5_SEQUENCE;
    const uint idx = group.y * AM_T5_HIDDEN + 2 * (pair - d) + d;
    const uint rot = idx + AM_T5_HEAD_DIM / 2;
    const half c = half(trig[pos * AM_T5_HEAD_DIM + d]);
    const half s = half(trig[AM_T5_SEQUENCE * AM_T5_HEAD_DIM + pos * AM_T5_HEAD_DIM + d]);
    const half q0 = q[idx], q1 = q[rot];
    const half k0 = k[idx], k1 = k[rot];
    // MLX materializes the FP16 products before adding.
    q[idx] = half(q0 * c) - half(q1 * s);
    q[rot] = half(q1 * c) + half(q0 * s);
    k[idx] = half(k0 * c) - half(k1 * s);
    k[rot] = half(k1 * c) + half(k0 * s);
}

kernel void am_t5_attention(
    const device half* q [[buffer(0)]],
    const device half* k [[buffer(1)]],
    const device half* v [[buffer(2)]],
    const device uint* visible [[buffer(3)]],
    device half* out [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    constexpr uint simds = 4;
    constexpr uint threads = simds * 32;
    const uint row = group.y;
    const uint batch = row / AM_T5_SEQUENCE;
    const uint head = group.x * AM_T5_HEAD_DIM;
    const uint base = batch * AM_T5_SEQUENCE * AM_T5_HIDDEN + head;
    const uint count = visible[batch];
    v += base;
    out += row * AM_T5_HIDDEN + head;
    if (count == 1) {
        if (tid < AM_T5_HEAD_DIM) out[tid] = v[tid];
        return;
    }

    // Tokenizer masks are contiguous prefixes. Omitting masked logits gives
    // the same softmax as adding negative infinity after softcapping.
    q += row * AM_T5_HIDDEN + head;
    k += base;
    threadgroup float logits[AM_T5_SEQUENCE];
    threadgroup half probabilities[AM_T5_SEQUENCE];
    threadgroup float reduction[simds];
    threadgroup float2 weighted[simds][32];

    const float2 query = float2(q[lane], q[lane + 32]);
    for (uint key = simd; key < count; key += simds) {
        const uint idx = key * AM_T5_HIDDEN + lane;
        const float dot = simd_sum(query.x * float(k[idx]) + query.y * float(k[idx + 32]));
        const half scaled = half(float(half(dot)) * AM_T5_ATTN_SCALE);
        const float z = float(half(float(scaled) / AM_T5_SOFTCAP));
        const half capped = half(float(half(precise::tanh(z))) * AM_T5_SOFTCAP);
        if (lane == 0) logits[key] = float(capped);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float a = tid < count ? logits[tid] : -INFINITY;
    const float b = tid + threads < count ? logits[tid + threads] : -INFINITY;
    const float maximum = simd_max(max(a, b));
    if (lane == 0) reduction[simd] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float top = max(max(reduction[0], reduction[1]), max(reduction[2], reduction[3]));
    const float ea = precise::exp(a - top), eb = precise::exp(b - top);
    const float sum = simd_sum(ea + eb);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) reduction[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inverse = 1.0f / ((reduction[0] + reduction[1]) + (reduction[2] + reduction[3]));
    if (tid < count) probabilities[tid] = half(ea * inverse);
    if (tid + threads < count) probabilities[tid + threads] = half(eb * inverse);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 value = 0;
    for (uint key = simd; key < count; key += simds) {
        const uint idx = key * AM_T5_HIDDEN + lane;
        value = fma(float2(v[idx], v[idx + 32]), float(probabilities[key]), value);
    }
    weighted[simd][lane] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const float2 result = (weighted[0][lane] + weighted[1][lane]) + (weighted[2][lane] + weighted[3][lane]);
        out[lane] = half(result.x);
        out[lane + 32] = half(result.y);
    }
}

// Keep the FP16 boundaries of the MLX GELU graph inside the fused dispatch.
inline float am_t5_round_half(float x) {
    return float(half(x));
}

kernel void am_t5_geglu(
    device half* gate [[buffer(0)]],
    const device half* up [[buffer(1)]],
    uint idx [[thread_position_in_grid]]
) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    const float g = float(gate[idx]);
    const float t = clamp(g, -10.0f, 10.0f);
    const float cube = am_t5_round_half(t * t * t);
    const float cubic_term = am_t5_round_half(am_t5_round_half(0.044715f) * cube);
    const float inner = am_t5_round_half(t + cubic_term);
    const float z = am_t5_round_half(am_t5_round_half(0.7978845608028654f) * inner);
    const float u = am_t5_round_half(1.0f + am_t5_round_half(precise::tanh(z)));
    const half gelu = half(am_t5_round_half(g * 0.5f) * u);
    gate[idx] = gelu * up[idx];
}
