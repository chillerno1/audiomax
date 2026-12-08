#include "yue2_ar_abi.h"

// Keep the checkpoint projections separate in the weight arena. Each SIMDgroup
// selects one output column, with the same reduction order as skinny GEMV.
template <uint Rows>
inline void ar_project(const device bfloat4* x, const device bfloat4* w,
    device bfloat* out, uint width, uint col, uint lane) {
    float acc[Rows] = {};
    am_dot_bf16_2048<Rows>(x, w + col * (AM_YUE2_AR_HIDDEN / 4), acc, lane);
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        const float value = simd_sum(acc[r]);
        if (lane == 0) out[r * width + col] = bfloat(value);
    }
}

kernel void am_yue2_ar_qkv(const device bfloat4* x [[buffer(0)]],
    const device bfloat4* wq [[buffer(1)]], const device bfloat4* wk [[buffer(2)]],
    const device bfloat4* wv [[buffer(3)]], device bfloat* q [[buffer(4)]],
    device bfloat* k [[buffer(5)]], device bfloat* v [[buffer(6)]], constant uint& rows [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint qn = AM_YUE2_AR_HIDDEN;
    constexpr uint kn = AM_YUE2_AR_KV_HEADS * AM_YUE2_AR_HEAD_DIM;
    const uint id = group * 4 + sg;
    const auto weight = id < qn ? wq : id < qn + kn ? wk : wv;
    const auto out = id < qn ? q : id < qn + kn ? k : v;
    const uint col = id < qn ? id : (id - qn) % kn;
    const uint width = id < qn ? qn : kn;
    switch (rows) {
        case 1: ar_project<1>(x, weight, out, width, col, lane); break;
        case 2: ar_project<2>(x, weight, out, width, col, lane); break;
        case 3: ar_project<3>(x, weight, out, width, col, lane); break;
    }
}

template <typename T>
inline device T* ar_stream(uint index, device T* c, device T* u, device T* s) {
    return index == 0 ? c : index == 1 ? u : s;
}

kernel void am_yue2_ar_embed(const device uint* ids [[buffer(0)]],
    const device bfloat4* table [[buffer(1)]], device float4* hidden [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint width = AM_YUE2_AR_HIDDEN / 4;
    for (uint i = tid; i < width; i += 128)
        hidden[row * width + i] = float4(table[ids[row] * width + i]);
}

kernel void am_yue2_ar_norm(const device float4* hidden [[buffer(0)]],
    const device bfloat4* weight [[buffer(1)]], device bfloat4* norm [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint width = AM_YUE2_AR_HIDDEN / 4;
    threadgroup float sums[4];
    const auto x = hidden + row * width;
    float sum = 0;
    for (uint i = tid; i < width; i += 128)
        sum += dot(x[i], x[i]);
    sum = simd_sum(sum);
    if (lane == 0) sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = yue2::rms_inverse(sums[0] + sums[1] + sums[2] + sums[3], AM_YUE2_AR_HIDDEN, 1e-6f);
    for (uint i = tid; i < width; i += 128)
        norm[row * width + i] = bfloat4((x[i] * inv) * float4(weight[i]));
}

// Process two split-half rotary pairs per lane. Q stays F32 for attention;
// K and V are converted at the cache boundary.
kernel void am_yue2_ar_rope_cache(const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]], const device bfloat4* v [[buffer(2)]],
    const device bfloat* qw [[buffer(3)]], const device bfloat* kw [[buffer(4)]],
    device half* keys0 [[buffer(5)]], device half* keys1 [[buffer(6)]], device half* keys2 [[buffer(7)]],
    device half4* vals0 [[buffer(8)]], device half4* vals1 [[buffer(9)]], device half4* vals2 [[buffer(10)]],
    constant AMYue2ArAttention* params [[buffer(11)]], device float* q_rot [[buffer(12)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint d = AM_YUE2_AR_HEAD_DIM;
    constexpr uint nq = AM_YUE2_AR_Q_HEADS;
    constexpr uint nk = AM_YUE2_AR_KV_HEADS;
    const auto cache_k = ar_stream(group.z, keys0, keys1, keys2);
    const auto cache_v = ar_stream(group.z, vals0, vals1, vals2);
    const auto p = params[group.z];
    const uint row = group.z + group.y;
    const uint position = p.position + group.y;
    const bool is_k = group.x >= nq;
    const uint head = is_k ? group.x - nq : group.x;
    const uint src = (row * (is_k ? nk : nq) + head) * d;
    const auto x = is_k ? k + src : q + src;
    const auto w = is_k ? kw : qw;
    const uint a = 2 * lane;
    const float4 values = float4(x[a], x[a + 1], x[a + d / 2], x[a + d / 2 + 1]);
    const float inv = yue2::rms_inverse(simd_sum(dot(values, values)), d, 1e-6f);
    const float4 n = (values * inv) * float4(float(w[a]), float(w[a + 1]), float(w[a + d / 2]), float(w[a + d / 2 + 1]));
    const float2 lo = yue2::rope_pair(n.xz, a, d, position, 1000000.0f);
    const float2 hi = yue2::rope_pair(n.yw, a + 1, d, position, 1000000.0f);
    if (is_k) {
        const uint dst = (position * nk + head) * d;
        cache_k[dst + a] = half(lo.x);
        cache_k[dst + a + d / 2] = half(lo.y);
        cache_k[dst + a + 1] = half(hi.x);
        cache_k[dst + a + d / 2 + 1] = half(hi.y);
        cache_v[dst / 4 + lane] = half4(v[src / 4 + lane]);
    } else {
        q_rot[src + a] = lo.x;
        q_rot[src + a + d / 2] = lo.y;
        q_rot[src + a + 1] = hi.x;
        q_rot[src + a + d / 2 + 1] = hi.y;
    }
}

namespace yue2_ar {

constant constexpr uint nq = AM_YUE2_AR_Q_HEADS;
constant constexpr uint nk = AM_YUE2_AR_KV_HEADS;
constant constexpr uint vectors = AM_YUE2_AR_HEAD_DIM / 4;
constant constexpr uint groups = 4;
constant constexpr uint tile = 4;
constant constexpr float scale = 0.08838834764831845f;

struct Softmax {
    float peak = -INFINITY;
    float mass = 0;
    float4 value = 0;
};

// Each SIMDgroup reads contiguous head vectors. Amortize the online
// rescaling over a tile of keys, then merge the four independent states.
inline Softmax attend(const device half4* k, const device half4* v, float4 q,
    uint head, uint first, uint end, uint lane, uint sg) {
    Softmax result;
    for (uint t = first + sg * tile; t < end; t += groups * tile) {
        float scores[tile];
        float next_peak = result.peak;
        #pragma unroll
        for (uint i = 0; i < tile; ++i) {
            const uint idx = ((t + i) * nk + head) * vectors + lane;
            scores[i] = t + i < end ? simd_sum(dot(q, float4(k[idx]))) * scale : -INFINITY;
            next_peak = max(next_peak, scores[i]);
        }
        const float carry = exp(result.peak - next_peak);
        result.mass *= carry;
        result.value *= carry;
        result.peak = next_peak;
        #pragma unroll
        for (uint i = 0; i < tile; ++i) {
            if (t + i >= end) break;
            const float w = exp(scores[i] - next_peak);
            result.mass += w;
            result.value += w * float4(v[((t + i) * nk + head) * vectors + lane]);
        }
    }
    return result;
}

inline Softmax merge_simds(Softmax local, threadgroup float* peaks, threadgroup float* masses,
    threadgroup float4* values, uint lane, uint sg) {
    if (lane == 0) {
        peaks[sg] = local.peak;
        masses[sg] = local.mass;
    }
    values[sg * vectors + lane] = local.value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Softmax final;
    if (sg != 0) return final;
    for (uint i = 0; i < groups; ++i) final.peak = max(final.peak, peaks[i]);
    for (uint i = 0; i < groups; ++i) {
        if (masses[i] == 0) continue;
        const float w = exp(peaks[i] - final.peak);
        final.mass += w * masses[i];
        final.value += w * values[i * vectors + lane];
    }
    return final;
}

} // namespace yue2_ar

kernel void am_yue2_ar_prefill_attention(const device float4* q [[buffer(12)]],
    const device half4* keys0 [[buffer(5)]], const device half4* vals0 [[buffer(8)]],
    device bfloat4* out [[buffer(13)]], constant AMYue2ArAttention* params [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    using namespace yue2_ar;
    threadgroup float peaks[groups], masses[groups];
    threadgroup float4 values[groups * vectors];
    const uint slot = (group.y * nq + group.x) * vectors + lane;
    const auto local = attend(keys0, vals0, q[slot], group.x / 2, 0, params[0].position + group.y + 1, lane, sg);
    const auto final = merge_simds(local, peaks, masses, values, lane, sg);
    if (sg == 0) out[slot] = bfloat4(final.value / final.mass);
}

kernel void am_yue2_ar_split_attention(const device float4* q [[buffer(12)]],
    const device half4* keys0 [[buffer(5)]], const device half4* keys1 [[buffer(6)]],
    const device half4* keys2 [[buffer(7)]], const device half4* vals0 [[buffer(8)]],
    const device half4* vals1 [[buffer(9)]], const device half4* vals2 [[buffer(10)]],
    device float* partial [[buffer(14)]], constant AMYue2ArAttention* params [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    using namespace yue2_ar;
    threadgroup float peaks[groups], masses[groups];
    threadgroup float4 values[groups * vectors];
    const auto p = params[group.z];
    if (group.y >= p.splits) return;
    const uint slot = (group.z * nq + group.x) * vectors + lane;
    const uint first = group.y * AM_YUE2_AR_SPLIT_ROWS;
    const uint end = min(first + AM_YUE2_AR_SPLIT_ROWS, p.position + 1);
    const auto k = ar_stream(group.z, keys0, keys1, keys2);
    const auto v = ar_stream(group.z, vals0, vals1, vals2);
    const auto local = attend(k, v, q[slot], group.x / 2, first, end, lane, sg);
    const auto final = merge_simds(local, peaks, masses, values, lane, sg);
    if (sg != 0) return;
    auto dst = partial + p.partial_offset + (group.x * p.splits + group.y) * AM_YUE2_AR_PARTIAL_WIDTH;
    for (uint i = 0; i < 4; ++i) dst[lane * 4 + i] = final.value[i];
    if (lane == 0) {
        dst[128] = final.peak;
        dst[129] = final.mass;
    }
}

kernel void am_yue2_ar_merge_attention(const device float* partial [[buffer(14)]],
    device bfloat4* out [[buffer(13)]], constant AMYue2ArAttention* params [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    using namespace yue2_ar;
    const auto p = params[group.z];
    const auto src = partial + p.partial_offset + group.x * p.splits * AM_YUE2_AR_PARTIAL_WIDTH;
    float peak = -INFINITY;
    for (uint s = 0; s < p.splits; ++s)
        peak = max(peak, src[s * AM_YUE2_AR_PARTIAL_WIDTH + 128]);
    float mass = 0;
    float4 value = 0;
    for (uint s = 0; s < p.splits; ++s) {
        const auto row = src + s * AM_YUE2_AR_PARTIAL_WIDTH;
        const float w = exp(row[128] - peak);
        mass += w * row[129];
        value += w * float4(row[4 * lane], row[4 * lane + 1], row[4 * lane + 2], row[4 * lane + 3]);
    }
    out[(group.z * nq + group.x) * vectors + lane] = bfloat4(value / mass);
}

kernel void am_yue2_ar_swiglu(const device float4* gate [[buffer(0)]],
    const device float4* up [[buffer(1)]], device bfloat4* ff [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint width = AM_YUE2_AR_FF / 4;
    for (uint i = tid; i < width; i += 128) {
        const uint j = row * width + i;
        const float4 g = gate[j];
        ff[j] = bfloat4((g / (1.0f + exp(-g))) * up[j]);
    }
}

template <uint Rows>
inline void ar_gate_up(const device bfloat4* x, const device bfloat4* gate,
    const device bfloat4* up, device bfloat* out, uint col, uint lane) {
    constexpr uint width = AM_YUE2_AR_HIDDEN / 4;
    float g[Rows] = {}, u[Rows] = {};
    am_dot_bf16_2048<Rows>(x, gate + col * width, g, lane);
    am_dot_bf16_2048<Rows>(x, up + col * width, u, lane);
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        const float gate_value = simd_sum(g[r]);
        const float up_value = simd_sum(u[r]);
        if (lane == 0) out[r * AM_YUE2_AR_FF + col] = bfloat((gate_value / (1.0f + exp(-gate_value))) * up_value);
    }
}

kernel void am_yue2_ar_gate_up(const device bfloat4* x [[buffer(0)]],
    const device bfloat4* gate [[buffer(1)]], const device bfloat4* up [[buffer(2)]],
    device bfloat* out [[buffer(3)]], constant uint& rows [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint col = group * 4 + sg;
    switch (rows) {
        case 1: ar_gate_up<1>(x, gate, up, out, col, lane); break;
        case 2: ar_gate_up<2>(x, gate, up, out, col, lane); break;
        case 3: ar_gate_up<3>(x, gate, up, out, col, lane); break;
    }
}
