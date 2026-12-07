#include "yue2_ar_abi.h"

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
    device half* cache_k [[buffer(5)]], device half4* cache_v [[buffer(6)]],
    constant AMYue2ArAttention& p [[buffer(7)]], device float* q_rot [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint d = AM_YUE2_AR_HEAD_DIM;
    constexpr uint nq = AM_YUE2_AR_Q_HEADS;
    constexpr uint nk = AM_YUE2_AR_KV_HEADS;
    const uint row = p.first_row + group.y;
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

kernel void am_yue2_ar_prefill_attention(const device float4* q [[buffer(0)]],
    const device half4* k [[buffer(1)]], const device half4* v [[buffer(2)]],
    device float4* out [[buffer(3)]], constant AMYue2ArAttention& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    using namespace yue2_ar;
    threadgroup float peaks[groups], masses[groups];
    threadgroup float4 values[groups * vectors];
    const uint slot = ((p.first_row + group.y) * nq + group.x) * vectors + lane;
    const auto local = attend(k, v, q[slot], group.x / 2, 0, p.position + group.y + 1, lane, sg);
    const auto final = merge_simds(local, peaks, masses, values, lane, sg);
    if (sg == 0) out[slot] = final.value / final.mass;
}

kernel void am_yue2_ar_split_attention(const device float4* q [[buffer(0)]],
    const device half4* k [[buffer(1)]], const device half4* v [[buffer(2)]],
    device float* partial [[buffer(3)]], constant AMYue2ArAttention& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    using namespace yue2_ar;
    threadgroup float peaks[groups], masses[groups];
    threadgroup float4 values[groups * vectors];
    const uint slot = (p.first_row * nq + group.x) * vectors + lane;
    const uint first = group.y * AM_YUE2_AR_SPLIT_ROWS;
    const uint end = min(first + AM_YUE2_AR_SPLIT_ROWS, p.position + 1);
    const auto local = attend(k, v, q[slot], group.x / 2, first, end, lane, sg);
    const auto final = merge_simds(local, peaks, masses, values, lane, sg);
    if (sg != 0) return;
    auto dst = partial + (group.x * p.splits + group.y) * AM_YUE2_AR_PARTIAL_WIDTH;
    for (uint i = 0; i < 4; ++i) dst[lane * 4 + i] = final.value[i];
    if (lane == 0) {
        dst[128] = final.peak;
        dst[129] = final.mass;
    }
}

kernel void am_yue2_ar_merge_attention(const device float* partial [[buffer(0)]],
    device float4* out [[buffer(1)]], constant AMYue2ArAttention& p [[buffer(2)]],
    uint head [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    using namespace yue2_ar;
    const auto src = partial + head * p.splits * AM_YUE2_AR_PARTIAL_WIDTH;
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
    out[(p.first_row * nq + head) * vectors + lane] = value / mass;
}

kernel void am_yue2_ar_swiglu(const device float4* gate [[buffer(0)]],
    const device float4* up [[buffer(1)]], device float4* ff [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint width = AM_YUE2_AR_FF / 4;
    for (uint i = tid; i < width; i += 128) {
        const uint j = row * width + i;
        const float4 g = gate[j];
        ff[j] = (g / (1.0f + exp(-g))) * up[j];
    }
}

kernel void am_yue2_ar_pack(const device float4* x [[buffer(0)]],
    device bfloat4* packed [[buffer(1)]], constant uint& width [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    for (uint i = tid; i < width / 4; i += 128) {
        const uint j = row * (width / 4) + i;
        packed[j] = bfloat4(x[j]);
    }
}
