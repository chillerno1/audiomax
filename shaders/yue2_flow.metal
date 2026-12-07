#include "yue2_flow_abi.h"

namespace yue2_flow {
constant constexpr uint H = AM_YUE2_AR_HIDDEN;
constant constexpr uint D = AM_YUE2_AR_HEAD_DIM;
constant constexpr uint Q = AM_YUE2_AR_Q_HEADS;
constant constexpr uint KV = AM_YUE2_AR_KV_HEADS;
constant constexpr uint BQ = AM_YUE2_FLOW_QUERIES_PER_SIMD;
constant constexpr uint simds = AM_YUE2_FLOW_ATTN_SIMDS;
constant constexpr uint BK = 32;
}

kernel void am_yue2_flow_positions(device float2* table [[buffer(0)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    using namespace yue2_flow;
    for (uint j = tid; j < H / 2; j += 128) {
        const float angle = float(row) * exp(float(2 * j) * (-9.210340371976184f / H));
        float cosine;
        const float sine = sincos(angle, cosine);
        table[row * (H / 2) + j] = float2(sine, cosine);
    }
}

kernel void am_yue2_flow_silu(const device float4* x [[buffer(0)]],
    device bfloat4* out [[buffer(1)]], uint tid [[thread_index_in_threadgroup]]) {
    for (uint i = tid; i < AM_YUE2_AR_HIDDEN / 4; i += 128) {
        const float4 value = x[i];
        out[i] = bfloat4(value / (1.0f + exp(-value)));
    }
}

kernel void am_yue2_flow_condition(device float4* state [[buffer(0)]],
    const device float4* positions [[buffer(1)]], const device float4* time [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    using namespace yue2_flow;
    for (uint i = tid; i < H / 4; i += 128) {
        const uint j = row * (H / 4) + i;
        state[j] = (state[j] + time[i]) + positions[j];
    }
}

kernel void am_yue2_flow_rope(const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]], const device bfloat4* v [[buffer(2)]],
    const device bfloat* qw [[buffer(3)]], const device bfloat* kw [[buffer(4)]],
    device half* queries [[buffer(5)]], device half* keys [[buffer(6)]], device half4* values [[buffer(7)]],
    constant AMYue2FlowAttention& p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    using namespace yue2_flow;
    const bool is_k = group.x >= Q;
    const uint head = is_k ? group.x - Q : group.x;
    const uint src = (group.y * (is_k ? KV : Q) + head) * D;
    const auto x = (is_k ? k : q) + src;
    const auto w = is_k ? kw : qw;
    const uint a = 2 * lane;
    const float4 input = float4(x[a], x[a + 1], x[a + D / 2], x[a + D / 2 + 1]);
    const float inv = yue2::rms_inverse(simd_sum(dot(input, input)), D, 1e-6f);
    const float4 n = (input * inv) * float4(float(w[a]), float(w[a + 1]), float(w[a + D / 2]), float(w[a + D / 2 + 1]));
    const uint position = p.prefix_rows + group.y;
    const float2 lo = yue2::rope_pair(n.xz, a, D, position, 1000000.0f);
    const float2 hi = yue2::rope_pair(n.yw, a + 1, D, position, 1000000.0f);
    const uint dst = (head * p.rows + group.y) * D;
    auto out = (is_k ? keys : queries) + dst;
    out[a] = half(lo.x);
    out[a + D / 2] = half(lo.y);
    out[a + 1] = half(hi.x);
    out[a + D / 2 + 1] = half(hi.y);
    if (is_k) values[dst / 4 + lane] = half4(v[src / 4 + lane]);
}

namespace yue2_flow {

// As in DiT, four SIMDgroups reuse one K/V tile. Two contiguous Q heads
// share each KV head, so the same tile serves both heads even for short clips.
using DeviceHead = tensor<device half, dextents<int, 2>, tensor_inline>;
using KvTile = tensor<threadgroup half, extents<int, D, BK>, tensor_inline>;
constant constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);
constant constexpr auto pv_desc = matmul2d_descriptor(BQ, D, BK, false, false, false,
    matmul2d_descriptor::mode::multiply_accumulate);
using QK = matmul2d<qk_desc, execution_simdgroup>;
using PV = matmul2d<pv_desc, execution_simdgroup>;
using Prob = decltype(PV{}.template get_left_input_cooperative_tensor<half, half, float>());
using Output = decltype(PV{}.template get_destination_cooperative_tensor<Prob, KvTile, float>());

struct Softmax {
    float2 peak = -INFINITY;
    float2 mass = 0;
};

inline void accumulate(DeviceHead q, KvTile keys, KvTile values, uint row, uint rows, uint count,
    thread Softmax& stats, thread Output& output) {
    using QueryTile = decltype(q.template slice<D, BQ>(0, 0));
    auto scores = QK{}.template get_destination_cooperative_tensor<QueryTile, KvTile, float>();
    #pragma unroll
    for (uint i = 0; i < scores.get_capacity(); ++i) scores[i] = 0;
    if (row + BQ <= rows) {
        auto tile = q.template slice<D, BQ>(0, row);
        QK{}.run(tile, keys, scores);
    } else {
        auto tile = q.slice(0, row);
        QK{}.run(tile, keys, scores);
    }

    // Each lane holds four columns from each of two rows per 16x16 fragment.
    // XOR 1 and XOR 8 select the other lanes that hold columns for those rows.
    float2 peak = stats.peak;
    #pragma unroll
    for (uint i = 0; i < scores.get_capacity(); ++i) {
        const uint col = scores.get_multidimensional_index(i)[0];
        const uint r = (i % 8) / 4;
        scores[i] = col < count ? scores[i] * (0.08838834764831845f * M_LOG2E_F) : -INFINITY;
        peak[r] = max(peak[r], scores[i]);
    }
    peak = max(peak, simd_shuffle_xor(peak, 1));
    peak = max(peak, simd_shuffle_xor(peak, 8));
    const float2 carry = fast::exp2(stats.peak - peak);
    stats.peak = peak;

    auto probabilities = PV{}.template get_left_input_cooperative_tensor<half, half, float>();
    float2 mass = 0;
    #pragma unroll
    for (uint i = 0; i < scores.get_capacity(); ++i) {
        const uint r = (i % 8) / 4;
        const float weight = fast::exp2(scores[i] - peak[r]);
        mass[r] += weight;
        probabilities[i] = half(weight);
    }
    mass += simd_shuffle_xor(mass, 1);
    mass += simd_shuffle_xor(mass, 8);
    stats.mass = stats.mass * carry + mass;
    #pragma unroll
    for (uint i = 0; i < output.get_capacity(); ++i) output[i] *= carry[(i % 8) / 4];
    PV{}.run(probabilities, values, output);
}

}

kernel void am_yue2_flow_attention(device half* queries [[buffer(0)]],
    const device half4* prefix_k [[buffer(1)]], const device half4* prefix_v [[buffer(2)]],
    const device half4* local_k [[buffer(3)]], const device half4* local_v [[buffer(4)]],
    device bfloat* out [[buffer(5)]], constant AMYue2FlowAttention& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    using namespace yue2_flow;
    const uint head = group.y;
    const uint rows = 2 * p.rows;
    const uint qrow = (group.x * simds + simd) * BQ;
    const DeviceHead q(queries + head * rows * D, dextents<int, 2>(D, rows));
    threadgroup half4 keys[BK * D / 4], values[BK * D / 4];
    Softmax stats;
    Output output = PV{}.template get_destination_cooperative_tensor<Prob, KvTile, float>();
    #pragma unroll
    for (uint i = 0; i < output.get_capacity(); ++i) output[i] = 0;

    // The borrowed prefix stays in its capacity-strided AR buffer. Walk the
    // two regions with the same softmax state, staging one tile at a time.
    for (uint region = 0; region < 2; ++region) {
        const bool prefix = region == 0;
        const uint length = prefix ? p.prefix_rows : p.rows;
        const uint stride = prefix ? KV : 1;
        const uint first = head * (prefix ? 1 : p.rows);
        const auto k = prefix ? prefix_k : local_k;
        const auto v = prefix ? prefix_v : local_v;
        for (uint start = 0; start < length; start += BK) {
            const uint count = min(BK, length - start);
            for (uint i = tid; i < BK * D / 4; i += 32 * simds) {
                const uint row = i / (D / 4);
                const uint idx = (first + (start + row) * stride) * (D / 4) + i % (D / 4);
                keys[i] = row < count ? k[idx] : half4(0);
                values[i] = row < count ? v[idx] : half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (qrow < rows)
                accumulate(q, KvTile(reinterpret_cast<threadgroup half*>(keys), extents<int, D, BK>()),
                    KvTile(reinterpret_cast<threadgroup half*>(values), extents<int, D, BK>()),
                    qrow, rows, count, stats, output);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (uint i = 0; i < output.get_capacity(); ++i) {
        const auto idx = output.get_multidimensional_index(i);
        const uint row = qrow + idx[1];
        if (row < rows) {
            const uint qhead = 2 * head + row / p.rows;
            const uint frame = row % p.rows;
            out[(frame * Q + qhead) * D + idx[0]] = bfloat(output[i] / stats.mass[(i % 8) / 4]);
        }
    }
}

kernel void am_yue2_flow_swiglu(const device float4* gate [[buffer(0)]],
    const device float4* up [[buffer(1)]], device bfloat4* out [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint width = AM_YUE2_AR_FF / 4;
    for (uint i = tid; i < width; i += 128) {
        const uint j = row * width + i;
        const float4 g = gate[j];
        out[j] = bfloat4((g / (1.0f + exp(-g))) * up[j]);
    }
}
