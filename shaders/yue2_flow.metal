#include "yue2_flow_abi.h"

namespace yue2_flow {
constant constexpr uint H = AM_YUE2_AR_HIDDEN;
constant constexpr uint D = AM_YUE2_AR_HEAD_DIM;
constant constexpr uint Q = AM_YUE2_AR_Q_HEADS;
constant constexpr uint KV = AM_YUE2_AR_KV_HEADS;
constant constexpr uint BQ = AM_YUE2_FLOW_QUERIES_PER_SIMD;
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
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.y * 4 + sg;
    if (row >= p.rows) return;
    using namespace yue2_flow;
    const bool is_k = group.x >= Q;
    const uint head = is_k ? group.x - Q : group.x;
    const uint src = (row * (is_k ? KV : Q) + head) * D;
    const auto x = (is_k ? k : q) + src;
    const auto w = is_k ? kw : qw;
    const uint a = 2 * lane;
    const auto x2 = reinterpret_cast<const device bfloat2*>(x);
    const float4 input = float4(float2(x2[lane]), float2(x2[lane + D / 4]));
    const float inv = yue2::rms_inverse(simd_sum(dot(input, input)), D, 1e-6f);
    const float4 n = (input * inv) * float4(float(w[a]), float(w[a + 1]), float(w[a + D / 2]), float(w[a + D / 2 + 1]));
    const uint position = p.prefix_rows + row;
    const float2 lo = yue2::rope_pair(n.xz, a, D, position, 1000000.0f);
    const float2 hi = yue2::rope_pair(n.yw, a + 1, D, position, 1000000.0f);
    const uint dst = (head * p.rows + row) * D;
    auto out = (is_k ? keys : queries) + dst;
    auto out2 = reinterpret_cast<device half2*>(out);
    out2[lane] = half2(lo.x, hi.x);
    out2[lane + D / 4] = half2(lo.y, hi.y);
    if (is_k) values[dst / 4 + lane] = half4(v[src / 4 + lane]);
}

namespace yue2_flow {

// Two adjacent Q heads share a KV head. Treat them as one sequence of query rows.
using DeviceHead = tensor<device half, dextents<int, 2>, tensor_inline>;
using KvTile = tensor<device half, extents<int, D, BK>, tensor_inline>;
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

template <bool Full, typename Tile>
inline void accumulate(DeviceHead q, Tile keys, Tile values, uint row, uint rows, uint count,
    thread Softmax& stats, thread Output& output) {
    using QueryTile = decltype(q.template slice<D, BQ>(0, 0));
    auto scores = QK{}.template get_destination_cooperative_tensor<QueryTile, Tile, float>();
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
        scores[i] = (Full || col < count) ? scores[i] * (0.08838834764831845f * M_LOG2E_F) : -INFINITY;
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

// Read one head from a strided row-major tensor, or a dense local head.
template <uint Heads>
inline void attend_region(DeviceHead q, device half* keys, device half* values, uint channel, uint length,
    uint row, uint rows, thread Softmax& stats, thread Output& output) {
    const DeviceHead k(keys, dextents<int, 2>(Heads * D, length));
    const DeviceHead v(values, dextents<int, 2>(Heads * D, length));
    uint start = 0;
    for (; start + BK <= length; start += BK)
        accumulate<true>(q, k.template slice<D, BK>(channel, start), v.template slice<D, BK>(channel, start),
            row, rows, BK, stats, output);
    if (start < length)
        accumulate<false>(q, k.slice(channel, start), v.slice(channel, start), row, rows, length - start, stats, output);
}

}

kernel void am_yue2_flow_attention(device half* queries [[buffer(0)]],
    device half* prefix_k [[buffer(1)]], device half* prefix_v [[buffer(2)]],
    device half* local_k [[buffer(3)]], device half* local_v [[buffer(4)]],
    device bfloat* out [[buffer(5)]], constant AMYue2FlowAttention& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]]) {
    using namespace yue2_flow;
    const uint head = group.y;
    const uint rows = 2 * p.rows;
    const uint qrow = group.x * BQ;
    const DeviceHead q(queries + head * rows * D, dextents<int, 2>(D, rows));

    Softmax stats;
    Output output = PV{}.template get_destination_cooperative_tensor<Prob, KvTile, float>();
    #pragma unroll
    for (uint i = 0; i < output.get_capacity(); ++i) output[i] = 0;

    attend_region<KV>(q, prefix_k, prefix_v, head * D, p.prefix_rows, qrow, rows, stats, output);
    attend_region<1>(q, local_k + head * p.rows * D, local_v + head * p.rows * D,
        0, p.rows, qrow, rows, stats, output);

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

kernel void am_gemm_bf16_swiglu(device bfloat* input [[buffer(0)]],
    device bfloat* gate_weight [[buffer(1)]], device bfloat* up_weight [[buffer(2)]],
    device bfloat* output [[buffer(3)]], constant uint& rows [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint K = AM_YUE2_AR_HIDDEN, N = AM_YUE2_AR_FF, Step = 128;
    static_assert(K % Step == 0 && N % 64 == 0);
    constexpr uint tile = 32;
    const uint m = group.y * 64 + (simd >> 1) * tile;
    const uint n = group.x * 64 + (simd & 1) * tile;
    if (m >= rows) return;

    auto a = tensor<device bfloat, dextents<int, 2>, tensor_inline>(input, dextents<int, 2>(K, rows));
    using Weights = tensor<device bfloat, extents<int, K, N>, tensor_inline>;
    Weights up(up_weight, extents<int, K, N>()), gates(gate_weight, extents<int, K, N>());
    constexpr auto desc = matmul2d_descriptor(tile, tile, Step, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using Tile = decltype(a.template slice<Step, tile>(0, 0));
    auto value = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
    auto gate = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
    #pragma unroll
    for (uint i = 0; i < value.get_capacity(); ++i) value[i] = gate[i] = 0;
    for (uint k = 0; k < K; k += Step) {
        auto wv = up.template slice<Step, tile>(k, n);
        auto wg = gates.template slice<Step, tile>(k, n);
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
            output[row * N + col] = bfloat((gate[i] / (1.0f + exp(-gate[i]))) * value[i]);
    }
}

// Adjacent column tiles target Q, K, then V in their original weight slices.
kernel void am_yue2_flow_qkv(device bfloat* input [[buffer(0)]], device bfloat* wq [[buffer(1)]],
    device bfloat* wk [[buffer(2)]], device bfloat* wv [[buffer(3)]], device bfloat* q [[buffer(4)]],
    device bfloat* k [[buffer(5)]], device bfloat* v [[buffer(6)]], constant uint& rows [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]]) {
    using namespace yue2_flow;
    constexpr uint width = KV * D;
    const bool query = group.x < H / 64;
    const bool value = group.x >= (H + width) / 64;
    group.x -= query ? 0 : (value ? (H + width) / 64 : H / 64);
    const AMGemmParams p = {rows, query ? H : width, H, 0};
    am_gemm_mpp<bfloat, bfloat, false, 32, 128>(input, query ? wq : (value ? wv : wk),
        query ? q : (value ? v : k), input, p, group, simd);
}
