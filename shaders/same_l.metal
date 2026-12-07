#include "same_l_abi.h"
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

namespace same_l {
using namespace metal;

using namespace mpp::tensor_ops;

// Replays MLX's relaxed float matmul and its partitioned summation on Ultra.
// The strict codec uses the shared am_gemm_f32 pipeline.
[[host_name("am_same_l_gemm_mlx")]]
kernel void am_same_l_gemm_mlx(
    device float* a_data [[buffer(0)]], device float* b_data [[buffer(1)]],
    device float* c [[buffer(2)]], const device float* bias [[buffer(3)]],
    constant AMGemmParams& p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    #pragma clang fp reassociate(off)
    constexpr uint tile = 32;
    constexpr uint step = 16;
    const uint m = group.y * 64 + (simd >> 1) * tile;
    const uint n = group.x * 64 + (simd & 1) * tile;
    if (m >= p.M || n >= p.N) return;

    auto a = tensor<device float, dextents<int, 2>, tensor_inline>(a_data, dextents<int, 2>(p.K, p.M));
    auto b = tensor<device float, dextents<int, 2>, tensor_inline>(b_data, dextents<int, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(
        tile, tile, step, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using Tile = decltype(a.template slice<step, tile>(0, 0));
    auto result = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
    #pragma unroll
    for (uint16_t i = 0; i < result.get_capacity(); ++i) result[i] = 0.0f;

    const uint extent = max(p.M, p.N);
    const bool split = p.K >= 3 * extent || (extent <= 1024 && p.K > 2 * extent);
    const uint partition = !split ? p.K : p.K <= 1024 ? p.K / 2 :
        p.K <= 2048 ? 1024 : p.K <= 4096 || extent <= 2048 ? 2048 : 4096;
    for (uint start = 0; start < p.K; start += partition) {
        auto partial = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
        #pragma unroll
        for (uint16_t i = 0; i < partial.get_capacity(); ++i) partial[i] = 0.0f;
        const uint end = min(start + partition, p.K);
        for (uint k = start; k < end; k += step) {
            if (p.M - m >= tile && p.N - n >= tile) {
                auto sa = a.template slice<step, tile>(k, m);
                auto sb = b.template slice<step, tile>(k, n);
                op.run(sa, sb, partial);
            } else {
                auto sa = a.slice(k, m);
                auto sb = b.slice(k, n);
                op.run(sa, sb, partial);
            }
        }
        #pragma unroll
        for (uint16_t i = 0; i < partial.get_capacity(); ++i) result[i] += partial[i];
    }

    #pragma unroll
    for (uint16_t i = 0; i < result.get_capacity(); ++i) {
        auto index = result.get_multidimensional_index(i);
        uint col = n + index[0];
        uint row = m + index[1];
        if (col < p.N && row < p.M) {
            size_t offset = size_t(row) * p.N + col;
            float value = result[i];
            if (p.flags & AM_GEMM_BIAS) value += bias[col];
            if (p.flags & AM_GEMM_RESIDUAL) value += c[offset];
            c[offset] = value;
        }
    }
}

constant uint dim = AM_SAME_L_DIM;
constant uint head_dim = AM_SAME_L_HEAD_DIM;
constant uint rope_half = AM_SAME_L_ROPE_DIMS / 2;
constant uint ff_inner = AM_SAME_L_FF_INNER;
constant uint stride = AM_SAME_L_STRIDE;
constant uint group_size = AM_SAME_L_SUB_CHUNK_SIZE;

[[host_name("am_same_l_input")]]
kernel void am_same_l_input(
    const device float* input [[buffer(0)]], device float* output [[buffer(1)]],
    const device float* running_std [[buffer(2)]], constant AMSameLLayout& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.rows * p.channels) return;
    const uint row = i / p.channels, col = i % p.channels;
    output[i] = input[col * p.channel_stride + p.start + row] * running_std[0];
}

[[host_name("am_same_l_encoder_input")]]
kernel void am_same_l_encoder_input(
    const device float* input [[buffer(0)]], device float* output [[buffer(1)]],
    constant AMSameLLayout& p [[buffer(2)]], uint i [[thread_position_in_grid]]
) {
    if (i >= p.rows * p.channels) return;
    output[i] = input[(i % p.channels) * p.rows + i / p.channels];
}

[[host_name("am_same_l_interleave")]]
kernel void am_same_l_interleave(
    const device float* input [[buffer(0)]], const device float* new_token [[buffer(1)]],
    device float* output [[buffer(2)]], constant uint& tokens [[buffer(3)]],
    constant uint& encode [[buffer(4)]], uint i [[thread_position_in_grid]]
) {
    if (i >= tokens * dim) return;
    const uint token = i / dim, col = i % dim, slot = token % group_size;
    const uint group = token / group_size;
    const bool insert = encode ? slot == stride : slot != 0;
    output[i] = insert ? new_token[col] : input[(encode ? group * stride + slot : group) * dim + col];
}

[[host_name("am_same_l_select")]]
kernel void am_same_l_select(
    const device float* input [[buffer(0)]], device float* output [[buffer(1)]],
    constant uint& rows [[buffer(2)]], constant uint& encode [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= rows * dim) return;
    const uint row = i / dim, col = i % dim;
    const uint token = encode ? row * group_size + stride : row / stride * group_size + row % stride + 1;
    output[i] = input[token * dim + col];
}

[[host_name("am_same_l_output")]]
kernel void am_same_l_output(
    const device float* input [[buffer(0)]], device float* output [[buffer(1)]],
    constant AMSameLLayout& p [[buffer(2)]], uint i [[thread_position_in_grid]]
) {
    if (i >= p.keep_rows * p.channels) return;
    const uint row = i / p.channels, col = i % p.channels;
    output[col * p.channel_stride + p.start + row] = input[(p.keep_from + row) * p.channels + col];
}

[[host_name("am_same_l_encoder_output")]]
kernel void am_same_l_encoder_output(
    const device float* input [[buffer(0)]], device float* output [[buffer(1)]],
    const device float* scale [[buffer(2)]], const device float* bias [[buffer(3)]],
    const device float* running_std [[buffer(4)]], constant AMSameLLayout& p [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    #pragma clang fp contract(off)
    if (i >= p.rows * p.channels) return;
    const uint row = i / p.channels, col = i % p.channels;
    output[col * p.rows + row] = precise::divide(input[i] * scale[col] + bias[col], running_std[0]);
}

inline float am_same_l_dyt_value(float x, float alpha, float gamma, float beta) {
    #pragma clang fp contract(off)
    return gamma * precise::tanh(alpha * x) + beta;
}

template <uint dim>
inline void dyt_impl(
    const device float* input, device float* output,
    const device float* alpha, const device float* gamma,
    const device float* beta, constant uint& tokens,
    uint i
) {
    if (i >= tokens * dim) return;
    const uint col = i % dim;
    output[i] = am_same_l_dyt_value(input[i], alpha[0], gamma[col], beta[col]);
}

[[host_name("am_same_l_dyt")]]
kernel void am_same_l_dyt(
    const device float* input [[buffer(0)]], device float* output [[buffer(1)]],
    const device float* alpha [[buffer(2)]], const device float* gamma [[buffer(3)]],
    const device float* beta [[buffer(4)]], constant uint& tokens [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    dyt_impl<AM_SAME_L_DIM>(input, output, alpha, gamma, beta, tokens, i);
}

[[host_name("am_same_l_rope_table")]]
kernel void am_same_l_rope_table(
    device float2* rope [[buffer(0)]], constant uint& tokens [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= tokens * rope_half) return;
    constexpr float log2_theta = 13.28771237954945f; // log2(10000)
    const float freq = exp2(-float(i % rope_half) / float(rope_half) * log2_theta);
    const float phase = float(i / rope_half) * freq;
    rope[i] = float2(fast::cos(phase), fast::sin(phase));
}

template <uint dim, uint heads, uint rope_period>
inline void qk_impl(
    device float* qkv, const device float2* rope,
    const device float* qa, const device float* qg,
    const device float* qb, const device float* ka,
    const device float* kg, const device float* kb,
    constant uint& tokens, uint i
) {
    constexpr uint pairs = head_dim / 2;
    if (i >= tokens * 4 * dim / 2) return;
    const uint token = i / (4 * dim / 2), component = (i / (dim / 2)) % 4;
    const uint head = i / pairs % heads, pair = i % pairs;
    const uint qkv_component = component + uint(component >= 2);
    const bool is_q = (component % 2) == 0;
    const device float* gamma = is_q ? qg : kg;
    const device float* beta = is_q ? qb : kb;
    const float alpha = is_q ? qa[0] : ka[0];
    const bool rotate = pair < rope_half;
    const uint lo = rotate ? pair : 2 * pair, hi = lo + (rotate ? rope_half : 1);
    const uint base = (token * 5 + qkv_component) * dim + head * head_dim;
    const float x = am_same_l_dyt_value(qkv[base + lo], alpha, gamma[lo], beta[lo]);
    const float y = am_same_l_dyt_value(qkv[base + hi], alpha, gamma[hi], beta[hi]);
    if (rotate) {
        const float2 cs = rope[(token % rope_period) * rope_half + pair];
        qkv[base + lo] = x * cs.x - y * cs.y;
        qkv[base + hi] = x * cs.y + y * cs.x;
    } else {
        qkv[base + lo] = x;
        qkv[base + hi] = y;
    }
}

[[host_name("am_same_l_qk")]]
kernel void am_same_l_qk(
    device float* qkv [[buffer(0)]], const device float2* rope [[buffer(1)]],
    const device float* qa [[buffer(2)]], const device float* qg [[buffer(3)]],
    const device float* qb [[buffer(4)]], const device float* ka [[buffer(5)]],
    const device float* kg [[buffer(6)]], const device float* kb [[buffer(7)]],
    constant uint& tokens [[buffer(8)]], uint i [[thread_position_in_grid]]
) {
    qk_impl<AM_SAME_L_DIM, AM_SAME_L_NUM_HEADS, (1u << 31)>(qkv, rope, qa, qg, qb, ka, kg, kb, tokens, i);
}

// A SIMD group shares one query. All 17 queries reuse each K1/K2/V tile.
[[host_name("am_same_l_swa")]]
kernel void am_same_l_swa(
    const device float2* qkv [[buffer(0)]], device float2* output [[buffer(1)]],
    constant uint& tokens [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint q [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint pairs = head_dim / 2;
    constexpr uint row = dim / 2;
    constexpr uint tile_elements = group_size * pairs;
    threadgroup float2 keys1[tile_elements], keys2[tile_elements], values[tile_elements];
    const uint head = group.y * pairs;
    const uint query_token = group.x * group_size + q;
    const float2 query1 = qkv[query_token * 5 * row + head + lane] * 0.125f;
    const float2 query2 = qkv[(query_token * 5 + 3) * row + head + lane] * 0.125f;
    float max1 = -INFINITY, max2 = -INFINITY, sum1 = 0, sum2 = 0;
    float2 out1 = 0, out2 = 0;

    const int window_start = int(group.x * group_size) - int(group_size);
    const int first_tile = max(0, -window_start);
    const int end = min(int(3 * group_size), int(tokens) - window_start);
    for (int tile = first_tile; tile < end; tile += group_size) {
        const uint kv = uint(window_start + tile) + tid / pairs;
        const uint base = kv * 5 * row + head + tid % pairs;
        keys1[tid] = qkv[base + row];
        values[tid] = qkv[base + 2 * row];
        keys2[tid] = qkv[base + 4 * row];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // With one group, the middle tile contains exactly the full sequence.
        const int begin = max(0, int(q) - tile);
        const int limit = min(int(group_size), int(q + 2 * group_size + 1) - tile);
        for (int j = begin; j < limit; ++j) {
            const uint at = uint(j) * pairs + lane;
            const float s1 = simd_sum(dot(query1, keys1[at]));
            const float s2 = simd_sum(dot(query2, keys2[at]));
            const float next1 = max(max1, s1), next2 = max(max2, s2);
            const float old1 = fast::exp(max1 - next1), old2 = fast::exp(max2 - next2);
            const float w1 = fast::exp(s1 - next1), w2 = fast::exp(s2 - next2);
            const float2 value = values[at];
            sum1 = fma(sum1, old1, w1);
            sum2 = fma(sum2, old2, w2);
            out1 = fma(out1, old1, w1 * value);
            out2 = fma(out2, old2, w2 * value);
            max1 = next1;
            max2 = next2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    output[query_token * row + head + lane] = out1 / sum1 - out2 / sum2;
}

struct GateActivation {
    bool sinusoidal;

    float operator()(float gate) const {
        #pragma clang fp contract(off)
        if (sinusoidal)
            return precise::sin(gate * M_PI_F);
        const float tail = precise::divide(1.0f, 1.0f + precise::exp(abs(gate)));
        return gate * (gate < 0.0f ? tail : 1.0f - tail);
    }
};

#define AM_SAME_L_GLU_PROJ(name, step, relaxed) \
[[host_name(#name)]] \
kernel void name(device float* input [[buffer(0)]], device float* weights [[buffer(1)]], \
    device float* out [[buffer(2)]], const device float* bias [[buffer(3)]], \
    constant uint& rows [[buffer(4)]], constant uint& sinusoidal [[buffer(5)]], \
    uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]]) { \
    am_gemm_glu<float, AM_SAME_L_DIM, AM_SAME_L_FF_INNER, step, relaxed>( \
        input, weights, out, bias, rows, group, simd, GateActivation{bool(sinusoidal)}); \
}

AM_SAME_L_GLU_PROJ(am_same_l_glu_proj_fp32, 64, false)
AM_SAME_L_GLU_PROJ(am_same_l_glu_proj_fast, 16, true)
#undef AM_SAME_L_GLU_PROJ

// The MLX GPU fixtures use relaxed float matrix products. One workgroup
// cooperatively loads each valid 32-key tile once for both differential paths.
template <bool Transpose>
struct Matmul16 {
    static constexpr constant auto desc = matmul2d_descriptor(
        16, 32, 16, false, Transpose, true, matmul2d_descriptor::mode::multiply_accumulate);
    using Op = matmul2d<desc, execution_simdgroup>;
    using Left = decltype(Op{}.template get_left_input_cooperative_tensor<float, float, float>());
    using Right = decltype(Op{}.template get_right_input_cooperative_tensor<float, float, float>());
};

// One lane holds four columns of each of two rows in a 16x16 fragment.
inline uint2 fragment_pos(uint lane, uint element) {
    return uint2(((lane & 1) + ((lane >> 2) & 2)) * 4 + (element & 3),
                 ((lane >> 1) & 3) + ((lane >> 2) & 4) + (element >> 2) * 8);
}

template <uint dim, uint group_size, uint Threads, bool Chunked>
inline void attention_mlx(const device float* qkv, device float* output, uint tokens,
    uint2 group, uint tid, uint simd, uint lane,
    threadgroup float* k1, threadgroup float* k2, threadgroup float* v, threadgroup float* first) {
    #pragma clang fp reassociate(off) contract(off)
    using QK = Matmul16<true>;
    using PV = Matmul16<false>;
    constexpr uint key_tile = 32;
    constexpr uint window = Chunked ? group_size : 3 * group_size;
    const uint head = group.y * head_dim;
    const uint query_base = group.x * group_size;
    const uint q_start = (simd / 2) * 16;
    const bool second = (simd & 1) != 0;
    const bool single = Chunked || tokens == group_size;
    const int kv_start = Chunked ? int(query_base) : single ? 0 : int(query_base) - int(group_size);
    const uint window_len = single ? group_size : window;
    const threadgroup float* keys = second ? k2 : k1;
    const float min_score = -FLT_MAX;
    float2 running_max = min_score, running_sum = 0;

    float accum[2][16];
    const QK::Op qk_op;
    const PV::Op pv_op;
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        accum[0][i] = accum[1][i] = 0.0f;
    }

    for (uint start = 0; start < window_len; start += key_tile) {
        const int first_key = kv_start + int(start);
        const uint valid_from = uint(max(0, -first_key));
        const uint valid_to = min(min(key_tile, window_len - start), uint(int(tokens) - first_key));
        for (uint i = tid + valid_from * head_dim; i < valid_to * head_dim; i += Threads) {
            const uint base = (uint(first_key + int(i / head_dim)) * 5) * dim + head + i % head_dim;
            k1[i] = qkv[base + dim];
            k2[i] = qkv[base + 4 * dim];
            v[i] = qkv[base + 2 * dim];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto score = qk_op.get_destination_cooperative_tensor<QK::Left, QK::Right, float>();
        #pragma unroll
        for (uint i = 0; i < 16; ++i) score[i] = 0;
        #pragma unroll
        for (uint d = 0; d < head_dim; d += 16) {
            auto q = qk_op.get_left_input_cooperative_tensor<float, float, float>();
            auto k = qk_op.get_right_input_cooperative_tensor<float, float, float>();
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                const uint2 pos = fragment_pos(lane, i);
                const uint query = q_start + pos.y;
                const uint base = ((query_base + query) * 5 + (second ? 3 : 0)) * dim + head;
                q[i] = query < group_size ? qkv[base + d + pos.x] : 0.0f;
                const uint j = pos.y;
                k[i] = j >= valid_from && j < valid_to ? keys[j * head_dim + d + pos.x] : 0.0f;
                k[i + 8] = j + 16 >= valid_from && j + 16 < valid_to ? keys[(j + 16) * head_dim + d + pos.x] : 0.0f;
            }
            qk_op.run(q, k, score);
        }

        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            const uint2 pos = fragment_pos(lane, i % 8);
            const uint j = pos.x + (i / 8) * 16, q = q_start + pos.y;
            const uint w = j + start;
            const bool valid = j >= valid_from && j < valid_to &&
                (single || (w >= q && w <= q + 2 * group_size));
            score[i] = valid ? score[i] * (0.125f * M_LOG2E_F) : min_score;
        }

        float2 next_max = running_max;
        #pragma unroll
        for (uint half_tile = 0; half_tile < 2; ++half_tile) {
            #pragma unroll
            for (uint r = 0; r < 2; ++r) {
                const uint i = half_tile * 8 + r * 4;
                float m = max(max(score[i], score[i + 1]), max(score[i + 2], score[i + 3]));
                m = max(m, simd_shuffle_xor(m, 1));
                m = max(m, simd_shuffle_xor(m, 8));
                next_max[r] = max(next_max[r], m);
            }
        }
        const float2 carry = fast::exp2(running_max - next_max);
        running_max = next_max;
        running_sum *= carry;
        #pragma unroll
        for (uint half_tile = 0; half_tile < 2; ++half_tile) {
            #pragma unroll
            for (uint r = 0; r < 2; ++r) {
                const uint i = half_tile * 8 + r * 4;
                #pragma unroll
                for (uint c = 0; c < 4; ++c)
                    score[i + c] = fast::exp2(score[i + c] - next_max[r]);
                float sum = (score[i] + score[i + 1]) + (score[i + 2] + score[i + 3]);
                sum += simd_shuffle_xor(sum, 1);
                sum += simd_shuffle_xor(sum, 8);
                running_sum[r] += sum;
            }
        }

        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            #pragma unroll
            for (uint i = 0; i < 16; ++i) accum[h][i] *= carry[(i % 8) / 4];
            auto out = pv_op.get_destination_cooperative_tensor<PV::Left, PV::Right, float>();
            #pragma unroll
            for (uint i = 0; i < 16; ++i) out[i] = accum[h][i];
            #pragma unroll
            for (uint half_tile = 0; half_tile < 2; ++half_tile) {
                auto p = pv_op.get_left_input_cooperative_tensor<float, float, float>();
                auto value = pv_op.get_right_input_cooperative_tensor<float, float, float>();
                #pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    const uint2 pos = fragment_pos(lane, i);
                    const uint j = half_tile * 16 + pos.y;
                    const uint col = h * 32 + pos.x;
                    p[i] = score[i + half_tile * 8];
                    value[i] = j >= valid_from && j < valid_to ? v[j * head_dim + col] : 0.0f;
                    value[i + 8] = j >= valid_from && j < valid_to ? v[j * head_dim + col + 16] : 0.0f;
                }
                pv_op.run(p, value, out);
            }
            #pragma unroll
            for (uint i = 0; i < 16; ++i) accum[h][i] = out[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float2 reciprocal = precise::divide(float2(1.0f), running_sum);
    #pragma unroll
    for (uint h = 0; h < 2; ++h) {
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            const uint2 pos = fragment_pos(lane, i % 8);
            const uint q = q_start + pos.y, col = h * 32 + (i / 8) * 16 + pos.x;
            accum[h][i] *= reciprocal[(i % 8) / 4];
            if (!second && q < group_size) first[q * head_dim + col] = accum[h][i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (second) {
        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                const uint2 pos = fragment_pos(lane, i % 8);
                const uint q = q_start + pos.y, col = h * 32 + (i / 8) * 16 + pos.x;
                if (q < group_size)
                    output[(query_base + q) * dim + head + col] = first[q * head_dim + col] - accum[h][i];
            }
        }
    }
}

[[host_name("am_same_l_swa_mlx")]]
kernel void am_same_l_swa_mlx(
    const device float* qkv [[buffer(0)]], device float* output [[buffer(1)]],
    constant uint& tokens [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float k1[32 * head_dim], k2[32 * head_dim], v[32 * head_dim], first[group_size * head_dim];
    attention_mlx<AM_SAME_L_DIM, AM_SAME_L_SUB_CHUNK_SIZE, 128, false>(qkv, output, tokens, group, tid, simd, lane, k1, k2, v, first);
}

} // namespace same_l
