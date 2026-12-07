#include "dit_abi.h"
#include "sa3_small_abi.h"

namespace am_dit {
constant constexpr uint E = AM_DIT_EMBED_DIM;
constant constexpr uint C = AM_DIT_IO_CHANNELS;
constant constexpr uint H = AM_DIT_NUM_HEADS;
constant constexpr uint D = AM_DIT_HEAD_DIM;
constant constexpr uint M = AM_DIT_NUM_MEMORY_TOKENS;
constant constexpr uint F = AM_DIT_FF_INNER;

inline half sigmoid(half x) {
    return half(1.0f / (1.0f + precise::exp(-float(x))));
}

inline half silu(half x) {
    return x * sigmoid(x);
}
}

kernel void am_dit_copy(constant half* in [[buffer(0)]], device half* out [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    out[i] = in[i];
}

kernel void am_dit_silu(const device half* in [[buffer(0)]], device half* out [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    out[i] = am_dit::silu(in[i]);
}

struct AMDitSilu {
    half operator()(half value) const { return am_dit::silu(value); }
};

template <uint E, uint F>
inline void am_dit_glu_proj_impl(device half* in, device half* weights,
    device half* out, const device half* bias,
    constant uint& rows, uint2 group,
    uint simd) {
    am_gemm_glu<half, E, F, 64, false>(in, weights, out, bias, rows, group, simd, AMDitSilu{});
}

#define AM_DIT_GLU_PROJ(name, E, F) \
kernel void name(device half* in [[buffer(0)]], device half* weights [[buffer(1)]], \
    device half* out [[buffer(2)]], const device half* bias [[buffer(3)]], \
    constant uint& rows [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]]) { \
    am_dit_glu_proj_impl<E, F>(in, weights, out, bias, rows, group, simd); \
}

kernel void am_dit_global(const device half* time [[buffer(0)]], const device half* pre [[buffer(1)]],
    device half* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = time[i] + pre[i];
}

// Modulation chunks are [scale, shift, gate] for self-attention and for FF.
template <uint E, bool GatedResidual, bool Local>
inline void am_dit_normalize(device half* x, const device half* weight, const device half* global,
    const device half* layer, device half* out, constant AMDitRows& p, const device half* proj,
    const device half* local, uint row, uint tid, uint lane, uint simd, threadgroup float* partial,
    threadgroup float& inverse) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    using namespace am_dit;
    constexpr uint reads = 4;
    constexpr uint simds = E / reads / 32;
    x += row * E;
    out += row * E;
    const uint batch = row / (p.latent + M);
    const uint pos = row % (p.latent + M);
    const uint col0 = tid * reads;
    global += batch * 6 * E;
    half4 input = *reinterpret_cast<const device half4*>(x + col0);
    if constexpr (GatedResidual || Local) {
        half4 delta = *reinterpret_cast<const device half4*>(proj + row * E + col0);
        if constexpr (GatedResidual) {
            const uint gate = 2 * E + col0;
            const half4 g = *reinterpret_cast<const device half4*>(global + gate)
                         + *reinterpret_cast<const device half4*>(layer + gate);
            #pragma unroll
            for (uint i = 0; i < reads; ++i) delta[i] *= sigmoid(half(1) - g[i]);
        }
        input += delta;
        if constexpr (Local) {
            if (pos >= M) {
                const uint local_row = (p.mode & AM_DIT_NORM_DENSE_LOCAL) ? batch * p.latent + pos - M : 0;
                input += *reinterpret_cast<const device half4*>(local + local_row * E + col0);
            }
        }
        *reinterpret_cast<device half4*>(x + col0) = input;
    }
    const uint mode = p.mode & AM_DIT_NORM_MODE_MASK;
    const uint off = (mode % 2) * 3 * E;
    global += off;
    layer += off;
    const float4 values = float4(input);
    float sum = 0;
    #pragma unroll
    for (uint i = 0; i < reads; ++i) sum = fma(values[i], values[i], sum);
    sum = simd_sum(sum);
    if (lane == 0) partial[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const float total = simd_sum(lane < simds ? partial[lane] : 0.0f);
        if (lane == 0) inverse = precise::rsqrt(total / float(E) + AM_DIT_NORM_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i = 0; i < reads; ++i) {
        const uint col = tid * reads + i;
        half v = half(values[i] * inverse) * weight[col];
        if (mode < 2) {
            const half scale = half(1) + half(global[col] + layer[col]);
            const half shift = global[E + col] + layer[E + col];
            v = half(v * scale) + shift;
        }
        out[col] = v;
    }
}

#define AM_DIT_NORM(name, E, residual, local_add) \
kernel void name(device half* x [[buffer(0)]], const device half* weight [[buffer(1)]], \
    const device half* global [[buffer(2)]], const device half* layer [[buffer(3)]], \
    device half* out [[buffer(4)]], constant AMDitRows& p [[buffer(5)]], \
    const device half* proj [[buffer(6)]], const device half* local [[buffer(7)]], \
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float partial[E / 4 / 32], inverse; \
    am_dit_normalize<E, residual, local_add>(x, weight, global, layer, out, p, proj, local, row, tid, lane, simd, partial, inverse); \
}

AM_DIT_NORM(am_dit_norm, am_dit::E, false, false)
AM_DIT_NORM(am_dit_norm_residual, am_dit::E, true, false)
AM_DIT_NORM(am_dit_norm_local, am_dit::E, false, true)


template <uint E>
inline void am_dit_residual_impl(device half* x, const device half* h,
    const device half* global, const device half* layer,
    constant AMDitRows& p, uint2 pos) {
    #pragma clang fp contract(off)
    using namespace am_dit;
    const uint i = pos.y * E + pos.x;
    half v = h[i];
    if (p.mode < 2) {
        const uint gate = (p.mode * 3 + 2) * E + pos.x;
        const half g = global[(pos.y / (p.latent + M)) * 6 * E + gate] + layer[gate];
        v *= sigmoid(half(1) - g);
    }
    x[i] += v;
}

#define AM_DIT_RESIDUAL(name, E) \
kernel void name(device half* x [[buffer(0)]], const device half* h [[buffer(1)]], \
    const device half* global [[buffer(2)]], const device half* layer [[buffer(3)]], \
    constant AMDitRows& p [[buffer(4)]], uint2 pos [[thread_position_in_grid]]) { \
    am_dit_residual_impl<E>(x, h, global, layer, p, pos); \
}

kernel void am_dit_transpose(const device half* in [[buffer(0)]], device half* out [[buffer(1)]],
    constant AMDitRows& p [[buffer(2)]], uint2 pos [[thread_position_in_grid]]) {
    using namespace am_dit;
    const uint row = pos.y % p.latent;
    const uint base = (pos.y / p.latent) * C * p.latent;
    const uint ct = base + pos.x * p.latent + row;
    const uint tc = pos.y * C + pos.x;
    if (p.mode) out[ct] = in[tc];
    else out[tc] = in[ct];
}

kernel void am_dit_conv_residual(const device half* in [[buffer(0)]], device half* out [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    out[i] += in[i];
}

template <uint E>
inline void am_dit_prepend_impl(const device half* in, const device half* memory,
    device half* out, constant AMDitRows& p,
    uint2 pos) {
    using namespace am_dit;
    const uint row = pos.y % (p.latent + M);
    out[pos.y * E + pos.x] = row < M ? memory[row * E + pos.x] : in[(pos.y - (pos.y / (p.latent + M) + 1) * M) * E + pos.x];
}

#define AM_DIT_PREPEND(name, E) \
kernel void name(const device half* in [[buffer(0)]], const device half* memory [[buffer(1)]], \
    device half* out [[buffer(2)]], constant AMDitRows& p [[buffer(3)]], \
    uint2 pos [[thread_position_in_grid]]) { \
    am_dit_prepend_impl<E>(in, memory, out, p, pos); \
}

template <uint E>
inline void am_dit_strip_impl(const device half* in, device half* out,
    constant AMDitRows& p, uint2 pos) {
    using namespace am_dit;
    const uint row = pos.y + (pos.y / p.latent + 1) * M;
    out[pos.y * E + pos.x] = in[row * E + pos.x];
}

#define AM_DIT_STRIP(name, E) \
kernel void name(const device half* in [[buffer(0)]], device half* out [[buffer(1)]], \
    constant AMDitRows& p [[buffer(2)]], uint2 pos [[thread_position_in_grid]]) { \
    am_dit_strip_impl<E>(in, out, p, pos); \
}

// Deinterleave into [branch, B, H, T, D]; normalize Q/K and rotate self Q/K.
template <uint E, uint H, bool Differential>
inline void am_dit_pack_impl(const device half* in, const device half* qnorm,
    const device half* knorm, device half* out,
    constant AMDitPack& p, uint3 group,
    uint lane, uint simd,
    uint3 grid) {
    using namespace am_dit;
    const uint bh = group.x * AM_DIT_PACK_HEADS_PER_GROUP + simd;
    const uint head = bh % H, batch = bh / H;
    const uint row = group.y, branch = group.z;
    const uint chunks = p.mode == 0 ? (Differential ? 5 : 3) : (p.mode == 1 ? (Differential ? 2 : 1) : (Differential ? 3 : 2));
    const uint base = ((batch * p.length + row) * chunks + branch) * E + head * D;
    const uint dst = ((branch * (grid.x * AM_DIT_PACK_HEADS_PER_GROUP) + bh) * p.length + row) * D;
    if ((p.mode == 0 && branch == 2) || (p.mode == 2 && branch == (Differential ? 2 : 1))) {
        out[dst + lane] = in[base + lane];
        out[dst + lane + 32] = in[base + lane + 32];
        return;
    }
    const device half* w = (p.mode == 2 || (p.mode == 0 && (branch == 1 || branch == 4))) ? knorm : qnorm;
    const float a = float(in[base + lane]), b = float(in[base + lane + 32]);
    float squares = 0;
    if (lane < D / 4) {
        const float4 values = float4(*reinterpret_cast<const device half4*>(in + base + lane * 4));
        #pragma unroll
        for (uint i = 0; i < 4; ++i) squares = fma(values[i], values[i], squares);
    }
    const float inv = precise::rsqrt(simd_sum(squares) / float(D) + AM_DIT_QK_NORM_EPS);
    const float norm = float(half(a * inv) * w[lane]);
    float result = norm;
    if (p.mode == 0) {
        constexpr uint pairs = AM_DIT_ROPE_DIMS / 2;
        const float angle = float(row) * fast::exp2(-float(lane % pairs) / float(pairs) * 13.287712379549449f);
        const float other = simd_shuffle_xor(norm, pairs);
        result = norm * fast::cos(angle) + (lane < pairs ? -other : other) * fast::sin(angle);
    }
    out[dst + lane] = half(result);
    out[dst + lane + 32] = half(b * inv) * w[lane + 32];
}

#define AM_DIT_PACK(name, E, H, diff) \
kernel void name(const device half* in [[buffer(0)]], const device half* qnorm [[buffer(1)]], \
    const device half* knorm [[buffer(2)]], device half* out [[buffer(3)]], \
    constant AMDitPack& p [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]], \
    uint3 grid [[threadgroups_per_grid]]) { \
    am_dit_pack_impl<E, H, diff>(in, qnorm, knorm, out, p, group, lane, simd, grid); \
}

namespace am_dit {
constant constexpr uint BQ = AM_DIT_ATTN_QUERIES_PER_SIMDGROUP;

using DeviceHead = tensor<device half, dextents<int, 2>, tensor_inline>;

template <uint BK>
struct AttentionTile {
    using KeyTile = tensor<threadgroup half, extents<int, D, BK>, tensor_inline>;
    static constexpr constant auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    static constexpr constant auto pv_desc = matmul2d_descriptor(BQ, D, BK, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    using QK = matmul2d<qk_desc, execution_simdgroup>;
    using PV = matmul2d<pv_desc, execution_simdgroup>;
    using Prob = decltype(PV{}.template get_left_input_cooperative_tensor<half, half, float>());
    using Value = KeyTile;
    using Output = decltype(PV{}.template get_destination_cooperative_tensor<Prob, Value, float>());

    struct Softmax {
        float2 maximum = -INFINITY;
        float2 total = 0;
    };

    static void accumulate(DeviceHead query, KeyTile keys, Value values, uint qrow, uint queries, uint count,
        thread Softmax& stats, thread Output& output) {
        const QK qk;
        using QueryTile = decltype(query.template slice<D, BQ>(0, 0));
        auto score = qk.template get_destination_cooperative_tensor<QueryTile, KeyTile, float>();
        #pragma unroll
        for (uint i = 0; i < score.get_capacity(); ++i) score[i] = 0;
        if (qrow + BQ <= queries) {
            auto queries = query.template slice<D, BQ>(0, qrow);
            qk.run(queries, keys, score);
        } else {
            auto queries = query.slice(0, qrow);
            qk.run(queries, keys, score);
        }

        // A lane owns four columns from each of two rows in every 16x16
        // fragment. XOR 1 and XOR 8 select the other lanes for those rows.
        float2 top = stats.maximum;
        #pragma unroll
        for (uint i = 0; i < score.get_capacity(); ++i) {
            const uint col = score.get_multidimensional_index(i)[0];
            score[i] = col < count ? score[i] * (0.125f * M_LOG2E_F) : -INFINITY;
            top[(i % 8) / 4] = max(top[(i % 8) / 4], score[i]);
        }
        top = max(top, simd_shuffle_xor(top, 1));
        top = max(top, simd_shuffle_xor(top, 8));
        const float2 carry = fast::exp2(stats.maximum - top);
        stats.maximum = top;

        Prob prob = PV{}.template get_left_input_cooperative_tensor<half, half, float>();
        float2 sum = 0;
        #pragma unroll
        for (uint i = 0; i < score.get_capacity(); ++i) {
            const uint r = (i % 8) / 4;
            const float weight = fast::exp2(score[i] - top[r]);
            prob[i] = half(weight);
            sum[r] += float(prob[i]); // Normalize with the weights actually used by PV.
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        stats.total = stats.total * carry + sum;
        #pragma unroll
        for (uint i = 0; i < output.get_capacity(); ++i) output[i] *= carry[(i % 8) / 4];
        PV{}.run(prob, values, output);
    }
};

template <uint BK, uint Simdgroups, uint E, uint H, bool Differential>
inline void attention(device half* query, device half* keys, device half* out, constant AMDitAttention& p,
    uint2 group, uint2 grid, uint tid, uint simd,
    threadgroup half* k_main, threadgroup half* k_diff, threadgroup half* value) {
    using Tile = AttentionTile<BK>;
    const uint qrow = (group.x * Simdgroups + simd) * BQ, bh = group.y;
    const uint qsize = grid.y * p.queries * D, ksize = grid.y * p.keys * D;
    const auto qe = dextents<int, 2>(D, p.queries);
    const DeviceHead q(query + bh * p.queries * D, qe);
    const DeviceHead qdiff(query + bh * p.queries * D + (Differential ? (p.cross ? 1 : 3) * qsize : 0), qe);
    const device half* k = keys + bh * p.keys * D + (p.cross ? 0 : 1) * ksize;
    const device half* kdiff = keys + bh * p.keys * D + (Differential ? (p.cross ? 1 : 4) * ksize : 0);
    const device half* v = keys + bh * p.keys * D + (p.cross && !Differential ? 1 : 2) * ksize;

    typename Tile::Softmax main_stats, diff_stats;
    typename Tile::Output main = typename Tile::PV{}.template get_destination_cooperative_tensor<
        typename Tile::Prob, typename Tile::Value, float>();
    typename Tile::Output diff = typename Tile::PV{}.template get_destination_cooperative_tensor<
        typename Tile::Prob, typename Tile::Value, float>();
    #pragma unroll
    for (uint i = 0; i < main.get_capacity(); ++i) main[i] = diff[i] = 0;

    // All query SIMD groups reuse these three tiles. With BK=32 the
    // threadgroup uses 12 KiB, and the probabilities stay in registers.
    for (uint start = 0; start < p.keys; start += BK) {
        const uint count = min(BK, p.keys - start);
        for (uint i = tid * 4; i < BK * D; i += 4 * 32 * Simdgroups) {
            const uint offset = start * D + i;
            const bool valid = i < count * D;
            *reinterpret_cast<threadgroup half4*>(k_main + i) =
                valid ? *reinterpret_cast<const device half4*>(k + offset) : half4(0);
            if constexpr (Differential) *reinterpret_cast<threadgroup half4*>(k_diff + i) =
                valid ? *reinterpret_cast<const device half4*>(kdiff + offset) : half4(0);
            *reinterpret_cast<threadgroup half4*>(value + i) =
                valid ? *reinterpret_cast<const device half4*>(v + offset) : half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (qrow < p.queries) {
            typename Tile::Value values(value, extents<int, D, BK>());
            Tile::accumulate(q, typename Tile::KeyTile(k_main, extents<int, D, BK>()), values, qrow, p.queries, count, main_stats, main);
            if constexpr (Differential) Tile::accumulate(qdiff, typename Tile::KeyTile(k_diff, extents<int, D, BK>()), values, qrow, p.queries, count, diff_stats, diff);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint batch = bh / H, head = bh % H;
    #pragma unroll
    for (uint i = 0; i < main.get_capacity(); ++i) {
        const auto idx = main.get_multidimensional_index(i);
        const uint row = qrow + idx[1], r = (i % 8) / 4;
        if (row < p.queries) {
            const half a = half(main[i] / main_stats.total[r]);
            out[(batch * p.queries + row) * E + head * D + idx[0]] =
                Differential ? a - half(diff[i] / diff_stats.total[r]) : a;
        }
    }
}
}

#define AM_DIT_ATTENTION(name, simds, E, H, diff) \
kernel void name(device half* query [[buffer(0)]], device half* keys [[buffer(1)]], \
    device half* out [[buffer(2)]], constant AMDitAttention& p [[buffer(3)]], \
    uint2 group [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]], \
    uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]]) { \
    constexpr uint BK = 32; \
    threadgroup half k_main[BK * am_dit::D], k_diff[diff ? BK * am_dit::D : 1], value[BK * am_dit::D]; \
    am_dit::attention<BK, simds, E, H, diff>(query, keys, out, p, group, grid, tid, simd, k_main, k_diff, value); \
}

AM_DIT_ATTENTION(am_dit_attention, 4, am_dit::E, am_dit::H, true)
AM_DIT_ATTENTION(am_dit_attention_short, 2, am_dit::E, am_dit::H, true)


AM_DIT_GLU_PROJ(am_dit_glu_proj, am_dit::E, am_dit::F)
AM_DIT_RESIDUAL(am_dit_residual, am_dit::E)
AM_DIT_PREPEND(am_dit_prepend, am_dit::E)
AM_DIT_STRIP(am_dit_strip, am_dit::E)
AM_DIT_PACK(am_dit_pack, am_dit::E, am_dit::H, true)

kernel void am_dit_cfg_batch(const device half* state [[buffer(0)]], device half* batch [[buffer(1)]],
    uint i [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
    batch[i] = batch[n + i] = state[i];
}

// Reduce over the whole sample in denoised space. One pair of scalars suffices
// because <diff, unit> * unit == <diff, cond> * cond / max(norm, floor)^2.
kernel void am_dit_apg(const device half* state [[buffer(0)]], const device half* velocity [[buffer(1)]],
    device float* projection [[buffer(2)]], constant AMDitSample& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float2 partial[8];
    float2 sum = 0;
    for (uint i = tid; i < p.count; i += 256) {
        const float cond = float(state[i]) - p.current * float(velocity[i]);
        const float uncond = float(state[i]) - p.current * float(velocity[p.count + i]);
        sum += float2(cond * cond, (cond - uncond) * cond);
    }
    const float2 subtotal = float2(simd_sum(sum.x), simd_sum(sum.y));
    if (lane == 0) partial[simd] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const float2 item = lane < 8 ? partial[lane] : float2(0);
        const float norm = max(precise::sqrt(simd_sum(item.x)), 1e-8f);
        const float dot = simd_sum(item.y);
        if (lane == 0) projection[0] = dot / (norm * norm);
    }
}

kernel void am_dit_sample(const device half* state [[buffer(0)]], const device half* velocity [[buffer(1)]],
    const device half* noise [[buffer(2)]], const device float* projection [[buffer(3)]],
    const device half* initial [[buffer(4)]], const device half* mask [[buffer(5)]],
    device half* out [[buffer(6)]], constant AMDitSample& p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    const half x = state[i];
    half v = velocity[i];
    if (p.cfg != 1.0f) {
        const float cond = float(x) - p.current * float(v);
        const float uncond = float(x) - p.current * float(velocity[p.count + i]);
        const float delta = cond - uncond;
        const float orth = p.apg > 0.0f ? delta - projection[0] * cond : delta;
        const float guided = cond + (p.cfg - 1.0f) * (p.apg * orth + (1.0f - p.apg) * delta);
        v = half((float(x) - guided) / p.current);
    }
    half result = x - half(half(p.current) * v);
    if (p.flags & AM_DIT_SAMPLE_NOISE)
        result = half(half(1.0f - p.next) * result) + half(half(p.next) * noise[i]);
    if (p.flags & AM_DIT_SAMPLE_PASTE) {
        const half m = mask[i % p.latent];
        result = m == half(1) ? initial[i] : result;
    }
    out[i] = result;
}

kernel void am_dit_frequencies(device float* out [[buffer(0)]],
    uint i [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    const float ramp = precise::divide(float(i), float(AM_DIT_TIMESTEP_FEAT_DIM / 2 - 1));
    out[i] = precise::exp(ramp * 9.903487552536127f - 0.6931471805599453f);
}
