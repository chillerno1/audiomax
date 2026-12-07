#include "dit_abi.h"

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

kernel void am_dit_glu(const device half* in [[buffer(0)]], device half* out [[buffer(1)]],
    uint2 pos [[thread_position_in_grid]]) {
    using namespace am_dit;
    const uint offset = pos.y * 2 * F + pos.x;
    out[pos.y * F + pos.x] = in[offset] * silu(in[offset + F]);
}

kernel void am_dit_global(const device half* time [[buffer(0)]], const device half* pre [[buffer(1)]],
    device half* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = time[i] + pre[i];
}

// Modulation chunks are [scale, shift, gate] for self-attention and for FF.
kernel void am_dit_norm(const device half* x [[buffer(0)]], const device half* weight [[buffer(1)]],
    const device half* global [[buffer(2)]], const device half* layer [[buffer(3)]],
    device half* out [[buffer(4)]], constant AMDitRows& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    using namespace am_dit;
    constexpr uint reads = 4;
    constexpr uint simds = E / reads / 32;
    x += row * E;
    out += row * E;
    const uint off = (p.mode % 2) * 3 * E;
    global += (row / (p.latent + M)) * 6 * E + off;
    layer += off;
    const float4 values = float4(*reinterpret_cast<const device half4*>(x + tid * reads));
    float sum = 0;
    #pragma unroll
    for (uint i = 0; i < reads; ++i) sum = fma(values[i], values[i], sum);
    sum = simd_sum(sum);
    threadgroup float partial[simds];
    threadgroup float inverse;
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
        if (p.mode < 2) {
            const half scale = half(1) + half(global[col] + layer[col]);
            const half shift = global[E + col] + layer[E + col];
            v = half(v * scale) + shift;
        }
        out[col] = v;
    }
}

kernel void am_dit_residual(device half* x [[buffer(0)]], const device half* h [[buffer(1)]],
    const device half* global [[buffer(2)]], const device half* layer [[buffer(3)]],
    constant AMDitRows& p [[buffer(4)]], uint2 pos [[thread_position_in_grid]]) {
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

kernel void am_dit_add_local(device half* x [[buffer(0)]], const device half* local [[buffer(1)]],
    constant AMDitRows& p [[buffer(2)]], uint2 pos [[thread_position_in_grid]]) {
    using namespace am_dit;
    const uint batch = pos.y / p.latent;
    const uint row = pos.y + (batch + 1) * M;
    const uint local_row = p.mode ? pos.y : 0;
    x[row * E + pos.x] += local[local_row * E + pos.x];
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

kernel void am_dit_prepend(const device half* in [[buffer(0)]], const device half* memory [[buffer(1)]],
    device half* out [[buffer(2)]], constant AMDitRows& p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    using namespace am_dit;
    const uint row = pos.y % (p.latent + M);
    out[pos.y * E + pos.x] = row < M ? memory[row * E + pos.x] : in[(pos.y - (pos.y / (p.latent + M) + 1) * M) * E + pos.x];
}

kernel void am_dit_strip(const device half* in [[buffer(0)]], device half* out [[buffer(1)]],
    constant AMDitRows& p [[buffer(2)]], uint2 pos [[thread_position_in_grid]]) {
    using namespace am_dit;
    const uint row = pos.y + (pos.y / p.latent + 1) * M;
    out[pos.y * E + pos.x] = in[row * E + pos.x];
}

// Deinterleave into [branch, B, H, T, D]; normalize Q/K and rotate self Q/K.
kernel void am_dit_pack(const device half* in [[buffer(0)]], const device half* qnorm [[buffer(1)]],
    const device half* knorm [[buffer(2)]], device half* out [[buffer(3)]],
    constant AMDitPack& p [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]], uint3 grid [[threadgroups_per_grid]]) {
    using namespace am_dit;
    const uint head = group.x % H, batch = group.x / H;
    const uint row = group.y, branch = group.z;
    const uint chunks = p.mode == 0 ? 5 : (p.mode == 1 ? 2 : 3);
    const uint base = ((batch * p.length + row) * chunks + branch) * E + head * D;
    const uint dst = ((branch * grid.x + group.x) * p.length + row) * D;
    if ((p.mode == 0 || p.mode == 2) && branch == 2) {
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

namespace am_dit {
constant constexpr uint AT = AM_DIT_ATTN_TILE;
using DeviceHead = tensor<device half, dextents<int, 2>, tensor_inline>;
using SharedTile = tensor<threadgroup float, extents<int, AT, AT>, tensor_inline>;
using SharedValue = tensor<threadgroup half, extents<int, D, AT>, tensor_inline>;

template <typename Cooperative>
inline void scores(DeviceHead q, DeviceHead k, uint query, uint key, threadgroup float* out) {
    constexpr auto desc = matmul2d_descriptor(AT, AT, D, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    Cooperative accum = op.template get_destination_cooperative_tensor<
        decltype(q.template slice<D, AT>(0, 0)), decltype(k.template slice<D, AT>(0, 0)), float>();
    #pragma unroll
    for (uint16_t i = 0; i < accum.get_capacity(); ++i) accum[i] = 0.0f;
    auto qt = q.slice(0, query);
    auto kt = k.slice(0, key);
    op.run(qt, kt, accum);
    #pragma unroll
    for (uint16_t i = 0; i < accum.get_capacity(); ++i) {
        auto idx = accum.get_multidimensional_index(i);
        out[idx[1] * (AT + 1) + idx[0]] = accum[i] * (0.125f * 1.44269504089f);
    }
}
}

// The two branches have separate online softmax statistics and FP32 accumulators.
// Each KV tile stages V once for both probability-by-value NAX products.
kernel void am_dit_attention(device half* query [[buffer(0)]], device half* keys [[buffer(1)]],
    device half* out [[buffer(2)]], constant AMDitAttention& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    using namespace am_dit;
    const uint qrow = group.x * AT, bh = group.y;
    const uint qsize = grid.y * p.queries * D, ksize = grid.y * p.keys * D;
    const auto qe = dextents<int, 2>(D, p.queries), ke = dextents<int, 2>(D, p.keys);
    const DeviceHead q(query + bh * p.queries * D, qe);
    const DeviceHead qdiff(query + bh * p.queries * D + (p.cross ? 1 : 3) * qsize, qe);
    const DeviceHead k(keys + bh * p.keys * D + (p.cross ? 0 : 1) * ksize, ke);
    const DeviceHead kdiff(keys + bh * p.keys * D + (p.cross ? 1 : 4) * ksize, ke);
    const device half* v = keys + bh * p.keys * D + 2 * ksize;

    constexpr auto qk_desc = matmul2d_descriptor(AT, AT, D, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk;
    using QkTile = decltype(q.template slice<D, AT>(0, 0));
    using Scores = decltype(qk.template get_destination_cooperative_tensor<QkTile, QkTile, float>());
    constexpr auto pv_desc = matmul2d_descriptor(AT, D, AT, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv;
    using ValueTile = decltype(pv.template get_destination_cooperative_tensor<SharedTile, SharedValue, float>());
    ValueTile main = pv.template get_destination_cooperative_tensor<SharedTile, SharedValue, float>();
    ValueTile diff = pv.template get_destination_cooperative_tensor<SharedTile, SharedValue, float>();
    #pragma unroll
    for (uint16_t i = 0; i < main.get_capacity(); ++i) main[i] = diff[i] = 0.0f;

    threadgroup float logits[2][AT * (AT + 1)];
    threadgroup float prob[2][AT * AT];
    threadgroup half values[AT * D];
    float2 maximum = -INFINITY, total = 0;
    for (uint key = 0; key < p.keys; key += AT) {
        const uint count = min(AT, p.keys - key);
        for (uint i = lane * 2; i < AT * D; i += 64) {
            *reinterpret_cast<threadgroup half2*>(values + i) =
                i / D < count ? *reinterpret_cast<const device half2*>(v + key * D + i) : half2(0);
        }
        scores<Scores>(q, k, qrow, key, logits[0]);
        scores<Scores>(qdiff, kdiff, qrow, key, logits[1]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float2 top = maximum;
        for (uint j = 0; j < count; ++j) {
            top = max(top, float2(logits[0][lane * (AT + 1) + j], logits[1][lane * (AT + 1) + j]));
        }
        const float2 decay = fast::exp2(maximum - top);
        maximum = top;
        total *= decay;
        for (uint j = 0; j < AT; ++j) {
            float2 weight = 0;
            if (j < count) {
                weight = fast::exp2(float2(logits[0][lane * (AT + 1) + j], logits[1][lane * (AT + 1) + j]) - top);
            }
            total += weight;
            prob[0][lane * AT + j] = weight.x;
            prob[1][lane * AT + j] = weight.y;
        }
        #pragma unroll
        for (uint16_t i = 0; i < main.get_capacity(); ++i) {
            uint row = main.get_multidimensional_index(i)[1];
            main[i] *= simd_shuffle(decay.x, row);
            diff[i] *= simd_shuffle(decay.y, row);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        SharedValue tile_v(values, extents<int, D, AT>());
        SharedTile pm(prob[0], extents<int, AT, AT>());
        SharedTile pd(prob[1], extents<int, AT, AT>());
        pv.run(pm, tile_v, main);
        pv.run(pd, tile_v, diff);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint batch = bh / H, head = bh % H;
    #pragma unroll
    for (uint16_t i = 0; i < main.get_capacity(); ++i) {
        const auto idx = main.get_multidimensional_index(i);
        const uint row = qrow + idx[1];
        const float a = main[i] / simd_shuffle(total.x, idx[1]);
        const float b = diff[i] / simd_shuffle(total.y, idx[1]);
        if (row < p.queries)
            out[(batch * p.queries + row) * E + head * D + idx[0]] = half(a) - half(b);
    }
}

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
