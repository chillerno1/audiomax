// GGML Q8_0 stores 32 signed values after one FP16 scale. The on-disk
// alignment is two bytes, even when an individual block starts on a wider boundary.
struct Q8Block {
    half scale;
    char2 quants[16];
};
static_assert(sizeof(Q8Block) == 34);

kernel void am_q8_split(const device Q8Block* src [[buffer(0)]], device char2* dst [[buffer(1)]], device half* scales [[buffer(3)]],
    constant uint& blocks [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= blocks) return;
    for (uint j = 0; j < 16; ++j) dst[16 * i + j] = src[i].quants[j];
    scales[i] = src[i].scale;
}

kernel void am_q8_bf16(const device Q8Block* src [[buffer(0)]], device bfloat2* dst [[buffer(1)]],
    constant uint& blocks [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= blocks) return;
    const float scale = src[i].scale;
    for (uint j = 0; j < 16; ++j) dst[16 * i + j] = bfloat2(float2(src[i].quants[j]) * scale);
}

kernel void am_yue2_ar_q8_embed(const device uint* ids [[buffer(0)]], const device char4* table [[buffer(1)]],
    device float4* out [[buffer(2)]], const device half* scales [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint width = AM_YUE2_AR_HIDDEN / 4;
    for (uint i = tid; i < width; i += 128) {
        const uint j = ids[row] * width + i;
        out[row * width + i] = float4(table[j]) * float(scales[j / 8]);
    }
}

template <uint Rows, uint FixedK>
inline void q8_dot(const device bfloat4* x, const device uint4* weights, const device half* scales,
    uint col, uint k, uint lane, thread float (&acc)[Rows]) {
    const uint width = FixedK ? FixedK : k;
    for (uint i = lane; i < width / 16; i += 32) {
        const uint j = col * (width / 16) + i;
        const uint4 q = weights[j];
        const float d = scales[j / 2];
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            const auto a = x + r * (width / 4) + i * 4;
            float sum = 0;
            #pragma unroll
            for (uint v = 0; v < 4; ++v)
                sum += dot(float4(a[v]), float4(as_type<char4>(q[v])));
            acc[r] = fma(sum, d, acc[r]);
        }
    }
}

template <uint Rows>
inline void q8_linear(const device bfloat4* x, const device uint4* w, const device half* scales,
    device float* out, constant AMGemmParams& p, uint col, uint lane) {
    float v[Rows] = {};
    if (p.K == 2048) q8_dot<Rows, 2048>(x, w, scales, col, p.K, lane, v);
    else q8_dot<Rows, 6144>(x, w, scales, col, p.K, lane, v);
    for (uint r = 0; r < Rows; ++r) {
        float sum = simd_sum(v[r]);
        if (lane == 0) {
            const uint idx = r * p.N + col;
            if (p.flags & AM_GEMM_RESIDUAL) sum += out[idx];
            out[idx] = sum;
        }
    }
}

kernel void am_yue2_ar_q8_linear(const device bfloat4* x [[buffer(0)]], const device uint4* w [[buffer(1)]],
    device float* out [[buffer(2)]], const device half* scales [[buffer(3)]], constant AMGemmParams& p [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint col = group * 4 + sg;
    if (col >= p.N) return;
    switch (p.M) {
        case 1: q8_linear<1>(x, w, scales, out, p, col, lane); break;
        case 2: q8_linear<2>(x, w, scales, out, p, col, lane); break;
        case 3: q8_linear<3>(x, w, scales, out, p, col, lane); break;
    }
}

template <uint Rows>
inline void q8_project(const device bfloat4* x, const device uint4* w, device bfloat* out,
    uint width, uint col, uint lane) {
    constexpr uint k = AM_YUE2_AR_HIDDEN;
    const auto scales = reinterpret_cast<const device half*>(w + width * (k / 16));
    float v[Rows] = {};
    q8_dot<Rows, k>(x, w, scales, col, k, lane, v);
    for (uint r = 0; r < Rows; ++r) {
        const float sum = simd_sum(v[r]);
        if (lane == 0) out[r * width + col] = bfloat(sum);
    }
}

kernel void am_yue2_ar_q8_qkv(const device bfloat4* x [[buffer(0)]],
    const device uint4* wq [[buffer(1)]], const device uint4* wk [[buffer(2)]], const device uint4* wv [[buffer(3)]],
    device bfloat* q [[buffer(4)]], device bfloat* k [[buffer(5)]], device bfloat* v [[buffer(6)]], constant uint& rows [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint qn = AM_YUE2_AR_HIDDEN, kn = AM_YUE2_AR_KV_HEADS * AM_YUE2_AR_HEAD_DIM;
    const uint id = group * 4 + sg;
    const auto w = id < qn ? wq : id < qn + kn ? wk : wv;
    const auto out = id < qn ? q : id < qn + kn ? k : v;
    const uint col = id < qn ? id : (id - qn) % kn;
    const uint width = id < qn ? qn : kn;
    switch (rows) {
        case 1: q8_project<1>(x, w, out, width, col, lane); break;
        case 2: q8_project<2>(x, w, out, width, col, lane); break;
        case 3: q8_project<3>(x, w, out, width, col, lane); break;
    }
}

template <uint Rows>
inline void q8_gate_up(const device bfloat4* x, const device uint4* gate, const device uint4* up,
    device bfloat* out, uint col, uint lane) {
    constexpr uint k = AM_YUE2_AR_HIDDEN, n = AM_YUE2_AR_FF;
    float g[Rows] = {}, u[Rows] = {};
    q8_dot<Rows, k>(x, gate, reinterpret_cast<const device half*>(gate + n * (k / 16)), col, k, lane, g);
    q8_dot<Rows, k>(x, up, reinterpret_cast<const device half*>(up + n * (k / 16)), col, k, lane, u);
    for (uint r = 0; r < Rows; ++r) {
        const float a = simd_sum(g[r]), b = simd_sum(u[r]);
        if (lane == 0) out[r * n + col] = bfloat((a / (1.0f + exp(-a))) * b);
    }
}

kernel void am_yue2_ar_q8_gate_up(const device bfloat4* x [[buffer(0)]], const device uint4* gate [[buffer(1)]],
    const device uint4* up [[buffer(2)]], device bfloat* out [[buffer(3)]], constant uint& rows [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint col = group * 4 + sg;
    switch (rows) {
        case 1: q8_gate_up<1>(x, gate, up, out, col, lane); break;
        case 2: q8_gate_up<2>(x, gate, up, out, col, lane); break;
        case 3: q8_gate_up<3>(x, gate, up, out, col, lane); break;
    }
}

// Reuse one temporary FP16 projection for NAX prompt chunks. Each group
// processes one input row or one output column of the packed matrix.
kernel void am_q8_prepare(const device bfloat4* x [[buffer(0)]], const device char4* w [[buffer(1)]],
    device half4* temp [[buffer(2)]], const device half* scales [[buffer(3)]], constant AMGemmParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint stride = p.K / 4;
    if (row < p.N) {
        for (uint j = tid; j < stride; j += 128) {
            const uint i = row * stride + j;
            temp[i] = half4(float4(w[i]) * float(scales[i / 8]));
        }
    } else {
        for (uint j = tid; j < stride; j += 128) {
            const uint i = (row - p.N) * stride + j;
            temp[p.N * stride + i] = half4(float4(x[i]));
        }
    }
}

kernel void am_q8_prefill_bf16(device half* a [[buffer(0)]], device half* b [[buffer(1)]],
    device bfloat* c [[buffer(2)]], const device void* bias [[buffer(3)]], constant AMGemmParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
    am_gemm_mpp<half, bfloat>(a, b, c, bias, p, group, sg);
}

// At the end of a ragged prompt, overlap the last four input rows and
// suppress stores for rows already covered by the previous group.
template <typename Out>
inline void q8_prompt(const device bfloat4* x, const device uint4* w, const device half* scales,
    device Out* out, constant AMGemmParams& p, uint2 group, uint sg, uint lane) {
    const uint col = group.x * 4 + sg;
    const uint first = min(group.y * 4, p.M - 4);
    float v[4] = {};
    q8_dot<4, 0>(x + first * (p.K / 4), w, scales, col, p.K, lane, v);
    for (uint r = group.y * 4 - first; r < 4; ++r) {
        float sum = simd_sum(v[r]);
        if (lane == 0) {
            const uint i = (first + r) * p.N + col;
            if (p.flags & AM_GEMM_RESIDUAL) sum += float(out[i]);
            out[i] = Out(sum);
        }
    }
}

#define Q8_PROMPT(name, Out) \
kernel void name(const device bfloat4* x [[buffer(0)]], const device uint4* w [[buffer(1)]], device Out* out [[buffer(2)]], \
    const device half* scales [[buffer(3)]], constant AMGemmParams& p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    q8_prompt(x, w, scales, out, p, group, sg, lane); \
}
Q8_PROMPT(am_q8_prompt, float)
Q8_PROMPT(am_q8_prompt_bf16, bfloat)
#undef Q8_PROMPT
