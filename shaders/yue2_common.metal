#include "yue2_common_abi.h"
#include <metal_stdlib>

namespace yue2 {

// Call after reducing the sum of squares in F32 across the normalized row or head.
inline float rms_inverse(float sum_squares, uint width, float epsilon) {
    return metal::rsqrt(sum_squares / float(width) + epsilon);
}

// Q/K RoPE uses split halves: the pair is (channel, channel + head_dim/2).
inline float2 rope_pair(float2 pair, uint channel, uint head_dim, uint position, float theta) {
    const float phase = float(position) * metal::pow(theta, -2.0f * float(channel) / float(head_dim));
    float cosine;
    const float sine = metal::sincos(phase, cosine);
    return float2(pair.x * cosine - pair.y * sine, pair.x * sine + pair.y * cosine);
}

inline bfloat swiglu(bfloat gate, bfloat up) {
    const float value = float(gate);
    return bfloat((value / (1.0f + metal::exp(-value))) * float(up));
}

} // namespace yue2
