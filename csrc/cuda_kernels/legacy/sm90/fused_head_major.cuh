// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "fused_head_major.h"
#include <cuda_bf16.h>

namespace legacy::sm90 {

template<int Threads = 128, typename SmemQ>
__device__ __forceinline__ void rotate_fused_query(
    SmemQ& q, const HeadMajorFp8Args& args, int token, int thread_in_group) {
    static_assert(Threads == 128 || Threads == 256);
    int pair = thread_in_group % 32;
    const float* row = args.cos_sin + 64 * args.positions[token];
    float c = row[pair], s = row[32 + pair];
    #pragma unroll 4
    for (int head = thread_in_group / 32; head < 64; head += Threads / 32) {
        auto* x = reinterpret_cast<__nv_bfloat162*>(&q(head, 448 + 2 * pair));
        float2 v = __bfloat1622float2(*x);
        *x = __float22bfloat162_rn({
            __fmaf_rn(v.x, c, -__fmul_rn(v.y, s)),
            __fmaf_rn(v.x, s,  __fmul_rn(v.y, c)),
        });
    }
}

__device__ __forceinline__ __nv_bfloat162 inverse_rope_pair(
    __nv_bfloat162 rounded, const HeadMajorFp8Args& args, int token, int pair) {
    const float* row = args.cos_sin + 64 * args.positions[token];
    float2 v = __bfloat1622float2(rounded);
    float c = row[pair], s = row[32 + pair];
    return __float22bfloat162_rn({
        __fmaf_rn(v.x, c,  __fmul_rn(v.y, s)),
        __fmaf_rn(v.y, c, -__fmul_rn(v.x, s)),
    });
}

// Biased exponent of the smallest power of two covering this K128 stripe.
__device__ __forceinline__ uint32_t k128_scale_exponent(float peak) {
    return ((__float_as_uint(fmaxf(peak, 1.e-4f) / 448.f) - 1) >> 23) + 1;
}

// Overload for callers supplying a preselected, padding-safe RoPE row.
__device__ __forceinline__ __nv_bfloat162 inverse_rope_pair_row(
    __nv_bfloat162 rounded, const float* row, int pair) {
    float2 v = __bfloat1622float2(rounded);
    float c = row[pair], s = row[32 + pair];
    return __float22bfloat162_rn({
        __fmaf_rn(v.x, c,  __fmul_rn(v.y, s)),
        __fmaf_rn(v.y, c, -__fmul_rn(v.x, s)),
    });
}

}  // namespace legacy::sm90
