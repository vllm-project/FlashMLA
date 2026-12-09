// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "../splitkv_mla.h"
#include "../../../fused_head_major.cuh"
#include <cuda_fp8.h>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

namespace legacy::sm90::decode::sparse {

// Each group of eight heads occupies a contiguous swizzled 8 x 512 shared tile.
// ColumnOffset selects the portion owned by this accumulator fragment.
template<int ColumnOffset, typename Fragment, typename Smem>
__device__ __forceinline__ void stage_fused_output(
    Fragment& acc, Smem& shared, bf16* base, const float norm[2],
    const FusedDecodeArgs& args, int token, int tid) {
    constexpr int swizzle = 64;
    const int row = (tid / 32) * 16 + tid % 16;
    bf16* atoms[4];
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
        auto* address = &shared(row, tid % 32 / 16 * 8 + i * 16);
        atoms[i] = base + row / 8 * (8 * 512) + 8 * ColumnOffset
                   + (address - base) % (8 * swizzle);
    }
    CUTE_UNROLL
    for (int i = 0; i < cute::size(acc) / 8; ++i) {
        uint32_t packed[4];
        CUTE_UNROLL
        for (int j = 0; j < 4; ++j) {
            auto v = __float22bfloat162_rn({
                acc(i * 8 + 2 * j) * norm[j % 2], acc(i * 8 + 2 * j + 1) * norm[j % 2]});
            if constexpr (ColumnOffset == 256) {
                if (i >= 12) v = inverse_rope_pair(v, args, token, (i - 12) * 8 + tid % 4 + j / 2 * 4);
            }
            packed[j] = reinterpret_cast<const uint32_t&>(v);
        }
        cute::SM90_U32x4_STSM_N::copy(
            packed[0], packed[1], packed[2], packed[3],
            *reinterpret_cast<cute::uint128_t*>(atoms[i % 4] + i / 4 * (8 * swizzle)));
    }
}

// Each lane owns four consecutive channels of a 128-channel warp stripe.
template<unsigned Barrier>
__device__ __forceinline__ void write_fused_output(
    const bf16* shared, const FusedDecodeArgs& args, int token) {
    cutlass::arch::fence_view_async_shared();
    cutlass::arch::NamedBarrier(256, Barrier).arrive_and_wait_unaligned();
    int group = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int head = 0; head < 8; ++head) {
        CUTE_UNROLL
        for (int i = 0; i < 4; ++i) {
            int col = lane * 4 + i * 128;
            int offset = group * 4096 + (col / 64 * 8 + head) * 64 + ((col % 64) ^ (head * 8));
            uint2 packed = *reinterpret_cast<const uint2*>(shared + offset);
            float2 a = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162&>(packed.x));
            float2 b = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162&>(packed.y));
            float peak = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
            CUTE_UNROLL
            for (int delta = 16; delta; delta /= 2)
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, delta));
            // Encode ceil(log2(max(amax, 1e-4) / 448)) + 127, including exact powers of two.
            uint32_t exp = k128_scale_exponent(peak);
            float inv = __uint_as_float((254 - exp) << 23);
            uint32_t lo = __nv_cvt_float2_to_fp8x2({a.x * inv, a.y * inv}, __NV_SATFINITE, __NV_E4M3);
            uint32_t hi = __nv_cvt_float2_to_fp8x2({b.x * inv, b.y * inv}, __NV_SATFINITE, __NV_E4M3);
            auto* out = args.out + (int64_t(token) * 8 + group) * 4096 + head * 512 + col;
            *reinterpret_cast<uint32_t*>(out) = lo | (hi << 16);
            if (lane == 0) {
                int64_t offset_sf = int64_t(group) * args.scale_group_stride
                                  + int64_t(head * 4 + i) * args.scale_block_stride + token;
                args.scales[offset_sf] = __uint_as_float(exp << 23);
            }
        }
    }
    cutlass::arch::NamedBarrier(256, Barrier).arrive_and_wait_unaligned();
}

}  // namespace legacy::sm90::decode::sparse
