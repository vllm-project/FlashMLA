// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../fused_head_major.cuh"
#include "../../helpers.h"
#include <cuda_fp8.h>

namespace legacy::sm90::prefill::sparse_fwd {

// Transpose four pairs from each of four lanes: one aligned 8-byte store
// per lane then writes a contiguous 32-byte sector of the output head.
__device__ __forceinline__ uint2 pack_fp8_sector(uint32_t lo, uint32_t hi, int lane) {
    uint32_t peer = __shfl_xor_sync(0xffffffff, (lane & 2) ? lo : hi, 2);
    uint32_t a = (lane & 2) ? peer : lo;
    uint32_t b = (lane & 2) ? hi : peer;
    uint32_t even = __byte_perm(a, b, 0x5410);
    uint32_t odd  = __byte_perm(a, b, 0x7632);
    peer = __shfl_xor_sync(0xffffffff, (lane & 1) ? even : odd, 1);
    a = (lane & 1) ? peer : even;
    b = (lane & 1) ? odd : peer;
    return {__byte_perm(a, b, 0x5410), __byte_perm(a, b, 0x7632)};
}

// Four adjacent WGMMA lanes hold two channels each in every 8-column
// stripe of a head. A K128 scale therefore belongs to a single lane quad.
template<int ColumnOffset, bool PreselectedRopeRow = false, typename Fragment>
__device__ __forceinline__ void store_head_major_prefill(
    const Fragment& acc, const float norm[2], const HeadMajorFp8Args& args, int token, int tid) {
    int lane = tid % 4;
    CUTE_UNROLL
    for (int stripe = 0; stripe < 2; ++stripe) {
        CUTE_UNROLL
        for (int row = 0; row < 2; ++row) {
            unsigned head = get_AorC_row_idx(row, tid);
            __nv_bfloat162 values[16];
            float peak = 0.f;
            CUTE_UNROLL
            for (int i = 0; i < 16; ++i) {
                int pos = (stripe * 16 + i) * 4 + row * 2;
                auto pair = __float22bfloat162_rn({acc(pos) * norm[row], acc(pos + 1) * norm[row]});
                if constexpr (ColumnOffset == 256) {
                    if (stripe == 1 && i >= 8) {
                        if constexpr (PreselectedRopeRow)
                            pair = inverse_rope_pair_row(pair, args.cos_sin, (i - 8) * 4 + lane);
                        else
                            pair = inverse_rope_pair(pair, args, token, (i - 8) * 4 + lane);
                    }
                }
                values[i] = pair;
                float2 v = __bfloat1622float2(pair);
                peak = fmaxf(peak, fmaxf(fabsf(v.x), fabsf(v.y)));
            }
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2));
            uint32_t exp = k128_scale_exponent(peak);
            float inv = __uint_as_float((254 - exp) << 23);
            int block = ColumnOffset / 128 + stripe;
            if (lane == 0) {
                int64_t sf = int64_t(head / 8) * args.scale_group_stride
                           + int64_t(head % 8 * 4 + block) * args.scale_block_stride + token;
                args.scales[sf] = __uint_as_float(exp << 23);
            }
            auto* dst = args.out + (int64_t(token) * 64 + head) * 512 + block * 128 + lane * 8;
            CUTE_UNROLL
            for (int i = 0; i < 16; i += 4) {
                uint32_t pairs[4];
                CUTE_UNROLL
                for (int j = 0; j < 4; ++j) {
                    float2 v = __bfloat1622float2(values[i + j]);
                    pairs[j] = __nv_cvt_float2_to_fp8x2({v.x * inv, v.y * inv}, __NV_SATFINITE, __NV_E4M3);
                }
                *reinterpret_cast<uint2*>(dst + i * 8) =
                    pack_fp8_sector(pairs[0] | pairs[1] << 16, pairs[2] | pairs[3] << 16, lane);
            }
        }
    }
}

}  // namespace legacy::sm90::prefill::sparse_fwd
