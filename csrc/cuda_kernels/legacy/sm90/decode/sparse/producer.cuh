#pragma once

#include "compact.cuh"

namespace legacy::sm90::decode::sparse {

__device__ __forceinline__ __nv_bfloat162 as_pair(unsigned v) {
  return __halves2bfloat162(__ushort_as_bfloat16(v & 0xffffu),
                            __ushort_as_bfloat16(v >> 16));
}

// Four lanes own contiguous 128-element ranges. They read all the row's
// 16 or 32 scale bytes together before waiting for the reusable K/V buffer.
template <bool Extra>
struct RowData {
  unsigned scale[Extra ? 2 : 1];
  uint4 values[Extra ? 4 : 8];
};

template <bool Extra>
__device__ __forceinline__ RowData<Extra> prefetch_row(const unsigned char* row,
                                                       int lane) {
  RowData<Extra> data;
  if constexpr (Extra) {
    auto scales = __ldg(reinterpret_cast<const uint2*>(row + 256) + lane);
    data.scale[0] = scales.x;
    data.scale[1] = scales.y;
  } else {
    data.scale[0] = __ldg(reinterpret_cast<const unsigned*>(row + 512) + lane);
  }
  constexpr int vectors = Extra ? 4 : 8;
#pragma unroll
  for (int i = 0; i < vectors; ++i) {
    const unsigned char* src = row + 16 * (lane * vectors + i);
    data.values[i] = load_128b_from_gmem<uint4, L1CacheHint::EVICT_LAST,
                                         L2PrefetchHint::B256>(src);
  }
  return data;
}

// E2M1 decoder: align exponent and mantissa, then rescale 2^-126.
// Explicit non-FTZ BF16x2 FMA keeps the subnormal intermediate exact.
__device__ __forceinline__ __nv_bfloat162 scale_pair(unsigned bits,
                                                     unsigned power,
                                                     __nv_bfloat162 sf) {
  unsigned product;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;"
      : "=r"(product)
      : "r"(bits), "r"(power), "r"(0x80008000u));
  return __hmul2(as_pair(product), sf);
}

__device__ __forceinline__ __nv_bfloat162 e2_pair(unsigned codes,
                                                  __nv_bfloat162 sf) {
  unsigned pair = (codes & 255u) * 4097u;
  unsigned bits = ((pair << 12) & 0x80008000u) | ((pair << 6) & 0x01c001c0u);
  return scale_pair(bits, 0x7e807e80u, sf);
}

__device__ __forceinline__ bf16x8 unpack8(unsigned v, __nv_bfloat162 sf) {
  return {e2_pair(v, sf), e2_pair(v >> 8, sf), e2_pair(v >> 16, sf),
          e2_pair(v >> 24, sf)};
}

template <bool Extra>
__device__ __forceinline__ void publish_row(const RowData<Extra>& data,
                                            int lane, bool valid,
                                            bf16* shared) {
// Shared memory is striped by 8 channels across the 64 candidate keys.
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    bf16x8 lo, hi;
    if constexpr (Extra) {
      unsigned byte = (data.scale[i / 4] >> ((i % 4) * 8)) & 255u;
      __nv_fp8_e4m3 scale;
      scale.__x = byte;
      auto sf = __float2bfloat162_rn(float(scale));
      auto word = data.values[i / 2];
      auto codes = (i % 2) ? uint2{word.z, word.w} : uint2{word.x, word.y};
      lo = unpack8(codes.x, sf);
      hi = unpack8(codes.y, sf);
    } else {
      unsigned byte = (data.scale[0] >> ((i / 2) * 8)) & 255u;
      auto sf = __float2bfloat162_rn(__uint_as_float(byte << 23));
      auto v = data.values[i];
      uint2 a{v.x, v.y}, b{v.z, v.w};
      lo = cvt_fp8x8_bf16x8(*reinterpret_cast<fp8x8*>(&a), sf);
      hi = cvt_fp8x8_bf16x8(*reinterpret_cast<fp8x8*>(&b), sf);
    }
    auto dst = shared + (lane * 8 + i) * 16 * 64;
    *reinterpret_cast<uint4*>(dst) =
        valid ? *reinterpret_cast<uint4*>(&lo) : uint4{};
    *reinterpret_cast<uint4*>(dst + 8 * 64) =
        valid ? *reinterpret_cast<uint4*>(&hi) : uint4{};
  }
}

}  // namespace legacy::sm90::decode::sparse
