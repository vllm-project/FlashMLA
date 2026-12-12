#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "components/dequant.h"
#include "params.h"

namespace legacy::sm90::decode::sparse {

// Padding rows in a captured batch can have an arbitrary position.
__device__ __forceinline__ const float* rope_row(
    const H64CompactDecodeParams& p, int row) {
  const int64_t pos = p.h64_pos[row];
  return p.h64_rope + (pos >= 0 && pos < p.h64_rope_rows ? pos : 0) * 64;
}

template <bool INVERSE>
__device__ __forceinline__ __nv_bfloat162 rotate_bf16(__nv_bfloat162 value,
                                                      const float* table,
                                                      int pair) {
  const float2 v = __bfloat1622float2(value);
  const float c = table[pair],
              s = INVERSE ? -table[32 + pair] : table[32 + pair];
  // vLLM's Q writer rounds odd*cos first; its inverse O kernel rounds even*sin.
  const float imag = INVERSE ? __fmaf_rn(v.y, c, __fmul_rn(v.x, s))
                             : __fmaf_rn(v.x, s, __fmul_rn(v.y, c));
  const float real = __fmaf_rn(v.x, c, -__fmul_rn(v.y, s));
  return __floats2bfloat162_rn(real, imag);
}

}  // namespace legacy::sm90::decode::sparse
