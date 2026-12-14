#include "../compact_decode.cuh"

namespace legacy::sm90::decode::sparse {

__global__ void merge_h64_compact_kernel(
    const __grid_constant__ H64CompactDecodeParams p) {
  int head = blockIdx.x % 64, row = blockIdx.x / 64, pair = threadIdx.x;
  int base = row * p.h64_splits * 64 + head;
  float sink = p.attn_sink ? p.attn_sink[head] * CUDART_L2E_F : -INFINITY;
  float token_max = -INFINITY;
  for (int s = 0; s < p.h64_splits; ++s) {
    token_max = fmaxf(token_max, p.lse_accum[base + s * 64]);
  }
  float max_score = fmaxf(sink, token_max);
  float denominator = 0.f;
  float token_sum = 0.f;
  float2 value{0.f, 0.f};
  if (isfinite(max_score)) {
    denominator = exp2f(sink - max_score);
    for (int s = 0; s < p.h64_splits; ++s) {
      int partial = base + s * 64;
      float part_lse = p.lse_accum[partial];
      float w = exp2f(part_lse - max_score);
      float2 x =
          reinterpret_cast<const float2*>(p.o_accum)[partial * 256 + pair];
      denominator += w;
      value.x += w * x.x;
      value.y += w * x.y;
      if (isfinite(token_max)) {
        token_sum += exp2f(part_lse - token_max);
      }
    }
  }
  float inv = denominator ? 1.f / denominator : 0.f;
  auto result = __floats2bfloat162_rn(value.x * inv, value.y * inv);
  if (p.h64_inverse && pair >= 224) {
    result = rotate_bf16<true>(result, rope_row(p, row), pair - 224);
  }
  if (p.h64_fp8_out) {
    // One 128-channel quantization stripe per two warps, after the final
    // normalization and inverse rotation. Do not quantize the partials.
    __shared__ float peaks[8];
    const int warp = pair / 32;
    float2 v = __bfloat1622float2(result);
    float peak = fmaxf(fabsf(v.x), fabsf(v.y));
    #pragma unroll
    for (int d = 16; d; d /= 2)
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if ((pair & 31) == 0) peaks[warp] = peak;
    __syncthreads();
    peak = fmaxf(peak, peaks[warp ^ 1]);
    const uint32_t exp = k128_scale_exponent(peak);
    const float scale_inv = __uint_as_float((254u - exp) << 23);
    auto* dst = reinterpret_cast<uint16_t*>(p.h64_fp8_out);
    dst[int64_t(blockIdx.x) * 256 + pair] =
        __nv_cvt_float2_to_fp8x2({v.x * scale_inv, v.y * scale_inv}, __NV_SATFINITE, __NV_E4M3);
    if (pair % 64 == 0) {
      const int64_t sf = int64_t(head / 8) * p.h64_sf_group
                       + int64_t(head % 8 * 4 + pair / 64) * p.h64_sf_block + row;
      p.h64_sf[sf] = __uint_as_float(exp << 23);
    }
  } else {
    reinterpret_cast<__nv_bfloat162*>(p.out)[blockIdx.x * 256 + pair] = result;
  }
  if (pair == 0) {
    // Sink affects O but not the returned key-only LSE, even at +inf.
    if (!isfinite(max_score) && isfinite(token_max)) {
      for (int s = 0; s < p.h64_splits; ++s)
        token_sum += exp2f(p.lse_accum[base + s * 64] - token_max);
    }
    p.lse[row * 64 + head] =
        (isfinite(token_max) && token_sum > 0.f)
            ? (logf(token_sum) + token_max / float(M_LOG2E))
            : INFINITY;
  }
}

void run_h64_compact_decode(const H64CompactDecodeParams& params) {
  CompactH64DecodeKernel::run(params);
  if (params.enable_split_kv) {
    merge_h64_compact_kernel<<<params.b * 64, 256, 0, params.stream>>>(params);
    KU_CHECK_KERNEL_LAUNCH();
  }
}

}  // namespace legacy::sm90::decode::sparse
