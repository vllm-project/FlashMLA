#include "../compact_decode.cuh"

namespace legacy::sm90::decode::sparse {

__global__ void merge_h64_compact_kernel(
    const __grid_constant__ H64CompactDecodeParams p) {
  int head = blockIdx.x % 64, row = blockIdx.x / 64, pair = threadIdx.x;
  int base = row * p.h64_splits * 64 + head;
  float sink = p.attn_sink[head] * CUDART_L2E_F;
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
  reinterpret_cast<__nv_bfloat162*>(p.out)[blockIdx.x * 256 + pair] = result;
  if (pair == 0) {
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
