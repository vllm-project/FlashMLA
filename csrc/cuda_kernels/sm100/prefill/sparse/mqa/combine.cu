#include "combine.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <kerutils/kerutils.cuh>

namespace sm100::prefill::sparse_mqa {

namespace {

constexpr int D_V = 256;
constexpr int ROWS_PER_CTA = 4;  // One warp per (query, head) row

__global__ void __launch_bounds__(ROWS_PER_CTA * 32) sparse_mqa_combine_kernel(
    __grid_constant__ const SparseMqaFwdParams params) {
  const int lane_idx = threadIdx.x % 32;
  const int row = blockIdx.x * ROWS_PER_CTA + threadIdx.x / 32;  // s_q * h_q
  if (row >= params.s_q * params.h_q) {
    return;
  }
  const int64_t split_stride = (int64_t)params.s_q * params.h_q;

  // Lane j holds split j's log-sum-exp and max logits
  bool is_split_lane = lane_idx < params.num_splits;
  float split_lse =
      is_split_lane ? __ldg(params.lse_accum + lane_idx * split_stride + row)
                    : -CUDART_INF_F;
  float max_logits =
      is_split_lane
          ? __ldg(params.max_logits_accum + lane_idx * split_stride + row)
          : -CUDART_INF_F;
  float max_lse = split_lse;
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    max_lse = fmaxf(max_lse, __shfl_xor_sync(0xffffffff, max_lse, offset));
    max_logits =
        fmaxf(max_logits, __shfl_xor_sync(0xffffffff, max_logits, offset));
  }

  __nv_bfloat162* out_ptr =
      (__nv_bfloat162*)(params.out + (int64_t)row * D_V + lane_idx * 8);
  if (max_lse == -CUDART_INF_F) {
    // No valid index in any split
    __nv_bfloat162 zero = __float2bfloat162_rn(0.0f);
    *(uint4*)out_ptr = make_uint4(*(uint32_t*)&zero, *(uint32_t*)&zero,
                                  *(uint32_t*)&zero, *(uint32_t*)&zero);
    if (lane_idx == 0) {
      params.lse[row] = CUDART_INF_F;
      params.max_logits[row] = -CUDART_INF_F;
    }
    return;
  }

  float weight = expf(split_lse - max_lse);  // 0 for empty splits
  float sum = weight;
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    sum += __shfl_xor_sync(0xffffffff, sum, offset);
  }
  // The sink adds exp(attn_sink) to the softmax denominator, not to the lse
  float sink = params.attn_sink == nullptr
                   ? -CUDART_INF_F
                   : __ldg(params.attn_sink + row % params.h_q);
  float output_scale = 1.0f / (sum + expf(sink - max_lse));

  float acc[8] = {};
  for (int split_idx = 0; split_idx < params.num_splits; ++split_idx) {
    float split_weight = __shfl_sync(0xffffffff, weight, split_idx);
    if (split_weight == 0.0f) {
      continue;  // Its o_accum may hold anything
    }
    const float4* o_ptr =
        (const float4*)(params.o_accum +
                        (split_idx * split_stride + row) * D_V + lane_idx * 8);
    float4 lo = __ldg(o_ptr), hi = __ldg(o_ptr + 1);
    acc[0] += split_weight * lo.x;
    acc[1] += split_weight * lo.y;
    acc[2] += split_weight * lo.z;
    acc[3] += split_weight * lo.w;
    acc[4] += split_weight * hi.x;
    acc[5] += split_weight * hi.y;
    acc[6] += split_weight * hi.z;
    acc[7] += split_weight * hi.w;
  }
  __nv_bfloat162 o_bf16[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    o_bf16[i] = __floats2bfloat162_rn(acc[2 * i] * output_scale,
                                      acc[2 * i + 1] * output_scale);
  }
  *(uint4*)out_ptr = *(uint4*)o_bf16;
  if (lane_idx == 0) {
    params.lse[row] = max_lse + logf(sum);
    params.max_logits[row] = max_logits;
  }
}

}  // namespace

void combine_sparse_mqa_splits(const SparseMqaFwdParams& params) {
  KU_ASSERT(params.d_v == D_V);
  KU_ASSERT(params.num_splits > 1 &&
            params.num_splits <= SPARSE_MQA_MAX_SPLITS);
  int num_rows = params.s_q * params.h_q;
  int num_ctas = (num_rows + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
  sparse_mqa_combine_kernel<<<num_ctas, ROWS_PER_CTA * 32, 0, params.stream>>>(
      params);
  KU_CHECK_KERNEL_LAUNCH();
}

}  // namespace sm100::prefill::sparse_mqa
