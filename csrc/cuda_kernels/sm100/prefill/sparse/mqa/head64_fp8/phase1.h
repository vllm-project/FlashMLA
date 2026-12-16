#pragma once

#include "params.h"

namespace sm100::prefill::sparse_mqa::head64_fp8 {

// Sparse MQA over FP8 [K | V | scales] rows of 528 bytes (see config.h), for 1
// to 128 query heads: params.kv points at the uint8 rows and
// params.stride_kv_s_kv is in bytes. Above 64 heads, each query runs as two
// 64-head blocks.
void run_sparse_mqa_fp8_fwd_kernel(const SparseMqaFwdParams& params);

}  // namespace sm100::prefill::sparse_mqa::head64_fp8
