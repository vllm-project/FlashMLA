#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace sm100::prefill::sparse_mqa::head64_fp8 {

// Dequantizes FP8 sparse MQA rows (528 bytes, see config.h) to bf16 [K | V]
// rows: out[i] = dequant(kv[rows[i]]), zeros for rows[i] outside [0, s_kv).
// For running prefill with the bf16 kernel on a workspace of the context
void run_gather_mqa_fp8_rows(const uint8_t* kv, int64_t kv_row_stride, int s_kv,
                             const int* rows, int num_rows, void* out,
                             int64_t out_row_stride, cudaStream_t stream);

}  // namespace sm100::prefill::sparse_mqa::head64_fp8
