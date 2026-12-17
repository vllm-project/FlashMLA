#include "gather.h"

#include <kerutils/kerutils.cuh>

#include "cuda_kernels/defines.h"

#include "cuda_kernels/sm100/helpers.h"

namespace sm100::prefill::sparse_mqa::head64_fp8 {

// 64 threads per row, 8 values each; 4 rows per block of 256 threads
__global__ void __launch_bounds__(256)
    gather_mqa_fp8_rows_kernel(const uint8_t* __restrict__ kv,
                               int64_t kv_row_stride, int s_kv,
                               const int* __restrict__ rows, int num_rows,
                               bf16* __restrict__ out, int64_t out_row_stride) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200)
  const int row = blockIdx.x * 4 + threadIdx.x / 64;
  const int col = threadIdx.x % 64 * 8;  // First of this thread's 8 values
  if (row >= num_rows) return;
  const int index = __ldg(rows + row);
  ku::nvbf16x2 result[4] = {};
  if (index >= 0 && index < s_kv) {
    const uint8_t* src = kv + (int64_t)index * kv_row_stride;
    const uint2 data = __ldg((const uint2*)(src + col));
    // Exact: the scale of these 128 values is a power of two
    const nv_bfloat16 scale =
        __float2bfloat16_rn(__ldg((const float*)(src + 512) + col / 128));
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
      result[i] =
          fp8x2_to_bf16x2_with_scale(((const ku::nve4m3x2*)&data)[i], scale);
    }
  }
  *(int4*)(out + row * out_row_stride + col) = *(const int4*)result;
#endif
}

void run_gather_mqa_fp8_rows(const uint8_t* kv, int64_t kv_row_stride, int s_kv,
                             const int* rows, int num_rows, void* out,
                             int64_t out_row_stride, cudaStream_t stream) {
  if (num_rows == 0) return;
  gather_mqa_fp8_rows_kernel<<<(num_rows + 3) / 4, 256, 0, stream>>>(
      kv, kv_row_stride, s_kv, rows, num_rows, (bf16*)out, out_row_stride);
  KU_CHECK_KERNEL_LAUNCH();
}

}  // namespace sm100::prefill::sparse_mqa::head64_fp8
