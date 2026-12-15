#include "../splitkv_mla.cuh"

namespace legacy::sm90::decode::sparse {

template void run_flash_splitkv_mla_fp8_sparse_kernel<ModelType::V4, 64>(const SparseAttnDecodeParams &params);

using FusedKernel = KernelTemplate<ModelType::V4, 64>;

template<typename ShapeQ, typename TmaQ>
struct FusedTmaParams {
    ShapeQ shape_Q;
    TmaQ tma_Q;
    FusedDecodeArgs output;
};

template<typename TmaParams>
__global__ void __launch_bounds__(FusedKernel::NUM_THREADS, 1)
flash_mla_fused_decode_h64_kernel(__grid_constant__ const SparseAttnDecodeParams params,
                                  __grid_constant__ const TmaParams tma_params) {
    FusedKernel::devfunc<true>(params, tma_params);
}

void run_fused_decode(const SparseAttnDecodeParams& params, const FusedDecodeArgs& output) {
    auto shape_Q = make_shape(params.h_q, params.d_qk, params.s_q, params.b);
    auto tma_Q = make_query_tma<FusedKernel::SmemLayoutQ>(params, shape_Q);
    FusedTmaParams<decltype(shape_Q), decltype(tma_Q)> tma_params{shape_Q, tma_Q, output};
    constexpr size_t smem = sizeof(FusedKernel::SharedMemoryPlan)
                          + sizeof(bf16) * cosize_v<FusedKernel::SmemLayoutS>
                          + sizeof(float) * FusedKernel::BLOCK_M;
    auto kernel = &flash_mla_fused_decode_h64_kernel<decltype(tma_params)>;
    KU_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kernel<<<std::min(params.b, params.num_sm), FusedKernel::NUM_THREADS, smem, params.stream>>>(params, tma_params);
    KU_CHECK_KERNEL_LAUNCH();
}

}

