#pragma once

#include "config.h"

#include "cuda_kernels/legacy/utils.h"
#include "../../etap_common.cuh"

namespace legacy::sm90::prefill::sparse_fwd {

using namespace cute;

// WG2 gathers BF16 KV. The two math warpgroups consume alternating blocks.
template<int D_QK, int H, bool HAVE_TOPK_LENGTH>
struct EtapKernel {

using Math = Etap<D_QK, H, 2>;
using SharedMemoryPlan = typename Math::SharedMemoryPlan;
static constexpr int NUM_THREADS = Math::NUM_THREADS;
static constexpr int B_TOPK = Math::B_TOPK;

static __device__ __forceinline__ int get_topk_length(const SparseAttnFwdParams &params, int s_q_idx) {
    int topk_length = params.topk;
    if constexpr (HAVE_TOPK_LENGTH) topk_length = min(topk_length, max(0, __ldg(params.topk_length + s_q_idx)));
    return topk_length;
}

static __device__ __forceinline__ void devfunc(const SparseAttnFwdParams &params) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)) || (defined(__CLION_IDE__) || defined(__VSCODE_IDE__))
    const unsigned warpgroup_idx = cutlass::canonical_warp_group_idx();
    const int idx_in_warpgroup = threadIdx.x % 128;

    extern __shared__ char wksp_buf[];
    SharedMemoryPlan &plan = *reinterpret_cast<SharedMemoryPlan*>(wksp_buf);

    Math::init_barriers(plan);

    if (warpgroup_idx < 2) {
        cutlass::arch::warpgroup_reg_alloc<216>();
        typename Math::Phases phases;
        CUTE_NO_UNROLL
        for (int s_q_idx = blockIdx.x; s_q_idx < params.s_q; s_q_idx += gridDim.x) {
            const int num_blocks = ku::ceil_div(get_topk_length(params, s_q_idx), int(B_TOPK));
            const int64_t row = int64_t(s_q_idx)*params.h_q;
            Math::compute(plan, phases, warpgroup_idx, num_blocks, params.sm_scale_div_log2, params.attn_sink, {
                params.out + int64_t(s_q_idx)*params.stride_out_s_q, params.stride_out_h_q,
                params.lse + row, params.max_logits + row
            });
        }
    } else {
        // Producer warpgroup
        cutlass::arch::warpgroup_reg_dealloc<72>();

        constexpr int GROUP_SIZE = 8, NUM_GROUPS = 128/GROUP_SIZE;
        constexpr int NUM_ROWS_PER_GROUP = B_TOPK / NUM_GROUPS;
        int idx_in_group = idx_in_warpgroup % GROUP_SIZE;
        int group_idx = idx_in_warpgroup / GROUP_SIZE;

        bf16* my_sKV_base = &(make_tensor(make_smem_ptr(plan.k[0].data()), typename Math::template SmemLayoutKTiles<1>{})(group_idx, idx_in_group*8));
        const bf16* my_gKV_base = params.kv + idx_in_group*8;
        int64_t cache_policy = createpolicy_evict_last();
        // Rows that are not 16B aligned fall back to scalar loads
        const bool is_kv_aligned = params.stride_kv_s_kv % 8 == 0 && (reinterpret_cast<uintptr_t>(params.kv) & 15) == 0;

        int free_phases = 0b11;    // Bit b: the phase to wait on bar_k_free[b][*]
        int q_free_phase = 0;
        bool is_first_query = true;

        CUTE_NO_UNROLL
        for (int s_q_idx = blockIdx.x; s_q_idx < params.s_q; s_q_idx += gridDim.x) {
            const int topk_length = get_topk_length(params, s_q_idx);
            const int num_blocks = ku::ceil_div(topk_length, (int)B_TOPK);
            const int* gIndices = params.indices + (int64_t)s_q_idx*params.stride_indices_s_q;

            // Q is free once both math warpgroups have issued their last QK of the previous query
            if (!is_first_query) {
                plan.bar_q_free.wait(q_free_phase);
                q_free_phase ^= 1;
            }
            is_first_query = false;
            const bf16* q = params.q + int64_t(s_q_idx)*params.stride_q_s_q;
            Math::load_q(plan, q, params.stride_q_h_q, idx_in_warpgroup);

            CUTE_NO_UNROLL
            for (int block_idx = 0; block_idx < num_blocks; ++block_idx) {
                const int buf = block_idx & 1;
                int64_t token_offsets[NUM_ROWS_PER_GROUP];
                bool is_token_valid[NUM_ROWS_PER_GROUP];
                CUTE_UNROLL
                for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                    int offs = block_idx*B_TOPK + local_row*NUM_GROUPS + group_idx;
                    int t = offs < topk_length ? __ldg(gIndices + offs) : -1;
                    is_token_valid[local_row] = t >= 0 && t < params.s_kv;
                    token_offsets[local_row] = is_token_valid[local_row] ? t*(int64_t)params.stride_kv_s_kv : 0;
                }

                CUTE_UNROLL
                for (int half = 0; half < 2; ++half) {
                    plan.bar_k_free[buf][half].wait((free_phases >> buf) & 1);
                    if (is_kv_aligned) {
                        CUTE_UNROLL
                        for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                            CUTE_UNROLL
                            for (int tile_idx = Math::k_half_begin(half); tile_idx < Math::k_half_end(half); ++tile_idx) {
                                cp_async_cacheglobal_l2_prefetch_256B(
                                    my_gKV_base + token_offsets[local_row] + tile_idx*64,
                                    my_sKV_base + (buf*B_TOPK*D_QK + tile_idx*(B_TOPK*64) + local_row*NUM_GROUPS*64),
                                    is_token_valid[local_row],
                                    cache_policy
                                );
                            }
                        }
                        cutlass::arch::cpasync_barrier_arrive_noinc((uint64_t*)(&plan.bar_k_ready[buf][half]));
                    } else {
                        CUTE_UNROLL
                        for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                            CUTE_UNROLL
                            for (int tile_idx = Math::k_half_begin(half); tile_idx < Math::k_half_end(half); ++tile_idx) {
                                bf16 chunk[8];
                                CUTE_UNROLL
                                for (int i = 0; i < 8; ++i)
                                    chunk[i] = is_token_valid[local_row] ? my_gKV_base[token_offsets[local_row] + tile_idx*64 + i] : bf16(0.0f);
                                *reinterpret_cast<uint4*>(my_sKV_base + (buf*B_TOPK*D_QK + tile_idx*(B_TOPK*64) + local_row*NUM_GROUPS*64)) =
                                    *reinterpret_cast<const uint4*>(chunk);
                            }
                        }
                        fence_view_async_shared();
                        plan.bar_k_ready[buf][half].arrive();
                    }
                }
                free_phases ^= 1 << buf;

                // Valid mask
                // NOTE: The buffer being free implies that the masking of its previous block has finished
                if (idx_in_group == 0) {
                    CUTE_UNROLL
                    for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row)
                        plan.is_kv_valid[buf][local_row*NUM_GROUPS + group_idx] = is_token_valid[local_row];
                    plan.bar_is_kv_valid_ready[buf].arrive();
                }
            }
        }
    }
#else
    if (cute::thread0()) {
        CUTE_INVALID_CONTROL_PATH("This kernel only supports sm90");
    }
#endif
}

};

template<typename Kernel>
__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 1)
sparse_attn_fwd_etap_kernel(__grid_constant__ const SparseAttnFwdParams params) {
    Kernel::devfunc(params);
}

template<int D_QK, int H, bool HAVE_TOPK_LENGTH>
void launch_etap(const SparseAttnFwdParams& params) {
    using Kernel = EtapKernel<D_QK, H, HAVE_TOPK_LENGTH>;
    auto kernel = &sparse_attn_fwd_etap_kernel<Kernel>;
    constexpr size_t smem_size = sizeof(typename Kernel::SharedMemoryPlan);
    KU_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    // Persistent: one CTA per SM walks over the queries
    kernel<<<std::min(params.s_q, params.num_sm), Kernel::NUM_THREADS, smem_size, params.stream>>>(params);
    KU_CHECK_KERNEL_LAUNCH();
}

template<int D_QK, bool HAVE_TOPK_LENGTH>
void run_etap(const SparseAttnFwdParams& params) {
    KU_ASSERT(params.d_qk == D_QK && params.d_v == 512 && params.h_kv == 1);
    if (params.s_q == 0) return;
    if (params.h_q == 8) {
        launch_etap<D_QK, 8, HAVE_TOPK_LENGTH>(params);
    } else if (params.h_q == 16) {
        launch_etap<D_QK, 16, HAVE_TOPK_LENGTH>(params);
    } else {
        KU_ASSERT(params.h_q == 32);
        launch_etap<D_QK, 32, HAVE_TOPK_LENGTH>(params);
    }
}

}
