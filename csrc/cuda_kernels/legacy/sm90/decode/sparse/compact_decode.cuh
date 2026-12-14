#pragma once

#include "splitkv_mla.h"

#include <cuda_fp8.h>
#include <math_constants.h>
#include <cutlass/barrier.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/cluster_launch.hpp>

#include <kerutils/kerutils.cuh>

#include "cuda_kernels/legacy/utils.h"
#include "components/dequant.h"
#include "components/helpers.h"
#include "config.h"
#include "compact.cuh"
#include "producer.cuh"
#include "../../prefill/sparse/head_major_output.cuh"

using namespace cute;

namespace legacy::sm90::decode::sparse {

namespace {

static constexpr float COMPACT_MAX_INIT_VAL = -1e30f;

template<typename Tensor0, typename Tensor1, typename Tensor2>
__forceinline__ __device__ void scale_softmax_compact(
    Tensor0 &rP,
    Tensor1 &rS,
    Tensor2 &rO,
    float scale_softmax_log2,
    float sScale[],
    float rM[2],
    float rL[2],
    bool is_kv_valid[],
    int idx_in_warpgroup
) {
    float scale_for_olds[2];
    CUTE_UNROLL
    for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
        Tensor cur_rP = flatten(rP(make_coord(_, local_row_idx, _), _, _));
        Tensor cur_rS = flatten(rS(make_coord(_, local_row_idx, _), _, _));
        Tensor cur_rO = flatten(rO(make_coord(_, local_row_idx, _), _, _));

        float cur_max = -INFINITY;
        CUTE_UNROLL
        for (int i = 0; i < size(cur_rP); ++i) {
            if (!is_kv_valid[(i & 1) + (i / 2) * 8 + (idx_in_warpgroup % 4) * 2])
                cur_rP(i) = -INFINITY;
            cur_max = max(cur_max, cur_rP(i));
        }
        cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 1));
        cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 2));

        cur_max *= scale_softmax_log2;
        float old_max = rM[local_row_idx];
        rM[local_row_idx] = max(cur_max, old_max);
        float scale_for_old = exp2f(old_max - rM[local_row_idx]);
        scale_for_olds[local_row_idx] = scale_for_old;

        CUTE_UNROLL
        for (int i = 0; i < size(cur_rO); ++i) {
            cur_rO(i) *= scale_for_old;
        }

        float cur_sum = 0.0f;
        CUTE_UNROLL
        for (int i = 0; i < size(cur_rP); ++i) {
            cur_rP(i) = exp2f(cur_rP(i) * scale_softmax_log2 - rM[local_row_idx]);
            cur_rS(i) = (bf16)cur_rP(i);
            cur_sum += cur_rP(i);
        }

        rL[local_row_idx] = rL[local_row_idx] * scale_for_old + cur_sum;
    }
    if (idx_in_warpgroup % 4 == 0) {
        *(float2*)(sScale + 2 * (idx_in_warpgroup / 4)) = *(float2*)(scale_for_olds);
    }
}

}  // namespace

struct CompactH64DecodeKernel {
    using Base = KernelTemplate<ModelType::V4, 64>;
    using SharedMemoryPlan = typename Base::SharedMemoryPlan;
    using NamedBarriers = typename Base::NamedBarriers;
    using SmemLayoutQ = typename Base::SmemLayoutQ;
    using SmemLayoutK = typename Base::SmemLayoutK;
    using SmemLayoutV = typename Base::SmemLayoutV;
    using SmemLayoutHalfV = typename Base::SmemLayoutHalfV;
    using SmemLayoutOBuf = typename Base::SmemLayoutOBuf;
    using SmemLayoutOAccumBuf = typename Base::SmemLayoutOAccumBuf;
    using SmemLayoutS = typename Base::SmemLayoutS;
    using TiledMMA_QK = typename Base::TiledMMA_QK;
    using TiledMMA_PV_LocalP = typename Base::TiledMMA_PV_LocalP;
    using TiledMMA_PV_RemoteP = typename Base::TiledMMA_PV_RemoteP;

    static constexpr int NUM_M_BLOCKS = Base::NUM_M_BLOCKS;
    static constexpr int CLUSTER_SIZE = Base::CLUSTER_SIZE;
    static constexpr int HEAD_DIM_K = Base::HEAD_DIM_K;
    static constexpr int HEAD_DIM_V = Base::HEAD_DIM_V;
    static constexpr int NUM_THREADS = Base::NUM_THREADS;
    static constexpr int BLOCK_M = Base::BLOCK_M;
    static constexpr int TOPK_BLOCK_SIZE = Base::TOPK_BLOCK_SIZE;
    static constexpr int NUM_K_BUFS = Base::NUM_K_BUFS;
    static constexpr int OBUF_SW = Base::OBUF_SW;

    static_assert(NUM_M_BLOCKS == 1 && CLUSTER_SIZE == 1);
    static_assert(HEAD_DIM_K == 512 && HEAD_DIM_V == 512);

    static __forceinline__ __device__ void sync_all_threads_unaligned() {
        if constexpr (CLUSTER_SIZE == 1) {
            // Applies the same unaligned barrier fix as FlashMLA #33 (@qimcis):
            // the three warpgroup branches reach distinct instruction sites.
            cutlass::arch::NamedBarrier(NUM_THREADS, NamedBarriers::batch_loop_sync)
                .arrive_and_wait_unaligned();
        } else {
            ku::barrier_cluster_arrive_relaxed();
            ku::barrier_cluster_wait_acquire();
        }
    }

    template<typename TensorRO, typename TensorGOAccum, typename TensorSOAccum>
    static __forceinline__ __device__ void store_o_split(
        TensorRO &rO,
        TensorGOAccum &gOAccum,
        TensorSOAccum &sOutputAccumBuf,
        float o_scales[2],
        int num_valid_seq_q,
        int warpgroup_idx,
        int idx_in_warpgroup
    ) {
        using cutlass::arch::NamedBarrier;
        CUTLASS_PRAGMA_UNROLL
        for (int idx = 0; idx < size(rO); idx += 2) {
            int row = (idx_in_warpgroup / 32) * 16 + (idx_in_warpgroup % 32 / 4) + (idx % 4 >= 2 ? 8 : 0);
            int col = warpgroup_idx * 256 + (idx_in_warpgroup % 4) * 2 + idx / 4 * 8;
            *(float2*)(&(sOutputAccumBuf(row, col))) = float2 {
                rO(idx) * o_scales[idx % 4 >= 2],
                rO(idx + 1) * o_scales[idx % 4 >= 2],
            };
        }
        cutlass::arch::fence_view_async_shared();
        NamedBarrier(256, NamedBarriers::epilogue_r2s_ready).arrive_and_wait_unaligned();

        if (elect_one_sync()) {
            CUTLASS_PRAGMA_UNROLL
            for (int local_row = 0; local_row < BLOCK_M / (256 / 32); ++local_row) {
                int row = local_row * (256 / 32) + (threadIdx.x / 32);
                if (row < num_valid_seq_q) {
                    SM90_BULK_COPY_S2G::copy(&sOutputAccumBuf(row, _0{}), &gOAccum(row, _0{}), HEAD_DIM_V * sizeof(float));
                }
            }
            cute::tma_store_arrive();
        }
    }

    template<typename TMAParams, typename Tensor0, typename Tensor2>
    static __forceinline__ __device__ void store_o_nosplit(
        Tensor0 &rO,
        Tensor2 &sOutputBuf,
        SharedMemoryPlan &plan,
        float o_scales[2],
        const TMAParams &tma_params,
        int batch_idx,
        int s_q_idx,
        int head_block_idx,
        int warpgroup_idx,
        int idx_in_warpgroup,
        const float *inverse_table
    ) {
        using cutlass::arch::NamedBarrier;
        Tensor sMyOutputBuf = local_tile(
            sOutputBuf, Shape<_64, _256>{}, make_coord(_0{}, warpgroup_idx));

        constexpr int NUM_CHUNKS_IN_SW_ATOM = OBUF_SW / 16;
        bf16* base_output_buf_ptrs[NUM_CHUNKS_IN_SW_ATOM];
        CUTE_UNROLL
        for (int i = 0; i < NUM_CHUNKS_IN_SW_ATOM; ++i) {
            base_output_buf_ptrs[i] = &sMyOutputBuf(
                (idx_in_warpgroup / 32) * 16 + idx_in_warpgroup % 16,
                idx_in_warpgroup % 32 / 16 * 8 + i * 16);
        }

        CUTE_UNROLL
        for (int idx = 0; idx < (HEAD_DIM_V / 2) / 16; idx += 1) {
            using bf16x2 = __nv_bfloat162;
            bf16x2 a01 = __float22bfloat162_rn(float2{rO(idx * 8 + 0) * o_scales[0], rO(idx * 8 + 1) * o_scales[0]});
            bf16x2 a23 = __float22bfloat162_rn(float2{rO(idx * 8 + 2) * o_scales[1], rO(idx * 8 + 3) * o_scales[1]});
            bf16x2 a45 = __float22bfloat162_rn(float2{rO(idx * 8 + 4) * o_scales[0], rO(idx * 8 + 5) * o_scales[0]});
            bf16x2 a67 = __float22bfloat162_rn(float2{rO(idx * 8 + 6) * o_scales[1], rO(idx * 8 + 7) * o_scales[1]});
            if (inverse_table && warpgroup_idx == 1 && idx >= 12) {
                // The high half of O is distributed in 16-column STSM tiles.
                int pair = (idx - 12) * 8 + idx_in_warpgroup % 4;
                a01 = rotate_bf16<true>(a01, inverse_table, pair);
                a23 = rotate_bf16<true>(a23, inverse_table, pair);
                a45 = rotate_bf16<true>(a45, inverse_table, pair + 4);
                a67 = rotate_bf16<true>(a67, inverse_table, pair + 4);
            }
            SM90_U32x4_STSM_N::copy(
                *reinterpret_cast<uint32_t*>(&a01),
                *reinterpret_cast<uint32_t*>(&a23),
                *reinterpret_cast<uint32_t*>(&a45),
                *reinterpret_cast<uint32_t*>(&a67),
                *reinterpret_cast<uint128_t*>(base_output_buf_ptrs[idx % 4] + (idx / 4 * 4) * 16 * 64)
            );
        }

        cutlass::arch::fence_view_async_shared();
        NamedBarrier(256, NamedBarriers::epilogue_r2s_ready).arrive_and_wait_unaligned();

        if (threadIdx.x == 0) {
            SM90_TMA_STORE_5D::copy(
                &tma_params.tensor_map_o,
                plan.u.oBuf.data(),
                0, head_block_idx * 64, 0,
                s_q_idx, batch_idx
            );
            cute::tma_store_arrive();
        }
    }

    template<typename TMAParams>
    static __device__ __forceinline__ void devfunc(
        const H64CompactDecodeParams &params,
        const TMAParams &tma_params
    ) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)) || (defined(__CLION_IDE__) || defined(__VSCODE_IDE__))
        using cutlass::arch::fence_view_async_shared;
        using cutlass::arch::NamedBarrier;

        constexpr int head_block_idx = 0;
        const int s_q_idx = blockIdx.y;
        const int partition_idx = blockIdx.z;
        const int warpgroup_idx = cutlass::canonical_warp_group_idx();
        const int idx_in_warpgroup = threadIdx.x % 128;
        const int warp_idx = cutlass::canonical_warp_idx_sync();

        extern __shared__ char wksp_buf[];
        SharedMemoryPlan &plan = *reinterpret_cast<SharedMemoryPlan*>(wksp_buf);
        Tensor sQ = make_tensor(make_smem_ptr(plan.q.data()), SmemLayoutQ{});
        Tensor sOBuf = make_tensor(make_smem_ptr(plan.u.oBuf.data()), SmemLayoutOBuf{});
        Tensor sOAccumBuf = make_tensor(make_smem_ptr(plan.u.oAccumBuf.data()), SmemLayoutOAccumBuf{});
        Tensor sS = make_tensor(make_smem_ptr(plan.s.data()), SmemLayoutS{});
        float* sM = plan.sM;
        float* sL = plan.sL;
        float* sScale = plan.sScale;

        if (warp_idx == 0 && elect_one_sync()) {
            cute::prefetch_tma_descriptor(tma_params.tma_Q.get_tma_descriptor());
            if (!params.h64_fp8_out) cute::prefetch_tma_descriptor(&tma_params.tensor_map_o);
        }

        // The single-CTA compact path never needs the two peer K barriers.
        static_assert(CLUSTER_SIZE == 1 && NUM_K_BUFS == 2);
        auto& s_ready = plan.bar_k_remote_ready[0];
        auto& s_free = plan.bar_k_remote_ready[1];
        if (warp_idx == 0 && elect_one_sync()) {
            plan.bar_q.init(1);
            s_ready.init(128);
            s_free.init(128);
            CUTE_UNROLL
            for (int i = 0; i < NUM_K_BUFS; ++i) {
                plan.bar_k_local_ready[i].init(128);
                plan.bar_k_avail[i].init(256);
            }
            cutlass::arch::fence_barrier_init();
        }
        ku::barrier_cluster_arrive_relaxed();
        // Publish initialized barriers before any TMA load (same fix as #33).
        ku::barrier_cluster_wait_acquire();

        int bar_phase_k = 0;

        // One query per partition, with equal fixed-width KV slices.
        const int row = partition_idx / params.h64_splits;
        const int split = partition_idx % params.h64_splits;
        const int blocks = (params.topk + params.extra_topk) / TOPK_BLOCK_SIZE;
        DecodingSchedMeta sched_meta{};
        sched_meta.begin_req_idx = sched_meta.end_req_idx = row;
        sched_meta.begin_block_idx = blocks * split / params.h64_splits;
        sched_meta.end_block_idx = blocks * (split + 1) / params.h64_splits;
        sched_meta.is_first_req_splitted = params.h64_splits > 1;

        if (warp_idx == 0 && elect_one_sync()) {
            Tensor gQ = flat_divide(
                tma_params.tma_Q.get_tma_tensor(tma_params.shape_Q)(_, _, s_q_idx, sched_meta.begin_req_idx),
                Tile<Int<BLOCK_M>, Int<HEAD_DIM_K>>{}
            )(_, _, head_block_idx, _0{});
            launch_tma_copy(tma_params.tma_Q, gQ, sQ, plan.bar_q, TMA::CacheHintSm90::EVICT_FIRST);
            plan.bar_q.arrive_and_expect_tx(BLOCK_M * HEAD_DIM_K * sizeof(bf16));
        }

        struct MainloopArgs {
            int start_block_idx, end_block_idx;
            bool is_no_split;
            int topk_length, extra_topk_length, num_orig_kv_blocks;
        };
        auto get_cur_req_info = [&](int batch_idx) -> MainloopArgs {
            MainloopArgs args;
            args.topk_length = params.topk_length ? params.topk_length[batch_idx] : params.topk;
            args.extra_topk_length = params.extra_topk_length ? params.extra_topk_length[batch_idx] : params.extra_topk;
            args.num_orig_kv_blocks = params.topk / TOPK_BLOCK_SIZE;
            args.start_block_idx = sched_meta.begin_block_idx;
            args.end_block_idx = sched_meta.end_block_idx;
            args.is_no_split = params.h64_splits == 1;
            return args;
        };

        if (warpgroup_idx == 0) {
            cutlass::arch::warpgroup_reg_alloc<192>();

            TiledMMA tiled_mma_QK = TiledMMA_QK{};
            ThrMMA thr_mma_QK = tiled_mma_QK.get_slice(idx_in_warpgroup);
            TiledMMA tiled_mma_PV = TiledMMA_PV_LocalP{};
            ThrMMA thr_mma_PV = tiled_mma_PV.get_slice(idx_in_warpgroup);

            float rL[2], rM[2];
            Tensor rO = partition_fragment_C(TiledMMA_PV_LocalP{}, Shape<Int<BLOCK_M>, Int<HEAD_DIM_V / 2>>{});
            Tensor rP = partition_fragment_C(TiledMMA_QK{}, Shape<Int<BLOCK_M>, Int<TOPK_BLOCK_SIZE>>{});
            Tensor rS = make_tensor<bf16>(partition_shape_A(TiledMMA_PV_LocalP{}, Shape<Int<BLOCK_M>, Int<TOPK_BLOCK_SIZE>>{}));

            float rAttn_sink[2] = {-CUDART_INF_F, -CUDART_INF_F};
            if (params.attn_sink != nullptr) {
                for (int i = 0; i < 2; ++i) {
                    int head_idx = head_block_idx * BLOCK_M + get_AorC_row_idx(i, idx_in_warpgroup);
                    rAttn_sink[i] = __ldg((float*)params.attn_sink + head_idx) * CUDART_L2E_F;
                }
            }

            #pragma unroll 1
            for (int batch_idx = sched_meta.begin_req_idx; batch_idx <= sched_meta.end_req_idx; ++batch_idx) {
                MainloopArgs args = get_cur_req_info(batch_idx);

                rL[0] = rL[1] = 0.0f;
                rM[0] = rM[1] = COMPACT_MAX_INIT_VAL;
                cute::fill(rO, 0.);

                plan.bar_q.wait((sched_meta.begin_req_idx - batch_idx) & 1);
                if (params.h64_forward) {
                    const float *rope = rope_row(params, batch_idx);
                    int pair = idx_in_warpgroup % 32;
                    #pragma unroll 4
                    for (int h = idx_in_warpgroup / 32; h < 64; h += 4) {
                        int d = 448 + pair * 2;
                        auto v = __floats2bfloat162_rn(float(sQ(h, d)), float(sQ(h, d + 1)));
                        auto z = __bfloat1622float2(rotate_bf16<false>(v, rope, pair));
                        sQ(h, d) = bf16(z.x);
                        sQ(h, d + 1) = bf16(z.y);
                    }
                    fence_view_async_shared();
                    NamedBarrier(128, NamedBarriers::warpgroup0_sync).arrive_and_wait_unaligned();
                }

                CUTE_NO_UNROLL
                for (int block_idx = args.start_block_idx; block_idx < args.end_block_idx; block_idx++) {
                    int buf_idx = (block_idx - args.start_block_idx) % NUM_K_BUFS;
                    Tensor sK = make_tensor(make_smem_ptr(plan.u.k[buf_idx].data()), SmemLayoutK{});
                    Tensor sV = make_tensor(make_smem_ptr(plan.u.k[buf_idx].data()), SmemLayoutHalfV{});

                    plan.bar_k_local_ready[buf_idx].wait((bar_phase_k >> buf_idx) & 1);

                    gemm<true, -1>(
                        tiled_mma_QK,
                        thr_mma_QK.partition_fragment_A(sQ),
                        thr_mma_QK.partition_fragment_B(sK),
                        rP
                    );

                    bar_phase_k ^= 1 << buf_idx;

                    cute::warpgroup_wait<0>();

                    if (block_idx != args.start_block_idx) {
                        s_free.wait((block_idx - args.start_block_idx - 1) & 1);
                    }

                    scale_softmax_compact(
                        rP, rS, rO, params.sm_scale_div_log2, sScale, rM, rL,
                        plan.is_kv_valid[buf_idx], idx_in_warpgroup);

                    Base::save_rPb_to_sP(rS, sS, idx_in_warpgroup);
                    fence_view_async_shared();

                    gemm<false, -1>(
                        tiled_mma_PV,
                        rS,
                        thr_mma_PV.partition_fragment_B(sV),
                        rO
                    );

                    s_ready.arrive();

                    cute::warpgroup_wait<0>();
                    plan.bar_k_avail[buf_idx].arrive();
                }

                if (threadIdx.x / 32 == 0 && elect_one_sync() && batch_idx != sched_meta.end_req_idx) {
                    Tensor gQ = flat_divide(
                        tma_params.tma_Q.get_tma_tensor(tma_params.shape_Q)(_, _, s_q_idx, batch_idx + 1),
                        Tile<Int<BLOCK_M>, Int<HEAD_DIM_K>>{}
                    )(_, _, head_block_idx, _0{});
                    launch_tma_copy(tma_params.tma_Q, gQ, sQ, plan.bar_q, TMA::CacheHintSm90::EVICT_FIRST);
                    plan.bar_q.arrive_and_expect_tx(BLOCK_M * HEAD_DIM_K * sizeof(bf16));
                }

                rL[0] += __shfl_xor_sync(0xffffffff, rL[0], 1);
                rL[0] += __shfl_xor_sync(0xffffffff, rL[0], 2);
                rL[1] += __shfl_xor_sync(0xffffffff, rL[1], 1);
                rL[1] += __shfl_xor_sync(0xffffffff, rL[1], 2);

                if (idx_in_warpgroup % 4 == 0) {
                    CUTE_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        int head_row = get_AorC_row_idx(i, idx_in_warpgroup);
                        sL[head_row] = rL[i];
                        sM[head_row] = rM[i];
                    }
                }

                float o_scales[2];
                CUTE_UNROLL
                for (int i = 0; i < 2; ++i) {
                    if (args.is_no_split) {
                        o_scales[i] = rL[i] == 0.0f ? 0.0f : __fdividef(1.0f, rL[i] + exp2f(rAttn_sink[i] - rM[i]));
                    } else {
                        o_scales[i] = rL[i] == 0.0f ? 0.0f : __fdividef(1.0f, rL[i]);
                    }
                    if (idx_in_warpgroup % 4 == 0) {
                        int head_row = get_AorC_row_idx(i, idx_in_warpgroup);
                        plan.sOScale[head_row] = o_scales[i];
                    }
                }

                // Drain the last consumer before moving ready to its output phase.
                const int tiles = args.end_block_idx - args.start_block_idx;
                if (tiles > 0) s_free.wait((tiles - 1) & 1);
                s_ready.arrive();
                // LSE reads sM/sL from other WG0 warps after this publication.
                s_ready.wait(tiles & 1);

                CUTE_UNROLL
                for (int i = 0; i < 2; ++i) {
                    rL[i] = rL[i] == 0.0f ? 1.0f : rL[i];
                }

                int start_head_idx = head_block_idx * BLOCK_M;
                int num_valid_seq_q = min(params.h_q - start_head_idx, BLOCK_M);
                if (args.is_no_split) {
                    float* gSoftmaxLse = (float*)params.lse + batch_idx * params.stride_lse_b + s_q_idx * params.stride_lse_s_q + start_head_idx;
                    const float* inv_rope_table = params.h64_inverse ? rope_row(params, batch_idx) : nullptr;
                    if (params.h64_fp8_out) {
                        // Reuse #46's register-to-E4M3 epilogue. No BF16 output buffer.
                        const legacy::sm90::HeadMajorFp8Args fp8{
                            nullptr, inv_rope_table, params.h64_fp8_out, params.h64_sf,
                            params.h64_sf_group, params.h64_sf_block};
                        legacy::sm90::prefill::sparse_fwd::store_head_major_prefill<0, true>(
                            rO, o_scales, fp8, batch_idx, idx_in_warpgroup);
                    } else {
                        store_o_nosplit(
                            rO, sOBuf, plan, o_scales, tma_params, batch_idx, s_q_idx,
                            head_block_idx, warpgroup_idx, idx_in_warpgroup, inv_rope_table);
                    }

                    int i = threadIdx.x;
                    if (i < num_valid_seq_q) {
                        float cur_L = sL[i];
                        gSoftmaxLse[i] = cur_L == 0.0f ? INFINITY : logf(cur_L) + sM[i] / (float)M_LOG2E;
                    }

                    cute::tma_store_wait<0>();
                } else {
                    int split_idx = partition_idx;
                    float* oaccum_ptr = (float*)params.o_accum + split_idx * params.stride_o_accum_split + s_q_idx * params.stride_o_accum_s_q + start_head_idx * params.stride_o_accum_h_q;
                    float* gSoftmaxLseAccum = (float*)params.lse_accum + split_idx * params.stride_lse_accum_split + s_q_idx * params.stride_lse_accum_s_q + start_head_idx;
                    Tensor gOAccum = make_tensor(make_gmem_ptr(oaccum_ptr), make_layout(
                        Shape<Int<BLOCK_M>, Int<HEAD_DIM_V>>{},
                        make_stride(params.stride_o_accum_h_q, _1{})
                    ));
                    sync_all_threads_unaligned();
                    store_o_split(
                        rO, gOAccum, sOAccumBuf, o_scales,
                        num_valid_seq_q, warpgroup_idx, idx_in_warpgroup);

                    int i = threadIdx.x;
                    if (i < num_valid_seq_q) {
                        float cur_L = sL[i];
                        gSoftmaxLseAccum[i] = cur_L == 0.0f ? -INFINITY : log2f(cur_L) + sM[i];
                    }

                    cute::tma_store_wait<0>();
                }

                sync_all_threads_unaligned();
            }
        } else if (warpgroup_idx == 1) {
            cutlass::arch::warpgroup_reg_dealloc<160>();

            TiledMMA tiled_mma_PV = TiledMMA_PV_RemoteP{};
            ThrMMA thr_mma_PV = tiled_mma_PV.get_slice(idx_in_warpgroup);
            Tensor rO = partition_fragment_C(tiled_mma_PV, Shape<Int<BLOCK_M>, Int<HEAD_DIM_V / 2>>{});

            #pragma unroll 1
            for (int batch_idx = sched_meta.begin_req_idx; batch_idx <= sched_meta.end_req_idx; ++batch_idx) {
                MainloopArgs args = get_cur_req_info(batch_idx);
                cute::fill(rO, 0.);

                CUTE_NO_UNROLL
                for (int block_idx = args.start_block_idx; block_idx < args.end_block_idx; block_idx++) {
                    int buf_idx = (block_idx - args.start_block_idx) % NUM_K_BUFS;
                    Tensor sV = make_tensor(
                        make_smem_ptr(plan.u.k[buf_idx].data() + (SmemLayoutV{})(_256{}, _0{})),
                        SmemLayoutHalfV{});

                    // Local tile parity starts at zero even for a nonzero split offset.
                    s_ready.wait((block_idx - args.start_block_idx) & 1);

                    float cur_scales[2];
                    *(float2*)cur_scales = *(float2*)(sScale + (idx_in_warpgroup / 4) * 2);
                    CUTE_UNROLL
                    for (int local_row_idx = 0; local_row_idx < 2; ++local_row_idx) {
                        Tensor cur_rO = flatten(rO(make_coord(_, local_row_idx, _), _, _));
                        CUTE_UNROLL
                        for (int i = 0; i < size(cur_rO); ++i) {
                            cur_rO(i) *= cur_scales[local_row_idx];
                        }
                    }

                    gemm<false, -1>(
                        tiled_mma_PV,
                        thr_mma_PV.partition_fragment_A(sS),
                        thr_mma_PV.partition_fragment_B(sV),
                        rO
                    );
                    cute::warpgroup_wait<0>();
                    plan.bar_k_avail[buf_idx].arrive();

                    // Also release the last tile before WG0 publishes output scales.
                    s_free.arrive();
                }

                s_ready.wait((args.end_block_idx - args.start_block_idx) & 1);

                float o_scales[2];
                CUTE_UNROLL
                for (int i = 0; i < 2; ++i) {
                    int head_row = get_AorC_row_idx(i, idx_in_warpgroup);
                    o_scales[i] = plan.sOScale[head_row];
                }

                int start_head_idx = head_block_idx * BLOCK_M;
                int num_valid_seq_q = min(params.h_q - start_head_idx, BLOCK_M);
                if (args.is_no_split) {
                    const float* inv_rope_table = params.h64_inverse ? rope_row(params, batch_idx) : nullptr;
                    if (params.h64_fp8_out) {
                        // Reuse #46's register-to-E4M3 epilogue. No BF16 output buffer.
                        const legacy::sm90::HeadMajorFp8Args fp8{
                            nullptr, inv_rope_table, params.h64_fp8_out, params.h64_sf,
                            params.h64_sf_group, params.h64_sf_block};
                        legacy::sm90::prefill::sparse_fwd::store_head_major_prefill<256, true>(
                            rO, o_scales, fp8, batch_idx, idx_in_warpgroup);
                    } else {
                        store_o_nosplit(
                            rO, sOBuf, plan, o_scales, tma_params, batch_idx, s_q_idx,
                            head_block_idx, warpgroup_idx, idx_in_warpgroup, inv_rope_table);
                    }
                    cute::tma_store_wait<0>();
                } else {
                    int split_idx = partition_idx;
                    float* oaccum_ptr = (float*)params.o_accum + split_idx * params.stride_o_accum_split + s_q_idx * params.stride_o_accum_s_q + start_head_idx * params.stride_o_accum_h_q;
                    Tensor gOAccum = make_tensor(make_gmem_ptr(oaccum_ptr), make_layout(
                        Shape<Int<BLOCK_M>, Int<HEAD_DIM_V>>{},
                        make_stride(params.stride_o_accum_h_q, _1{})
                    ));
                    sync_all_threads_unaligned();
                    store_o_split(
                        rO, gOAccum, sOAccumBuf, o_scales,
                        num_valid_seq_q, warpgroup_idx, idx_in_warpgroup);
                    cute::tma_store_wait<0>();
                }

                sync_all_threads_unaligned();
            }
        } else {
            // Producer warpgroup: directly prefetch and unpack 528 B MXFP8 / 288 B NVFP4 rows.
            cutlass::arch::warpgroup_reg_dealloc<152>();

            static constexpr int NUM_TOKENS_PER_THREAD = 2;
            static constexpr int NUM_TOKENS_PER_ROUND = 32;
            int producer_warp_idx = __shfl_sync(0xffffffff, idx_in_warpgroup / 32, 0);
            int lane_idx = idx_in_warpgroup % 32;
            int my_token_idx_base = producer_warp_idx * 8 + lane_idx % 8;

            CUTE_NO_UNROLL
            for (int batch_idx = sched_meta.begin_req_idx; batch_idx <= sched_meta.end_req_idx; ++batch_idx) {
                MainloopArgs args = get_cur_req_info(batch_idx);
                int* gIndices = params.indices + batch_idx * params.stride_indices_b + s_q_idx * params.stride_indices_s_q;
                int* gExtraIndices = params.extra_indices
                    ? (params.extra_indices + batch_idx * params.stride_extra_indices_b + s_q_idx * params.stride_extra_indices_s_q)
                    : nullptr;

                int nxt_token_indexs[NUM_TOKENS_PER_THREAD];
                CUTE_UNROLL
                for (int round = 0; round < NUM_TOKENS_PER_THREAD; ++round) {
                    if (args.start_block_idx < args.num_orig_kv_blocks && args.start_block_idx < args.end_block_idx) {
                        nxt_token_indexs[round] = __ldg(
                            gIndices + args.start_block_idx * TOPK_BLOCK_SIZE + round * NUM_TOKENS_PER_ROUND + my_token_idx_base);
                    }
                }

                struct IsOrigBlock {};
                struct IsExtraBlock {};
                struct IsFirstExtraBlock {};
                struct IsNotFirstExtraBlock {};

                auto process_one_block = [&](int block_idx, auto is_extra_block_t, auto is_first_extra_block_t) {
                    static constexpr bool IS_EXTRA_BLOCK = std::is_same_v<decltype(is_extra_block_t), IsExtraBlock>;
                    static constexpr bool IS_FIRST_EXTRA_BLOCK = std::is_same_v<decltype(is_first_extra_block_t), IsFirstExtraBlock>;
                    int buf_idx = (block_idx - args.start_block_idx) % NUM_K_BUFS;

                    int* indices_base;
                    int page_block_size;
                    int64_t k_block_stride, k_row_stride;
                    const unsigned char* k_ptr;
                    if constexpr (!IS_EXTRA_BLOCK) {
                        indices_base = gIndices + block_idx * TOPK_BLOCK_SIZE;
                        page_block_size = params.page_block_size;
                        k_block_stride = params.stride_kv_block;
                        k_row_stride = params.stride_kv_row;
                        k_ptr = reinterpret_cast<const unsigned char*>(params.kv);
                    } else {
                        indices_base = gExtraIndices + (block_idx - args.num_orig_kv_blocks) * TOPK_BLOCK_SIZE;
                        page_block_size = params.extra_page_block_size;
                        k_block_stride = params.stride_extra_kv_block;
                        k_row_stride = params.stride_extra_kv_row;
                        k_ptr = reinterpret_cast<const unsigned char*>(params.extra_kv);
                    }
                    int topk_length = IS_EXTRA_BLOCK ? args.extra_topk_length : args.topk_length;
                    int rel_block_idx = IS_EXTRA_BLOCK ? (block_idx - args.num_orig_kv_blocks) : block_idx;
                    const int64_t slots = int64_t(page_block_size) *
                        (IS_EXTRA_BLOCK ? params.extra_num_blocks : params.num_blocks);

                    CUTE_UNROLL
                    for (int round = 0; round < NUM_TOKENS_PER_THREAD; ++round) {
                        int my_token_idx = my_token_idx_base + round * NUM_TOKENS_PER_ROUND;

                        int token_index;
                        if constexpr (!IS_EXTRA_BLOCK) {
                            token_index = nxt_token_indexs[round];
                            if (block_idx + 1 < min(args.num_orig_kv_blocks, args.end_block_idx)) {
                                nxt_token_indexs[round] = __ldg(gIndices + (block_idx + 1) * TOPK_BLOCK_SIZE + my_token_idx);
                            }
                        } else {
                            if constexpr (IS_FIRST_EXTRA_BLOCK) {
                                token_index = __ldg(gExtraIndices + (block_idx - args.num_orig_kv_blocks) * TOPK_BLOCK_SIZE + my_token_idx);
                            } else {
                                token_index = nxt_token_indexs[round];
                            }
                            if (block_idx + 1 < args.end_block_idx) {
                                nxt_token_indexs[round] = __ldg(gExtraIndices + (block_idx + 1 - args.num_orig_kv_blocks) * TOPK_BLOCK_SIZE + my_token_idx);
                            }
                        }

                        bool valid = token_index >= 0 && token_index < slots &&
                            rel_block_idx * TOPK_BLOCK_SIZE + my_token_idx < topk_length;
                        unsigned slot = valid ? unsigned(token_index) : 0;
                        unsigned page = slot / unsigned(page_block_size);
                        unsigned offset = slot % unsigned(page_block_size);
                        auto record = k_ptr + page * k_block_stride + offset * k_row_stride;
                        auto payload = prefetch_row<IS_EXTRA_BLOCK>(record, lane_idx / 8);
                        if (round == 0) {
                            plan.bar_k_avail[buf_idx].wait(((bar_phase_k >> buf_idx) & 1) ^ 1);
                        }
                        publish_row<IS_EXTRA_BLOCK>(
                            payload, lane_idx / 8, valid,
                            plan.u.k[buf_idx].data() + my_token_idx * 8);
                    }

                    fence_view_async_shared();

                    if (idx_in_warpgroup < 32) {
                        auto is_index_valid = [&](int index, int offset_within_thread) -> bool {
                            return index >= 0 && index < slots &&
                                rel_block_idx * TOPK_BLOCK_SIZE + lane_idx * 2 + offset_within_thread < topk_length;
                        };
                        int2 indices = __ldg((int2*)(indices_base + lane_idx * 2));
                        *(char2*)(&plan.is_kv_valid[buf_idx][lane_idx * 2]) = {
                            is_index_valid(indices.x, 0),
                            is_index_valid(indices.y, 1)
                        };
                    }

                    plan.bar_k_local_ready[buf_idx].arrive();
                    bar_phase_k ^= 1 << buf_idx;
                };

                CUTE_NO_UNROLL
                for (int block_idx = args.start_block_idx; block_idx < min(args.num_orig_kv_blocks, args.end_block_idx); ++block_idx) {
                    process_one_block(block_idx, IsOrigBlock{}, IsNotFirstExtraBlock{});
                }

                if (args.num_orig_kv_blocks < args.end_block_idx) {
                    process_one_block(max(args.start_block_idx, args.num_orig_kv_blocks), IsExtraBlock{}, IsFirstExtraBlock{});
                }
                CUTE_NO_UNROLL
                for (int block_idx = max(args.start_block_idx, args.num_orig_kv_blocks) + 1; block_idx < args.end_block_idx; ++block_idx) {
                    process_one_block(block_idx, IsExtraBlock{}, IsNotFirstExtraBlock{});
                }

                if (!args.is_no_split) {
                    sync_all_threads_unaligned();
                }

                sync_all_threads_unaligned();
            }
        }
#else
        if (cute::thread0()) {
            CUTE_INVALID_CONTROL_PATH("This kernel only supports sm90");
        }
#endif
    }

    static void run(const H64CompactDecodeParams &params);
};

template<typename TMAParams>
__global__ void __launch_bounds__(CompactH64DecodeKernel::NUM_THREADS, 1, CompactH64DecodeKernel::CLUSTER_SIZE)
flash_fwd_h64_compact_decode_kernel(
    __grid_constant__ const H64CompactDecodeParams params,
    __grid_constant__ const TMAParams tma_params
) {
    CompactH64DecodeKernel::devfunc(params, tma_params);
}

inline void CompactH64DecodeKernel::run(const H64CompactDecodeParams &params) {
    KU_ASSERT(params.h_kv == 1);
    KU_ASSERT(params.topk % TOPK_BLOCK_SIZE == 0);
    KU_ASSERT(params.d_qk == HEAD_DIM_K);
    KU_ASSERT(params.d_v == HEAD_DIM_V);
    KU_ASSERT(params.h_q % BLOCK_M == 0);
    KU_ASSERT(params.stride_kv_row == 528);
    KU_ASSERT(params.extra_kv == nullptr || params.stride_extra_kv_row == 288);

    auto shape_Q = make_shape(params.h_q, params.d_qk, params.s_q, params.b);
    auto tma_Q = cute::make_tma_copy(
        SM90_TMA_LOAD{},
        make_tensor(
            make_gmem_ptr((bf16*)params.q),
            make_layout(
                shape_Q,
                make_stride(params.stride_q_h_q, _1{}, params.stride_q_s_q, params.stride_q_b)
            )
        ),
        SmemLayoutQ{}
    );

    CUtensorMap tensor_map_o{};
    if (!params.h64_fp8_out) {
        uint64_t size[5] = {OBUF_SW, (unsigned long)params.h_q, HEAD_DIM_V / OBUF_SW, (unsigned long)params.s_q, (unsigned long)params.b};
        uint64_t stride[4] = {params.stride_o_h_q * sizeof(bf16), OBUF_SW * sizeof(bf16), params.stride_o_s_q * sizeof(bf16), params.stride_o_b * sizeof(bf16)};
        uint32_t box_size[5] = {OBUF_SW, BLOCK_M, HEAD_DIM_V / OBUF_SW, 1, 1};
        uint32_t elem_stride[5] = {1, 1, 1, 1, 1};
        CUresult res = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
            &tensor_map_o,
            CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
            5,
            params.out,
            size,
            stride,
            box_size,
            elem_stride,
            CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
            OBUF_SW == 64 ? CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B :
                OBUF_SW == 32 ? CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B :
                OBUF_SW == 16 ? CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B :
                CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
            CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
        );
        KU_ASSERT(res == CUresult::CUDA_SUCCESS);
    }

    typename Base::template TmaParams<decltype(shape_Q), decltype(tma_Q)> tma_params = {
        shape_Q, tma_Q,
        tensor_map_o
    };
    auto mla_kernel = &flash_fwd_h64_compact_decode_kernel<decltype(tma_params)>;

    constexpr size_t smem_size = sizeof(SharedMemoryPlan);
    KU_CUDA_CHECK(cudaFuncSetAttribute(mla_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

    cutlass::ClusterLaunchParams launch_params = {
        dim3(NUM_M_BLOCKS, params.s_q, params.num_sm_parts),
        dim3(NUM_THREADS, 1, 1),
        dim3(CLUSTER_SIZE, 1, 1),
        smem_size,
        params.stream
    };
    cutlass::launch_kernel_on_cluster(
        launch_params, (void*)mla_kernel, params, tma_params
    );
    KU_CHECK_KERNEL_LAUNCH();
}

}  // namespace legacy::sm90::decode::sparse
