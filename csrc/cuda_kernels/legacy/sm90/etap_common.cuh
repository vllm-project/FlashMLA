#pragma once

#include <cute/tensor.hpp>
#include <cutlass/arch/reg_reconfig.h>

#include "cuda_kernels/defines.h"
#include "params.h"
#include "helpers.h"

namespace legacy::sm90 {

using namespace cute;

// ETAP (transposed attention) for h_q = 8 / 16 / 32 and D_QK = 512 / 576. Keys
// sit on the WGMMA M dim and heads on the N dim, so small head counts need no
// padding:
//   S^T [64 keys x H] = K Q^T,    O^T [512 x H] = V^T P^T
// V is the first 512 dims of every KV row, so for D_QK = 576 the trailing RoPE
// tile only enters the QK GEMM.
// A producer supplies Q and 64-key KV blocks. Each math warpgroup consumes
// its own buffer and accumulates a full O^T with online softmax. Only the
// epilogue exchanges partial results between warpgroups.
template<int D_QK, int H, int NUM_MATH_WARPGROUPS, bool SPLIT = false>
struct Etap {

static_assert(is_sm90_small_heads_h_q(H));
static_assert(D_QK == 512 || D_QK == 576);
static_assert(NUM_MATH_WARPGROUPS == 1 || NUM_MATH_WARPGROUPS == 2);
static constexpr int D_V = 512;
static constexpr int NUM_KTILES = D_QK/64;         // 64-element tiles along d_qk (8 or 9)
static constexpr int HALF_KTILES = NUM_KTILES/2;   // Tiles in the first half of a KV buffer; the
                                                   // second half also holds the trailing RoPE tile.
static constexpr int B_TOPK = 64;
static constexpr int NUM_THREADS = 128*(NUM_MATH_WARPGROUPS + 1);
static constexpr int OUTPUT_DIMS = D_V / NUM_MATH_WARPGROUPS;
static constexpr float MAX_INIT_VAL = -1e30;
static constexpr int NUM_COLS = H/4;      // Head columns held by each thread of a 64xH accumulator
static constexpr int O_LD = D_V + 8;      // Padded row stride of the output staging tile
// BF16 keeps 8 bits of P, the largest rounding error of this kernel. With one math warpgroup (decode
// of up to 16 heads, and 32-head V3.2 SplitKV) P is stored as BF16(P) + BF16(P - BF16(P)), and both
// terms go into the FP32 accumulator. Kernels with two math warpgroups keep one term.
static constexpr bool SPLIT_P = NUM_MATH_WARPGROUPS == 1;

template<int NUM_TILES>
using SmemLayoutKTiles = decltype(coalesce(tile_to_shape(
    GMMA::Layout_SW128_Atom<bf16, GMMA::Major::K>{},
    Shape<Int<B_TOPK>, Int<64*NUM_TILES>>{},
    Step<_1, _2>{}
), Shape<_1, _1>{}));

using SmemLayoutQ = decltype(coalesce(tile_to_shape(
    GMMA::Layout_K_SW128_Atom<bf16>{},
    Shape<Int<H>, Int<D_QK>>{},
    Step<_1, _2>{}
), Shape<_1, _1>{}));
using SmemLayoutK = SmemLayoutKTiles<D_QK/64>;
// V^T over half of the value dims, i.e. an MN-major view of 4 K tiles
using SmemLayoutHalfVt = decltype(composition(
    SmemLayoutKTiles<D_V/64/2>{},
    Layout<Shape<Int<D_V/2>, Int<B_TOPK>>, Stride<Int<B_TOPK>, _1>>{}
));
// P^T is the K-major B operand of the PV GEMM: [head][key]
using SmemLayoutP = decltype(coalesce(tile_to_shape(
    GMMA::Layout_K_SW128_Atom<bf16>{},
    Shape<Int<H>, Int<B_TOPK>>{}
), Shape<_1, _1>{}));
using SmemLayoutPTransposed = decltype(composition(
    SmemLayoutP{},
    Layout<Shape<Int<B_TOPK>, Int<H>>, Stride<Int<H>, _1>>{}
));
// O [head][dim] with a padded row stride, viewed as (dim, head)
using SmemLayoutOTransposed = Layout<Shape<Int<OUTPUT_DIMS>, Int<H>>, Stride<_1, Int<O_LD>>>;

// fp32 elements of half of a warpgroup's O^T accumulator
static constexpr int HALF_O = D_V/2*H/128;

struct SharedMemoryPlan {
    array_aligned<bf16, cosize_v<SmemLayoutQ>, 1024> q;
    array_aligned<bf16, cosize_v<SmemLayoutK>, 1024> k[NUM_MATH_WARPGROUPS];
    array_aligned<bf16, cosize_v<SmemLayoutP>, 1024> p[NUM_MATH_WARPGROUPS][SPLIT_P ? 2 : 1];     // [WG][term]
    union {
        float exchange[HALF_O*128];     // Half of a partial O^T, indexed [elem][thread]
        bf16 o[H*O_LD];
    } epilogue;
    float col_max[NUM_MATH_WARPGROUPS][4][H];             // Per-warp column max of the current block, [WG][warp][head]
    float col_sum[NUM_MATH_WARPGROUPS][4][H], final_max[NUM_MATH_WARPGROUPS][H];
    bool is_kv_valid[NUM_MATH_WARPGROUPS][B_TOPK];
    // [buffer][half]: half 0 / 1 holds value dims [0, 256) / [256, 512)
    transac_bar_t bar_q_ready, bar_q_free;
    transac_bar_t bar_k_ready[NUM_MATH_WARPGROUPS][2], bar_k_free[NUM_MATH_WARPGROUPS][2];
    transac_bar_t bar_is_kv_valid_ready[NUM_MATH_WARPGROUPS], bar_epilogue;
};
static_assert(sizeof(SharedMemoryPlan::k[0]) == B_TOPK*D_QK*sizeof(bf16));

// Tiles of the first ([0, HALF_KTILES)) and second ([HALF_KTILES, NUM_KTILES)) half of a
// KV buffer. The math warpgroup releases each half after the matching half of the PV,
// so the producer can refill it while the other half is still in use.
static constexpr int k_half_begin(int half) { return half ? HALF_KTILES : 0; }
static constexpr int k_half_end(int half) { return half ? NUM_KTILES : HALF_KTILES; }

using TiledMMA_QK = decltype(make_tiled_mma(
    SM90::GMMA::ss_op_selector<bf16, bf16, float, Shape<_64, Int<H>, _16>, GMMA::Major::K, GMMA::Major::K>(),
    Layout<Shape<_1, _1, _1>>{}
));

using TiledMMA_PV = decltype(make_tiled_mma(
    SM90::GMMA::ss_op_selector<bf16, bf16, float, Shape<_64, Int<H>, _16>, GMMA::Major::MN, GMMA::Major::K>(),
    Layout<Shape<_1, _1, _1>>{}
));

// Transposing stmatrix for a 64xH accumulator; a warp holds 16 x H of it.
using STSM_T = std::conditional_t<H == 8, SM90_U16x4_STSM_T, SM90_U16x8_STSM_T>;

enum NamedBarriers : uint32_t {
    wg0_sync = 0,
    wg1_sync = 1
};

static __device__ __forceinline__ void sync_epilogue(SharedMemoryPlan& plan, int& phase) {
    // A phase-tracked barrier orders both directions of the exchange and its
    // reuse as output staging, including across persistent query iterations.
    if constexpr (NUM_MATH_WARPGROUPS == 1) {
        NamedBarrier(128, NamedBarriers::wg0_sync).arrive_and_wait_unaligned();
    } else {
        plan.bar_epilogue.arrive();
        plan.bar_epilogue.wait(phase);
        phase ^= 1;
    }
}

// Head column of the s-th column slot of this thread in a 64xH accumulator
static __device__ __forceinline__ int get_col(int s, int idx_in_warpgroup) {
    return 8*(s/2) + (idx_in_warpgroup%4)*2 + (s&1);
}

// Column slot of the i-th element of this thread in an mxH accumulator
static __device__ __forceinline__ constexpr int get_col_slot(int i) {
    return (i % (H/2))/4*2 + (i&1);
}

static __device__ __forceinline__ void init_barriers(SharedMemoryPlan& plan) {
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    if (warp_idx == 0 && elect_one_sync()) {
        CUTE_UNROLL
        for (int buf = 0; buf < NUM_MATH_WARPGROUPS; ++buf) {
            CUTE_UNROLL
            for (int half = 0; half < 2; ++half) {
                plan.bar_k_ready[buf][half].init(128);
                plan.bar_k_free[buf][half].init(128);
            }
            plan.bar_is_kv_valid_ready[buf].init(16);
        }
        plan.bar_q_ready.init(128);
        plan.bar_q_free.init(128*NUM_MATH_WARPGROUPS);
        plan.bar_epilogue.init(128*NUM_MATH_WARPGROUPS);
        fence_barrier_init();
    }
    __syncthreads();
}

// The producer signals bar_q_ready once Q is in shared memory.
static __device__ __forceinline__ void load_q(
    SharedMemoryPlan& plan, const bf16* q, int64_t stride_q_h_q, int tid
) {
    Tensor sQ = make_tensor(make_smem_ptr(plan.q.data()), SmemLayoutQ{});
    if (stride_q_h_q % 8 == 0 && (reinterpret_cast<uintptr_t>(q) & 15) == 0) {
        CUTE_UNROLL
        for (int i = tid; i < H*(D_QK/8); i += 128) {
            int row = i / (D_QK/8), col = (i % (D_QK/8))*8;
            uint32_t dst = cute::cast_smem_ptr_to_uint(&sQ(row, col));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(q + row*stride_q_h_q + col));
        }
        cutlass::arch::cpasync_barrier_arrive_noinc((uint64_t*)(&plan.bar_q_ready));
    } else {
        for (int i = tid; i < H*D_QK; i += 128) {
            sQ(i / D_QK, i % D_QK) = q[(i / D_QK)*stride_q_h_q + i % D_QK];
        }
        fence_view_async_shared();
        plan.bar_q_ready.arrive();
    }
}

// Each math warpgroup tracks the phases across persistent query iterations.
struct Phases {
    int k = 0, q = 0, epilogue = 0;
};

// SplitKV stores FP32 partials and base-2 LSE for combine. Prefill and
// unsplit decode store BF16 output and natural-log LSE directly.
using OutputType = std::conditional_t<SPLIT, float, bf16>;
struct Output {
    OutputType* data;
    int stride_h_q;
    float* lse;
    float* max_logits = nullptr;  // Prefill only
};

template<typename Fragment>
static __device__ __forceinline__ void store_output(
    SharedMemoryPlan& plan, int& epilogue_phase, int warpgroup_idx, int idx_in_warpgroup,
    const Fragment& rOb, Output output
) {
    if constexpr (SPLIT) {
        // Keep partial outputs in FP32. A BF16 staging conversion here would
        // add another rounding before SplitKV combines the partial results.
        auto coords = TiledMMA_PV{}.get_slice(idx_in_warpgroup).partition_C(
            make_identity_tensor(Shape<Int<OUTPUT_DIMS>, Int<H>>{}));
        CUTE_UNROLL
        for (int i = 0; i < size(rOb); ++i) {
            const int dim = warpgroup_idx*OUTPUT_DIMS + get<0>(coords(i));
            const int head = get<1>(coords(i));
            output.data[head*output.stride_h_q + dim] = rOb(i);
        }
    } else {
        // O^T -> sO [head][dim], reusing the exchange buffer
        {
            Tensor sOt = make_tensor(make_smem_ptr(plan.epilogue.o + warpgroup_idx*OUTPUT_DIMS), SmemLayoutOTransposed{});
            auto r2s_copy = make_tiled_copy_C(Copy_Atom<STSM_T, bf16>{}, TiledMMA_PV{});
            ThrCopy thr_copy = r2s_copy.get_slice(idx_in_warpgroup);
            cute::copy(r2s_copy, thr_copy.retile_S(rOb), thr_copy.partition_D(sOt));
        }
        sync_epilogue(plan, epilogue_phase);

        // `out` may be a head slice of a padded buffer, so index through the
        // output strides; the vector path additionally needs 16B-aligned rows.
        // The next query's epilogue only rewrites the buffer after its first
        // epilogue barrier, which both warpgroups reach after this store.
        const bf16* sO = plan.epilogue.o;
        if ((reinterpret_cast<uintptr_t>(output.data) & 15) == 0 && output.stride_h_q % 8 == 0) {
            for (int i = threadIdx.x; i < H*(D_V/8); i += 128*NUM_MATH_WARPGROUPS) {
                int head = i / (D_V/8), col = (i % (D_V/8))*8;
                *reinterpret_cast<uint4*>(output.data + (int64_t)head*output.stride_h_q + col) =
                    *reinterpret_cast<const uint4*>(sO + head*O_LD + col);
            }
        } else {
            for (int i = threadIdx.x; i < H*D_V; i += 128*NUM_MATH_WARPGROUPS) {
                int head = i / D_V, col = i % D_V;
                output.data[(int64_t)head*output.stride_h_q + col] = sO[head*O_LD + col];
            }
        }
    }
}

static __device__ __forceinline__ void compute(
    SharedMemoryPlan& plan, Phases& phases, int warpgroup_idx, int num_blocks, float scale,
    const float* attn_sink, Output output
) {
    const int idx_in_warpgroup = threadIdx.x % 128;
    const int lane_idx = threadIdx.x % 32;
    const int warp_in_wg = idx_in_warpgroup / 32;
    const int row0 = get_AorC_row_idx(0, idx_in_warpgroup);
    const int row1 = get_AorC_row_idx(1, idx_in_warpgroup);
    const uint32_t wg_sync = warpgroup_idx ? NamedBarriers::wg1_sync : NamedBarriers::wg0_sync;
    Tensor sQ = make_tensor(make_smem_ptr(plan.q.data()), SmemLayoutQ{});
    Tensor sK = make_tensor(make_smem_ptr(plan.k[warpgroup_idx].data()), SmemLayoutK{});
    constexpr int P_TERMS = SPLIT_P ? 2 : 1;
    Tensor rO = partition_fragment_C(TiledMMA_PV{}, Shape<Int<D_V>, Int<H>>{});
    Tensor rS = partition_fragment_C(TiledMMA_QK{}, Shape<Int<B_TOPK>, Int<H>>{});
    Tensor rP = make_fragment_like<bf16>(rS);
    Tensor rP_residual = make_fragment_like<bf16>(rS);

    float rM[NUM_COLS], rL[NUM_COLS];
    CUTE_UNROLL
    for (int s = 0; s < NUM_COLS; ++s) {
        rM[s] = MAX_INIT_VAL;
        rL[s] = 0.0f;
    }
    cute::fill(rO, 0.0f);

    plan.bar_q_ready.wait(phases.q);
    // Q may arrive through cp.async (generic proxy) and is read by wgmma (async proxy).
    fence_view_async_shared();
    phases.q ^= 1;
    if (warpgroup_idx >= num_blocks)
        plan.bar_q_free.arrive();

    CUTE_NO_UNROLL
    for (int block_idx = warpgroup_idx; block_idx < num_blocks; block_idx += NUM_MATH_WARPGROUPS) {
        // S^T = K Q^T
        CUTE_UNROLL
        for (int half = 0; half < 2; ++half) {
            plan.bar_k_ready[warpgroup_idx][half].wait(phases.k);
            CUTE_UNROLL
            for (int tile_idx = k_half_begin(half); tile_idx < k_half_end(half); ++tile_idx) {
                Tensor sK_tile = flat_divide(sK, Tile<Int<B_TOPK>, _64>{})(_, _, _0{}, tile_idx);
                Tensor sQ_tile = flat_divide(sQ, Tile<Int<H>, _64>{})(_, _, _0{}, tile_idx);
                gemm_ss(tile_idx == 0, TiledMMA_QK{}, sK_tile, sQ_tile, rS, idx_in_warpgroup);
            }
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        if (block_idx + NUM_MATH_WARPGROUPS >= num_blocks)
            plan.bar_q_free.arrive();

        // Mask invalid keys (rows), scale, and reduce the column max over the 4 warps
        plan.bar_is_kv_valid_ready[warpgroup_idx].wait(phases.k);
        const bool is_valid0 = plan.is_kv_valid[warpgroup_idx][row0];
        const bool is_valid1 = plan.is_kv_valid[warpgroup_idx][row1];
        CUTE_UNROLL
        for (int s = 0; s < NUM_COLS; ++s) {
            int i = (s/2)*4 + (s&1);
            rS(i) = is_valid0 ? rS(i)*scale : -INFINITY;
            rS(i+2) = is_valid1 ? rS(i+2)*scale : -INFINITY;
            float cur_max = max(rS(i), rS(i+2));
            cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 4));
            cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 8));
            cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 16));
            if (lane_idx < 4)
                plan.col_max[warpgroup_idx][warp_in_wg][get_col(s, idx_in_warpgroup)] = cur_max;
        }
        NamedBarrier(128, wg_sync).arrive_and_wait_unaligned();

        float scale_for_o[NUM_COLS];
        CUTE_UNROLL
        for (int s = 0; s < NUM_COLS; ++s) {
            const int col = get_col(s, idx_in_warpgroup);
            float new_max = rM[s];
            CUTE_UNROLL
            for (int w = 0; w < 4; ++w)
                new_max = max(new_max, plan.col_max[warpgroup_idx][w][col]);
            scale_for_o[s] = exp2f(rM[s] - new_max);
            rM[s] = new_max;

            int i = (s/2)*4 + (s&1);
            float p0 = exp2f(rS(i) - new_max), p1 = exp2f(rS(i+2) - new_max);
            rL[s] = rL[s]*scale_for_o[s] + (p0 + p1);
            rP(i) = (bf16)p0;
            rP(i+2) = (bf16)p1;
            if constexpr (SPLIT_P) {
                // The subtractions are exact
                rP_residual(i) = (bf16)(p0 - (float)rP(i));
                rP_residual(i+2) = (bf16)(p1 - (float)rP(i+2));
            }
        }

        // Save P^T (the previous PV has finished reading it), rescale O^T
        {
            auto r2s_copy = make_tiled_copy_C(Copy_Atom<STSM_T, bf16>{}, TiledMMA_QK{});
            ThrCopy thr_copy = r2s_copy.get_slice(idx_in_warpgroup);
            CUTE_UNROLL
            for (int term = 0; term < P_TERMS; ++term) {
                Tensor sPt = make_tensor(make_smem_ptr(plan.p[warpgroup_idx][term].data()), SmemLayoutPTransposed{});
                cute::copy(r2s_copy, thr_copy.retile_S(term ? rP_residual : rP), thr_copy.partition_D(sPt));
            }
        }
        fence_view_async_shared();
        CUTE_UNROLL
        for (int i = 0; i < size(rO); ++i)
            rO(i) *= scale_for_o[get_col_slot(i)];
        // Also guarantees that all warps have read col_max before it is rewritten
        NamedBarrier(128, wg_sync).arrive_and_wait_unaligned();

        // O^T += V^T P^T, one half of the value dims at a time so that the
        // first half of the buffer is released early
        CUTE_UNROLL
        for (int half = 0; half < 2; ++half) {
            Tensor sVt = make_tensor(make_smem_ptr(plan.k[warpgroup_idx].data() + half*(B_TOPK*D_V/2)), SmemLayoutHalfVt{});
            Tensor rO_half = make_tensor(rO.data() + half*HALF_O, partition_fragment_C(TiledMMA_PV{}, Shape<Int<D_V/2>, Int<H>>{}).layout());
            CUTE_UNROLL
            for (int term = 0; term < P_TERMS; ++term) {
                Tensor sP = make_tensor(make_smem_ptr(plan.p[warpgroup_idx][term].data()), SmemLayoutP{});
                gemm_ss(false, TiledMMA_PV{}, sVt, sP, rO_half, idx_in_warpgroup);
            }
            warpgroup_commit_batch();
        }
        warpgroup_wait<1>();
        plan.bar_k_free[warpgroup_idx][0].arrive();
        warpgroup_wait<0>();
        plan.bar_k_free[warpgroup_idx][1].arrive();

        phases.k ^= 1;
    }

    // Reduce L over the threads of this warpgroup holding the same head column
    CUTE_UNROLL
    for (int s = 0; s < NUM_COLS; ++s) {
        rL[s] += __shfl_xor_sync(0xffffffff, rL[s], 4);
        rL[s] += __shfl_xor_sync(0xffffffff, rL[s], 8);
        rL[s] += __shfl_xor_sync(0xffffffff, rL[s], 16);
        if (lane_idx < 4) {
            plan.col_sum[warpgroup_idx][warp_in_wg][get_col(s, idx_in_warpgroup)] = rL[s];
            if (warp_in_wg == 0)
                plan.final_max[warpgroup_idx][get_col(s, idx_in_warpgroup)] = rM[s];
        }
    }
    sync_epilogue(plan, phases.epilogue);

    // Merge partial softmax states; own_factors scales this warpgroup's O^T.
    // rO is only indexed with compile-time offsets below, otherwise it would be
    // demoted to local memory.
    float own_factors[NUM_COLS];
    CUTE_UNROLL
    for (int s = 0; s < NUM_COLS; ++s) {
        const int head = get_col(s, idx_in_warpgroup);
        const float m0 = plan.final_max[0][head];
        const float m1 = NUM_MATH_WARPGROUPS == 2 ? plan.final_max[1][head] : m0;
        const float m = max(m0, m1);
        float l0 = 0.0f, l1 = 0.0f;
        CUTE_UNROLL
        for (int w = 0; w < 4; ++w) {
            l0 += plan.col_sum[0][w][head];
            if constexpr (NUM_MATH_WARPGROUPS == 2) l1 += plan.col_sum[1][w][head];
        }
        const float scale0 = NUM_MATH_WARPGROUPS == 2 ? exp2f(m0 - m) : 1.f;
        const float scale1 = NUM_MATH_WARPGROUPS == 2 ? exp2f(m1 - m) : 0.f;
        const float l = l0*scale0 + l1*scale1;
        const float sink = SPLIT || attn_sink == nullptr ? -CUDART_INF_F : attn_sink[head]*CUDART_L2E_F;
        float scale_factor = l == 0.0f ? 0.0f : 1.0f / (l + exp2f(sink - m));    // The output should be 0 whatever attn_sink is
        own_factors[s] = (warpgroup_idx == 0 ? scale0 : scale1)*scale_factor;
        if (threadIdx.x < 4) {
            if constexpr (SPLIT) {
                output.lse[head] = l == 0.0f ? -CUDART_INF_F : log2f(l) + m;
            } else {
                if (output.max_logits != nullptr)
                    output.max_logits[head] = l == 0.0f ? -CUDART_INF_F : m*CUDART_LN2_F;
                output.lse[head] = l == 0.0f ? CUDART_INF_F : logf(l) + m*CUDART_LN2_F;
            }
        }
    }

    if constexpr (SPLIT && NUM_MATH_WARPGROUPS == 1) {
        // The CTA's next query rewrites col_sum and final_max without another epilogue barrier.
        sync_epilogue(plan, phases.epilogue);
    }

    auto rOb = make_fragment_like<OutputType>(partition_fragment_C(TiledMMA_PV{}, Shape<Int<OUTPUT_DIMS>, Int<H>>{}));
    if constexpr (NUM_MATH_WARPGROUPS == 1) {
        CUTE_UNROLL
        for (int i = 0; i < size(rOb); ++i)
            rOb(i) = (OutputType)(rO(i)*own_factors[get_col_slot(i)]);
    } else {
        // Each warpgroup keeps half the output and exchanges its peer's half.
        float* exchange = plan.epilogue.exchange;
        auto put_peer_half = [&](auto wg) {
            constexpr int WG = decltype(wg)::value;
            CUTE_UNROLL
            for (int i = 0; i < HALF_O; i += 2) {
                *reinterpret_cast<float2*>(&exchange[(i/2*128 + idx_in_warpgroup)*2]) =
                    make_float2(rO((WG^1)*HALF_O + i)*own_factors[get_col_slot(i)], rO((WG^1)*HALF_O + i + 1)*own_factors[get_col_slot(i+1)]);
            }
        };
        auto merge_own_half = [&](auto wg) {
            constexpr int WG = decltype(wg)::value;
            CUTE_UNROLL
            for (int i = 0; i < HALF_O; i += 2) {
                float2 peer = *reinterpret_cast<const float2*>(&exchange[(i/2*128 + idx_in_warpgroup)*2]);
                rOb(i) = (OutputType)(rO(WG*HALF_O + i)*own_factors[get_col_slot(i)] + peer.x);
                rOb(i+1) = (OutputType)(rO(WG*HALF_O + i + 1)*own_factors[get_col_slot(i+1)] + peer.y);
            }
        };
        if (warpgroup_idx == 1)
            put_peer_half(Int<1>{});
        sync_epilogue(plan, phases.epilogue);
        if (warpgroup_idx == 0) {
            merge_own_half(Int<0>{});
            put_peer_half(Int<0>{});
        }
        sync_epilogue(plan, phases.epilogue);
        if (warpgroup_idx == 1)
            merge_own_half(Int<1>{});
        sync_epilogue(plan, phases.epilogue);
    }

    store_output(plan, phases.epilogue, warpgroup_idx, idx_in_warpgroup, rOb, output);
}

};

}  // namespace legacy::sm90
