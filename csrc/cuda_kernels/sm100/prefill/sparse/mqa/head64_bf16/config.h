#pragma once

#include <cute/tensor.hpp>
#include <kerutils/kerutils.cuh>

#include "cuda_kernels/defines.h"
#include "params.h"

namespace sm100::prefill::sparse_mqa::head64_bf16 {

using namespace cute;

template <SparseAttnFwdMode FWD_MODE, int D_QK, int D_V_>
struct KernelTemplate {
  static constexpr uint32_t B_H =
      64;  // Head block size. This kernel only supports h_q == B_H

  template <typename Shape_Q_NoPE, typename TMA_Q_NoPE, typename Shape_Q_RoPE,
            typename TMA_Q_RoPE, typename Shape_O, typename TMA_O>
  struct TmaParams {
    Shape_Q_NoPE shape_Q_nope;
    TMA_Q_NoPE tma_Q_nope;
    Shape_Q_RoPE shape_Q_rope;
    TMA_Q_RoPE tma_Q_rope;
    Shape_O shape_O;
    TMA_O tma_O;
    CUtensorMap tensor_map_kv_nope;
  };

  // MLA (D_QK 512 or 576, D_V 512): V is the first 512 columns of K.
  // Sparse MQA (D_QK = D_V = 256): each kv row is [K (256) | V (256)].
  static constexpr bool K_THEN_V = D_QK == 256;
  using Params = SparseFwdParamsT<D_QK>;  // Sparse MQA adds the top-k split
  static_assert(K_THEN_V ? D_V_ == 256
                         : (D_QK == 512 || D_QK == 576) && D_V_ == 512);

  static constexpr int D_Q = D_QK;
  static constexpr int D_K = D_QK;
  static constexpr int D_V = D_V_;
  static constexpr float MAX_INIT_VAL =
      -1e30;  // We use this number as the initial value for mi (max logits) to
              // avoid -inf - (-inf) = nan
  // Q/K columns multiplied by the dual gemm out of the KV slots
  static constexpr int D_NOPE = K_THEN_V ? D_QK : D_V;
  static constexpr int D_ROPE = D_QK - D_NOPE;
  static constexpr bool HAVE_ROPE = D_ROPE > 0;
  // A KV slot holds the first 512 columns of each row: the NoPE part (= V) for
  // MLA, [K | V] for sparse MQA
  static constexpr int D_SLOT = 512;
  static constexpr int V_COL = K_THEN_V ? D_QK : 0;  // First V column in a slot
  static_assert(D_NOPE <= D_SLOT && V_COL + D_V <= D_SLOT);

  static constexpr int B_TOPK = 64;
  static constexpr int NUM_BUFS = 3;
  static constexpr int NUM_THREADS = 128 + 128 + 128;
  static constexpr int NUM_WORKER_THREADS =
      128 + 128 + 1 + B_TOPK / 8 + 1 + (HAVE_ROPE ? 64 : 0);

  static constexpr int B_EPI = 64;
  static constexpr int B_EPI_SB = 256;  // "SB" means SuperBlock
  static_assert(D_V % B_EPI_SB == 0);
  static_assert(B_EPI_SB % ((128 / B_H) * B_EPI) == 0);

  // Tensor memory columns
  struct tmem_cols {
    //   0 ~ D_V/2: output
    // 256 ~ 400: Q (256 ~ 384 for sparse MQA)
    // 400 ~ 464: P (400 ~ 432 for sparse MQA)
    static constexpr int O = 0;
    static constexpr int Q = 256;
    static constexpr int Q_RoPE = 256 + 128;
    static constexpr int P = 400;
  };

  using SmemLayoutQNoPE = decltype(coalesce(
      tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                    Shape<Int<B_H>, Int<D_NOPE>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  using SmemLayoutQRoPE = decltype(coalesce(
      tile_to_shape(UMMA::Layout_K_SW64_Atom<bf16>{},
                    Shape<Int<B_H>, Int<D_ROPE>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));  // TODO Explain why SW64

  template <int NUM_TILES>
  using SmemLayoutOTiles = decltype(coalesce(
      tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                    Shape<Int<B_H>, Int<B_EPI * NUM_TILES>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  using SmemLayoutO = SmemLayoutOTiles<D_V / B_EPI>;

  template <int NUM_TILES>
  using SmemLayoutKTiles = decltype(coalesce(
      tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                    Shape<Int<B_TOPK>, Int<64 * NUM_TILES>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  // V as a D_V x B_TOPK view of the slot, starting at column V_COL
  using SmemLayoutV = decltype(coalesce(
      composition(
          SmemLayoutKTiles<D_V / 64>{},
          Layout<Shape<Int<D_V>, Int<B_TOPK>>, Stride<Int<B_TOPK>, _1>>{}),
      Shape<_1, _1>{}));

  using SmemLayoutKRoPE = decltype(coalesce(
      tile_to_shape(UMMA::Layout_K_SW64_Atom<bf16>{},
                    Shape<Int<B_TOPK>, Int<64>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  // MLA re-views K-NoPE as B_TOPK*2 x D_V/2 for the dual gemm. Sparse MQA
  // keeps K as B_TOPK x D_QK (see QK_MRGEMM_N)
  using SmemLayoutKNoPE_TiledMMA = cute::conditional_t<
      K_THEN_V, SmemLayoutKTiles<D_NOPE / 64>,
      decltype(coalesce(tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                                      Shape<Int<B_TOPK * 2>, Int<D_NOPE / 2>>{},
                                      Step<_1, _2>{}),
                        Shape<_1, _1>{}))>;

  using SmemLayoutKRoPE_TiledMMA = decltype(coalesce(
      tile_to_shape(UMMA::Layout_K_SW64_Atom<bf16>{},
                    Shape<Int<B_TOPK * 2>, Int<64 / 2>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  using SmemLayoutS = decltype(coalesce(
      tile_to_shape(UMMA::Layout_K_INTER_Atom<bf16>{},
                    Shape<Int<B_H>, Int<B_TOPK>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  struct SharedMemoryPlan {
    union {
      static_assert(B_H <= B_TOPK);
      array_aligned<bf16, B_TOPK * D_SLOT> qko_slots[NUM_BUFS];
    } u;
    bf16 qk_rope_slot[B_TOPK * D_ROPE];
    // Only MLA exchanges partial P between the two TMEM lane halves
    cute::conditional_t<K_THEN_V, char[16],
                        float[4][32 * (B_TOPK / (128 / B_H))]>
        p_exchange_buf;
    bf16 s[B_H * B_TOPK];
    char is_k_valid[NUM_BUFS][B_TOPK / 8];
    transac_bar_t bar_prologue_q_nope, bar_prologue_q_rope,
        bar_prologue_utccp_nope, bar_prologue_utccp_rope;
    transac_bar_t bar_qk_nope_done[NUM_BUFS],
        bar_qk_rope_done;  // Pi = QKi^T (the nope part) done
    transac_bar_t
        bar_sv_done[NUM_BUFS];  // O += SiVi done (i.e. O, Si and Vi are free)
    transac_bar_t bar_kv_nope_ready[NUM_BUFS][2], bar_kv_rope_ready;
    transac_bar_t bar_p_free;
    transac_bar_t bar_so_ready;  // S and O are ready
    transac_bar_t bar_o_write_back_done;
    transac_bar_t bar_o_write_back_done_waited;  // Whether the barrier above
                                                 // has been waited for. Used to
                                                 // prevent double arrive
    transac_bar_t bar_k_valid_ready[NUM_BUFS], bar_k_valid_free[NUM_BUFS];
    transac_bar_t bar_clc_full, bar_clc_empty;
    array_aligned<uint32_t, 1> tmem_start_addr;
    // Sparse MQA double-buffers the row max by k parity, as it has no
    // per-iteration warp-pair barrier to keep a warp from overwriting it early
    float rowwise_max_buf[K_THEN_V ? 2 : 1][128], rowwise_li_buf[128];
    ku::CLCResponseObj clc_response_obj;
  };

  // The M = 64 .ws MMA splits N between the TMEM lane halves (lanes 0-63 get
  // the first N/2 columns of P, lanes 64-127 the rest), each half reading A
  // from its own lanes.
  // - MLA (dual gemm): each lane half holds half of the Q dims, N covers all
  //   B_TOPK keys twice (once per half of the dims), and the softmax warps add
  //   the two partial P through p_exchange_buf.
  // - Sparse MQA: both lane halves hold the full Q, N = B_TOPK, so lanes 0-63
  //   get complete scores of keys 0 ~ B_TOPK/2 and lanes 64-127 of the rest.
  static constexpr int QK_MRGEMM_N = K_THEN_V ? B_TOPK : (128 / B_H) * B_TOPK;
  static constexpr int QK_MRGEMM_K_NOPE =
      K_THEN_V ? D_NOPE : D_NOPE / (128 / B_H);
  static constexpr int QK_MRGEMM_K_ROPE = D_ROPE / (128 / B_H);

  using TiledMMA_P = decltype(make_tiled_mma(
      SM100_MMA_F16BF16_WS_TS_NOELECT<bf16, bf16, float, B_H, QK_MRGEMM_N,
                                      UMMA::Major::K, UMMA::Major::K>{}));

  using TiledMMA_O = decltype(make_tiled_mma(
      SM100_MMA_F16BF16_WS_SS_NOELECT<bf16, bf16, float, B_H, 256,
                                      UMMA::Major::K, UMMA::Major::MN>{}));

  enum NamedBarriers : int {
    wg0_sync = 0,
    wg0_warp02_sync = 1,
    wg0_warp13_sync = 2,
  };

  template <typename TmaParam>
  static __device__ void sparse_attn_fwd_kernel_devfunc(
      const Params& params, const TmaParam& tma_params);

  static void run(const Params& params);
};

}  // namespace sm100::prefill::sparse_mqa::head64_bf16
