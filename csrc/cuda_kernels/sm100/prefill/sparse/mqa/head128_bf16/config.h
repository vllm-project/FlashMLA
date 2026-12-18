#pragma once

#include <math_constants.h>
#include <cute/tensor.hpp>
#include <kerutils/kerutils.cuh>

#include "params.h"
#include "cuda_kernels/defines.h"

namespace sm100::prefill::sparse_mqa::head128_bf16 {

using namespace cute;

template <typename Shape_Q, typename TMA_Q, typename Shape_O, typename TMA_O>
struct TmaParams {
  Shape_Q shape_Q;
  TMA_Q tma_Q;
  Shape_O shape_O;
  TMA_O tma_O;
  CUtensorMap tensor_map_kv;
};

template <int D_QK, int D_V_>
struct KernelTemplate {
  // MLA (D_QK 512 or 576, D_V 512): V is the first 512 columns of K.
  // Sparse MQA (D_QK = D_V = 256): each kv row is [K (256) | V (256)].
  static constexpr bool K_THEN_V = D_QK == 256;
  using Params = SparseFwdParamsT<D_QK>;  // Sparse MQA adds the top-k split
  static_assert(K_THEN_V ? D_V_ == 256
                         : (D_QK == 512 || D_QK == 576) && D_V_ == 512);
  static constexpr int D_Q = D_QK;
  static constexpr int D_K = D_QK;
  static constexpr int D_V = D_V_;
  static constexpr int V_COL = K_THEN_V ? D_QK : 0;  // First V column in a row
  static constexpr int D_KV_ROW = K_THEN_V ? D_QK + D_V : D_QK;
  static constexpr float MAX_INIT_VAL =
      -1e30;  // We use this number as the initial value for mi (max logits) to
              // avoid -inf - (-inf) = nan

  static constexpr int B_H = 128;     // For 2 CTAs
  static constexpr int B_TOPK = 128;  // For 2 CTAs
  static constexpr int NUM_BUFS = 2;
  // K and V shared memory buffers. The 256-wide sparse MQA tiles are small
  // enough to double-buffer, which overlaps the gather of the next block with
  // the current QK^T (resp. SV) MMA.
  static constexpr int NUM_KV_BUFS = K_THEN_V ? 2 : 1;
  static_assert(NUM_KV_BUFS <= NUM_BUFS);
  static constexpr int NUM_THREADS =
      256 + 128 +
      128;  // 128 scale & exp threads, 128x2 TMA threads, 32 UTCMMA threads

  static constexpr int D_tQ = K_THEN_V ? 128 : 384, NUM_tQ_TILES = D_tQ / 64;
  static constexpr int D_sQ = D_QK - D_tQ, NUM_sQ_TILES = D_sQ / 64;
  static_assert(D_sQ % 64 == 0 && D_tQ % 64 == 0 && D_sQ + D_tQ == D_Q);

  // Tensor memory columns
  struct tmem_cols {
    //   0 ~ D_V/2: output
    // 256 ~ 320: P
    // 512-D_tQ/2 ~ 512: Q[D_QK-D_tQ:]
    static constexpr int o = 0;
    static constexpr int p = 256;
    static constexpr int q = 512 - D_tQ / 2;
    static_assert(o + D_V / 2 <= p && p + 64 <= q);
  };

  template <int NUM_TILES>
  using SmemLayoutQTiles = decltype(coalesce(
      tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                    Shape<Int<B_H / 2>, Int<64 * NUM_TILES>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  template <int NUM_TILES>
  using SmemLayoutOTiles = decltype(coalesce(
      tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                    Shape<Int<B_H / 2>, Int<64 * NUM_TILES>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  using SmemLayoutO = SmemLayoutOTiles<D_V / 64>;

  template <int NUM_TILES>
  using SmemLayoutKTiles = decltype(coalesce(
      tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                    Shape<Int<B_TOPK / 2>, Int<64 * NUM_TILES>>{},
                    Step<_1, _2>{}),
      Shape<_1, _1>{}));

  using SmemLayoutV = decltype(coalesce(
      tile_to_shape(UMMA::Layout_MN_SW128_Atom<bf16>{},
                    Shape<Int<D_V / 2>, Int<B_TOPK>>{}, Step<_2, _1>{}),
      Shape<_1, _1>{}));

  template <int NUM_TILES>
  using SmemLayoutSTiles = decltype(coalesce(
      tile_to_shape(UMMA::Layout_K_INTER_Atom<bf16>{},
                    Shape<Int<B_H / 2>, Int<64 * NUM_TILES>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  struct SharedMemoryPlan {
    union {
      array_aligned<bf16, cosize_v<SmemLayoutQTiles<D_Q / 64>>> q_full;
      struct {
        array_aligned<bf16, cosize_v<SmemLayoutQTiles<NUM_sQ_TILES>>> sq;
        array_aligned<bf16, cosize_v<SmemLayoutV>> v[NUM_KV_BUFS];
        // NOTE K is not overlapped with q_full, so we can do k copy-in while
        // performing S->T copy for q
        static_assert(cosize_v<SmemLayoutQTiles<D_Q / 64>> <=
                      cosize_v<SmemLayoutQTiles<NUM_sQ_TILES>> +
                          cosize_v<SmemLayoutV>);
        array_aligned<bf16, cosize_v<SmemLayoutKTiles<D_K / 64>>>
            k[NUM_KV_BUFS];
      } s;
      array_aligned<bf16, cosize_v<SmemLayoutO>> o;
    } u;
    array_aligned<bf16, cosize_v<SmemLayoutSTiles<2>>> s;
    char is_k_valid[NUM_BUFS][B_TOPK / 8];
    transac_bar_t bar_prologue_q, bar_prologue_utccp;
    transac_bar_t bar_qk_part_done[NUM_BUFS],
        bar_qk_done[NUM_BUFS];  // Pi = QKi^T done (i.e. Ki free)
    transac_bar_t bar_sv_part_done[NUM_BUFS],
        bar_sv_done[NUM_BUFS];  // O += SiVi done (i.e. Vi free)
    transac_bar_t bar_k_part0_ready[NUM_BUFS], bar_k_part1_ready[NUM_BUFS];
    transac_bar_t bar_v_part0_ready[NUM_BUFS],
        bar_v_part1_ready[NUM_BUFS];  // Vi is ready
    transac_bar_t bar_p_free[NUM_BUFS];
    transac_bar_t bar_so_ready[NUM_BUFS];  // S and O are ready
    transac_bar_t bar_k_valid_ready[NUM_BUFS], bar_k_valid_free[NUM_BUFS];
    array_aligned<uint32_t, 1> tmem_start_addr;
    float rowwise_max_buf[128], rowwise_li_buf[128];
  };

  using TiledMMA_P_tQ = decltype(make_tiled_mma(
      SM100_MMA_F16BF16_2x1SM_TS_NOELECT<bf16, bf16, float, B_H, B_TOPK,
                                         UMMA::Major::K, UMMA::Major::K>{}));

  using TiledMMA_P_sQ = decltype(make_tiled_mma(
      SM100_MMA_F16BF16_2x1SM_SS_NOELECT<bf16, bf16, float, B_H, B_TOPK,
                                         UMMA::Major::K, UMMA::Major::K>{}));

  // CTA0 holds V[:, 0:D_V/2] and CTA1 holds V[:, D_V/2:D_V] in shared memory.
  // A single N=256 MMA splits its B operand that way already; for D_V=512 we
  // use a permutation layout so that each of the two MMAs takes half of its
  // columns from each CTA.
  using TiledMMA_O = std::conditional_t<
      D_V == 256,
      decltype(make_tiled_mma(
          SM100_MMA_F16BF16_2x1SM_SS_NOELECT<
              bf16, bf16, float, B_H, 256, UMMA::Major::K, UMMA::Major::MN>{})),
      decltype(make_tiled_mma(
          SM100_MMA_F16BF16_2x1SM_SS_NOELECT<bf16, bf16, float, B_H, 256,
                                             UMMA::Major::K, UMMA::Major::MN>{},
          Layout<Shape<_1, _1, _1>>{},
          Tile<Int<128>, Layout<Shape<_128, _2, _2>, Stride<_1, _256, _128>>,
               _16>{}))>;

  template <typename TmaParams>
  static __device__ void sparse_attn_fwd_kernel_devfunc(
      const Params& params, const TmaParams& tma_params);
};

}  // namespace sm100::prefill::sparse_mqa::head128_bf16
