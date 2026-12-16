/*
Sparse MQA Forward Pass over an FP8 KV cache — SM100, h_q <= 64 per CTA

The head64 sparse MQA kernel (../head64/phase1.cuh, D_QK = D_V = 256) with
528-byte FP8 rows [K e4m3 (256) | V e4m3 (256) | 4 fp32 scales] instead of bf16
[K | V] rows. Blackwell has no bf16 x fp8 MMA, and Q stays bf16, so each block
of B_TOPK rows is:
  1. TMA-gathered as raw rows (data and scales together) into a staging buffer,
  2. dequantized into bf16 K and V tiles by a dedicated warpgroup (exact: the
     scales are powers of two, see config.h),
  3. consumed by the same bf16 MMAs and softmax as the bf16 kernel.

Grid: [s_q * num_splits * num_head_blocks, 1, 1] (persistent, with cluster
launch control). Above 64 heads a query runs as two head blocks of 64 heads
(adjacent jobs, so that the second gather of the same rows mostly hits L2).
Rows of a head block >= h_q are zero-filled by TMA and not written back.

Warp roles (512 threads):
  warps 0-3   softmax and epilogue (as in the bf16 kernel)
  warps 4-7   K dequant: raw rows -> bf16 K tile
  warps 8-11  V dequant: raw rows -> bf16 V tile
  warp 12     MMA
  warp 13     valid masks (lanes 0-7) and CLC (lane 8)
  warp 14     raw KV producer (TMA gather4)
  warp 15     idle

Buffers (NUM_BUFS = 2 of each): raw rows, bf16 K tiles, bf16 V tiles. K and V
tiles are dequantized by their own warpgroups and freed separately (after QK^T,
resp. SV), so the K of block i only waits for QK^T of block i-2. Q is loaded
into the K tile of the job's second block and the output staged in the V tile of
its last block, as the bf16 kernel does with its [K | V] slots.

I/O: See SparseMqaFwdParams in kernels/params.h
*/
#include "phase1.h"

#include <math_constants.h>
#include <cute/tensor.hpp>
#include <cutlass/arch/arch.h>
#include <cutlass/cuda_host_adapter.hpp>

#include <kerutils/kerutils.cuh>

#include "params.h"
#include "cuda_kernels/utils.h"
#include "cuda_kernels/sm100/helpers.h"
#include "cuda_kernels/sm100/common_subroutine.h"
#include "config.h"
#include "../topk_split.h"

namespace sm100::prefill::sparse_mqa::head64_fp8 {

using namespace cute;

template <typename TmaParam>
__device__ void KernelTemplate::sparse_attn_fwd_kernel_devfunc(
    const Params& params, const TmaParam& tma_params) {
#if (defined(__CUDA_ARCH__) &&                           \
     (__CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200)) || \
    (defined(__CLION_IDE__) || defined(__VSCODE_IDE__))
  const int warp_idx = cutlass::canonical_warp_idx_sync();
  const int lane_idx = threadIdx.x % 32;
  const int warpgroup_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
  const int idx_in_warpgroup = threadIdx.x % 128;

  extern __shared__ char wksp_buf[];
  SharedMemoryPlan& plan = *reinterpret_cast<SharedMemoryPlan*>(wksp_buf);

  if (warp_idx == 0 && elect_one_sync()) {
    cute::prefetch_tma_descriptor(tma_params.tma_Q.get_tma_descriptor());
    cute::prefetch_tma_descriptor(tma_params.tma_O.get_tma_descriptor());
    cute::prefetch_tma_descriptor(&(tma_params.tensor_map_kv));

    plan.bar_prologue_q.init(1);
    plan.bar_prologue_utccp.init(1);
    plan.bar_clc_full.init(1);
    plan.bar_clc_empty.init(NUM_WORKER_THREADS);
    fence_barrier_init();
  } else if (warp_idx == 1 && elect_one_sync()) {
    CUTE_UNROLL
    for (int i = 0; i < NUM_BUFS; ++i) {
      plan.bar_raw_ready[i].init(1);
      plan.bar_raw_free[i].init(2 * 128);
      plan.bar_k_ready[i].init(128);
      plan.bar_v_ready[i].init(128);
      plan.bar_qk_done[i].init(1);
      plan.bar_sv_done[i].init(1);
      plan.bar_k_valid_ready[i].init(B_TOPK / 8);
      plan.bar_k_valid_free[i].init(128);
    }
    plan.bar_p_free.init(128);
    plan.bar_so_ready.init(128);
    plan.bar_o_write_back_done.init(128);
    plan.bar_o_write_back_done_waited.init(128);
    fence_barrier_init();
  } else if (warp_idx == 2) {
    cute::TMEM::Allocator1Sm().allocate(512, plan.tmem_start_addr.data());
    TRAP_ONLY_DEVICE_ASSERT(plan.tmem_start_addr.data()[0] == 0);
    cute::TMEM::Allocator1Sm().release_allocation_lock();
  }

  __syncthreads();

  struct OuterloopArgs {
    bool outer_loop_phase;
    int s_q_idx;
    int split_idx;
    int head_block_idx;
    int first_k_block;  // Top-k block of iteration k = 0
    int num_k_blocks;
    int valid_begin, valid_end;  // Top-k positions attended to
  };

  auto run_outer_loop = [&](auto loop_body) {
    int outer_loop_phase = false;
    ku::CLCResult next_job = {true, (int)blockIdx.x, 0, 0};
    CUTE_NO_UNROLL
    while (next_job.is_valid) {
      // num_k_blocks always >= 2 to simplify synchronizations across outer
      // loop boundaries
      TopkSlice slice = get_topk_slice<B_TOPK, 2>(
          params, next_job.x / tma_params.num_head_blocks);
      OuterloopArgs args = {
          (bool)outer_loop_phase, slice.s_q_idx,
          slice.split_idx,        next_job.x % tma_params.num_head_blocks,
          slice.first_block,      slice.num_blocks,
          slice.valid_begin,      slice.valid_end};
      loop_body(args);

      plan.bar_clc_full.wait(outer_loop_phase);
      next_job = ku::get_clc_query_response<true>(plan.clc_response_obj);
      outer_loop_phase ^= 1;

      plan.bar_clc_empty.arrive();
    }
  };

  RingBufferState rs;

  if (warpgroup_idx == 0) {
    // Scale & Exp warps
    bf16* sS_base = plan.s + lane_idx * 8 + (warp_idx & 1) * (B_H / 2) * 8 +
                    (warp_idx / 2) * B_H * (B_TOPK / 2);
    static constexpr int NUM_ELEMS_PER_THREAD = B_TOPK / 2;

    run_outer_loop([&](const OuterloopArgs& args) {
      // mi: max logits used to scale P (O := exp2(P*scale - mi) @ V), li:
      // sumexp, real_mi: real max logits. Identical within the two threads that
      // control one row (threads t and t+64) after every update
      float mi = MAX_INIT_VAL;
      float li = 0.0f;
      float real_mi = -CUDART_INF_F;

      cute::tma_store_wait<0>();
      plan.bar_o_write_back_done.arrive();

      CUTE_NO_UNROLL
      for (int k = 0; k < args.num_k_blocks; ++k) {
        auto [buf_idx, bar_phase] = rs.get<NUM_BUFS>();
        plan.bar_qk_done[buf_idx].wait(bar_phase);
        plan.bar_k_valid_ready[buf_idx].wait(bar_phase);
        ku::tcgen05_after_thread_sync();

        // Complete scores of this thread's half of the keys
        float p[NUM_ELEMS_PER_THREAD];
        ku::tmem_ld_st_decomposed<NUM_ELEMS_PER_THREAD, 1>(
            tmem_cols::P, p, []<int N>(uint32_t ts, void* d) {
              ku::tmem_ld_32dp32bNx<N>(ts, d);
            });
        cutlass::arch::fence_view_async_tmem_load();
        ku::tcgen05_before_thread_sync();
        plan.bar_p_free.arrive();

        static_assert(NUM_ELEMS_PER_THREAD == 32);
        uint8_t is_k_valid_masks[NUM_ELEMS_PER_THREAD / 8];
        *(uint32_t*)is_k_valid_masks =
            *(uint32_t*)(plan.is_k_valid[buf_idx] +
                         (warp_idx >= 2 ? NUM_ELEMS_PER_THREAD / 8 : 0));
        CUTE_UNROLL
        for (int i = 0; i < NUM_ELEMS_PER_THREAD; i += 1) {
          if (!(is_k_valid_masks[i / 8] >> (i % 8) & 1)) p[i] = -CUDART_INF_F;
        }
        plan.bar_k_valid_free[buf_idx].arrive();

        float cur_pi_max = get_max<NUM_ELEMS_PER_THREAD>(p);
        cur_pi_max *= params.sm_scale_div_log2;

        float* rowwise_max_buf = plan.rowwise_max_buf[k & 1];
        rowwise_max_buf[idx_in_warpgroup] = cur_pi_max;
        NamedBarrier::arrive_and_wait(128, NamedBarriers::wg0_sync);
        cur_pi_max = max(cur_pi_max, rowwise_max_buf[idx_in_warpgroup ^ 64]);
        real_mi = max(real_mi, cur_pi_max);
        bool should_scale_o = __any_sync(0xffffffff, cur_pi_max - mi > 6.0f);

        float new_max, scale_for_old;
        if (!should_scale_o) {
          scale_for_old = 1.0f;
          new_max = mi;
        } else {
          new_max = max(cur_pi_max, mi);
          scale_for_old = exp2f(mi - new_max);
        }
        mi = new_max;

        nv_bfloat162 s[NUM_ELEMS_PER_THREAD / 2];
        float cur_sum = get_s_from_p<NUM_ELEMS_PER_THREAD>(
            s, p, params.sm_scale_div_log2, new_max);
        li = fma(li, scale_for_old, cur_sum);

        // Wait for last SV gemm, write S
        if (k > 0) {
          auto [last_sv_buf_idx, last_sv_bar_phase] =
              rs.offset_by(-1).get<NUM_BUFS>();
          plan.bar_sv_done[last_sv_buf_idx].wait(last_sv_bar_phase);
        }
        CUTE_UNROLL
        for (int i = 0; i < NUM_ELEMS_PER_THREAD / 8; i += 1) {
          *(uint128_t*)(sS_base + B_H * 8 * i) = *(uint128_t*)(s + i * 4);
        }

        if (k > 0 && should_scale_o) {
          ku::tcgen05_after_thread_sync();
          rescale_O<D_V / (128 / B_H), 32, tmem_cols::O>(scale_for_old);
          ku::tcgen05_before_thread_sync();
        }

        fence_view_async_shared();
        plan.bar_so_ready.arrive();

        rs.update();
      }

      plan.bar_o_write_back_done_waited.wait(args.outer_loop_phase);

      // Epilogue
      if (real_mi == -CUDART_INF_F) {
        // No valid top-k index: li := 0 to fit li := sum(exp(x[i] - mi))
        li = 0.0f;
        mi = -CUDART_INF_F;
      }

      plan.rowwise_li_buf[idx_in_warpgroup] = li;
      NamedBarrier::arrive_and_wait(128, NamedBarriers::wg0_sync);
      li += plan.rowwise_li_buf[idx_in_warpgroup ^ 64];

      // A split writes its partial results to the FP32 accumulators
      bool is_split = get_num_splits(params) > 1;
      const int head_idx = args.head_block_idx * B_H + idx_in_warpgroup % B_H;
      const bool is_padding_row = head_idx >= params.h_q;

      if (idx_in_warpgroup < B_H && !is_padding_row) {
        float cur_lse = fmaf(mi, CUDART_LN2_F, logf(li));
        if (is_split) {
          // -inf when the slice has no valid index
          int accum_index =
              (args.split_idx * params.s_q + args.s_q_idx) * params.h_q +
              head_idx;
          params.max_logits_accum[accum_index] = real_mi * CUDART_LN2_F;
          params.lse_accum[accum_index] = cur_lse;
        } else {
          cur_lse = cur_lse == -CUDART_INF_F ? +CUDART_INF_F : cur_lse;
          int global_index = args.s_q_idx * params.h_q + head_idx;
          params.max_logits[global_index] = real_mi * CUDART_LN2_F;
          params.lse[global_index] = cur_lse;
        }
      }

      // The output goes through the V tile of the last block
      auto [o_slot_idx, __] = rs.offset_by(-1).get<NUM_BUFS>();

      float attn_sink = (params.attn_sink == nullptr || is_padding_row)
                            ? -CUDART_INF_F
                            : __ldg(params.attn_sink + head_idx) * CUDART_L2E_F;
      // A split's output is normalized by its own sum; the combine kernel
      // applies the sink
      float output_scale = is_split
                               ? (li == 0.0f ? 0.0f : __fdividef(1.0f, li))
                               : __fdividef(1.0f, li + exp2f(attn_sink - mi));
      Tensor sO =
          make_tensor(make_smem_ptr(plan.v_tiles[o_slot_idx]), SmemLayoutO{});
      Tensor tma_gO = flat_divide(
          tma_params.tma_O.get_tma_tensor(tma_params.shape_O)(_, _,
                                                              args.s_q_idx),
          Shape<Int<B_H>, Int<B_EPI>>{})(_, _, args.head_block_idx, _);
      Tensor sO_divided =
          flat_divide(sO, Shape<Int<B_H>, Int<B_EPI>>{})(_, _, _0{}, _);
      auto thr_tma = tma_params.tma_O.get_slice(_0{});

      float2 o[B_EPI / 2];
      // Keeps some threads with li == 0 and others with li != 0 from
      // deadlocking in ku::tmem_ld
      bool have_valid_indices = __any_sync(0xffffffff, li != 0);
      if (!have_valid_indices) {
        CUTE_UNROLL
        for (int i = 0; i < B_EPI / 2; ++i) o[i].x = o[i].y = 0.0f;
        output_scale = 1.0f;
      }

      float2 output_scale_float2 = make_float2(output_scale, output_scale);

      bf16* sO_addrs[8];
      CUTE_UNROLL
      for (int i = 0; i < B_EPI / 8; ++i) {
        sO_addrs[i] = &sO(idx_in_warpgroup % B_H, i * 8);
      }

      // Wait for the last GEMM
      {
        auto [last_sv_buf_idx, last_sv_bar_phase] =
            rs.offset_by(-1).get<NUM_BUFS>();
        plan.bar_sv_done[last_sv_buf_idx].wait(last_sv_bar_phase);
        ku::tcgen05_after_thread_sync();
      }

      static constexpr int NUM_EPI_SB = D_V / B_EPI_SB;
      static constexpr int NUM_TMA_PARTS = 2;
      CUTE_UNROLL
      for (int c = 0; c < NUM_EPI_SB; ++c) {
        CUTE_UNROLL
        for (int k = 0; k < B_EPI_SB / B_EPI / NUM_TMA_PARTS; ++k) {
          if (have_valid_indices) {
            ku::tmem_ld_32dp32bNx<B_EPI>(
                tmem_cols::O + c * (B_EPI_SB / NUM_TMA_PARTS) + k * B_EPI, o);
            cutlass::arch::fence_view_async_tmem_load();
          }
          // NOTE The first O gemm of the next job depends on S, which depends
          // on this warpgroup, so tmem_O needs no barrier

          if (is_split) {
            // Store the FP32 partial output of this row directly
            if (!is_padding_row) {
              int col = c * B_EPI_SB +
                        (idx_in_warpgroup / B_H) * (B_EPI_SB / (128 / B_H)) +
                        k * B_EPI;
              float4* o_accum_ptr =
                  (float4*)(params.o_accum +
                            ((int64_t)(args.split_idx * params.s_q +
                                       args.s_q_idx) *
                                 params.h_q +
                             head_idx) *
                                D_V +
                            col);
              CUTE_UNROLL
              for (int i = 0; i < B_EPI / 4; ++i) {
                float2 lo = ku::float2_mul(o[i * 2], output_scale_float2);
                float2 hi = ku::float2_mul(o[i * 2 + 1], output_scale_float2);
                o_accum_ptr[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
              }
            }
            continue;
          }

          CUTE_UNROLL
          for (int i = 0; i < B_EPI / 8; ++i) {
            nv_bfloat162 o_bf16[4];
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j) {
              o[i * 4 + j] = ku::float2_mul(o[i * 4 + j], output_scale_float2);
              o_bf16[j] = __float22bfloat162_rn(o[i * 4 + j]);
            }
            bf16* o_smem_ptr = sO_addrs[i] + (c * B_EPI_SB +
                                              (idx_in_warpgroup / B_H) *
                                                  (B_EPI_SB / (128 / B_H)) +
                                              k * B_EPI) *
                                                 B_H;
            ku::st_shared(o_smem_ptr, *(__int128_t*)(o_bf16));
          }

          fence_view_async_shared();
          NamedBarrier::arrive_and_wait(128, NamedBarriers::wg0_sync);

          if (warp_idx < NUM_TMA_PARTS && elect_one_sync()) {
            int epi_chunk_idx =
                c * (B_EPI_SB / B_EPI) +
                ((B_EPI_SB / B_EPI) / NUM_TMA_PARTS) * warp_idx + k;
            cute::copy(tma_params.tma_O,
                       thr_tma.partition_S(sO_divided(_, _, epi_chunk_idx)),
                       thr_tma.partition_D(tma_gO(_, _, epi_chunk_idx)));
          }
        }
      }
      cute::tma_store_arrive();
    });

    if (warp_idx == 3) {
      cute::TMEM::Allocator1Sm().free(0, 512);
    }
  } else if (warpgroup_idx <= 2) {
    // Dequant warpgroups: raw rows -> bf16 K tile (warpgroup 1, raw bytes
    // [0, 256) and scales 0-1 of each row) or V tile (warpgroup 2, raw bytes
    // [256, 512) and scales 2-3). 8 threads per row cover one 128 B
    // swizzle-atom row (64 columns) per step, so that the STS.128 of 8 lanes
    // are conflict-free (as KVBlockDequantizer in
    // kernels/sm100/dequant_utils.cuh); 16 rows per pass, B_TOPK / 16 passes. A
    // thread handles rows (local_row * 16 + group_idx).
    const int part = warpgroup_idx - 1;
    static constexpr int GROUP_SIZE = 8, NUM_GROUPS = 128 / GROUP_SIZE,
                         ROWS_PER_GROUP = B_TOPK / NUM_GROUPS,
                         NUM_STEPS = D_K / 64;
    // The rows of a warp's quarters are 0, 2, 1, 3 (plus 4 * warp): rows are
    // RAW_ROW_SMEM_BYTES = 32 mod 128 bytes apart, so that the two rows of a
    // half-warp start 64 B apart and its LDS.64 has no bank conflict
    const int group_idx = idx_in_warpgroup / 32 * 4 +
                          (0x3120 >> (lane_idx / GROUP_SIZE * 4) & 0xF);
    const int idx_in_group = idx_in_warpgroup % GROUP_SIZE;
    const int row_in_atom = group_idx % 8;
    // This thread's first 16 B chunk in a tile: 8-row swizzle atoms are
    // stacked along the rows, and the chunk index in an atom row is XORed with
    // the row's position in the atom
    const uint32_t dst_offset = group_idx / 8 * (8 * 128) + row_in_atom * 128 +
                                (idx_in_group ^ row_in_atom) * 16;
    const uint32_t tiles_addr = cute::cast_smem_ptr_to_uint(
        part == 0 ? plan.k_tiles[0] : plan.v_tiles[0]);
    transac_bar_t* bar_ready = part == 0 ? plan.bar_k_ready : plan.bar_v_ready;
    // The tile of block k is free once QK^T (K) or SV (V) of block k-2 is done
    transac_bar_t* bar_tile_free =
        part == 0 ? plan.bar_qk_done : plan.bar_sv_done;
    // This thread's first raw word and scales in a raw buffer
    const int raw_offset =
        group_idx * RAW_ROW_SMEM_BYTES + part * D_K + idx_in_group * 8;
    const int scale_offset =
        group_idx * RAW_ROW_SMEM_BYTES + SCALE_OFFSET + part * 8;

    run_outer_loop([&](const OuterloopArgs& args) {
      const int* gIndices = params.indices +
                            args.s_q_idx * params.stride_indices_s_q +
                            args.first_k_block * B_TOPK + group_idx;
      // The indices of this thread's rows, loaded one block ahead
      int indices[ROWS_PER_GROUP];
      CUTE_UNROLL
      for (int local_row = 0; local_row < ROWS_PER_GROUP; ++local_row) {
        indices[local_row] = __ldg(gIndices + local_row * NUM_GROUPS);
      }
      CUTE_NO_UNROLL
      for (int k = 0; k < args.num_k_blocks; ++k) {
        // Rows outside the slice or with an invalid index are written as zeros
        // (without reading their raw bytes): their scores are masked, and a
        // zero V row keeps a stale or NaN row out of the output
        bool is_row_valid[ROWS_PER_GROUP];
        CUTE_UNROLL
        for (int local_row = 0; local_row < ROWS_PER_GROUP; ++local_row) {
          int pos = (args.first_k_block + k) * B_TOPK + local_row * NUM_GROUPS +
                    group_idx;
          is_row_valid[local_row] =
              indices[local_row] >= 0 && indices[local_row] < params.s_kv &&
              pos >= args.valid_begin && pos < args.valid_end;
        }
        if (k + 1 < args.num_k_blocks) {
          CUTE_UNROLL
          for (int local_row = 0; local_row < ROWS_PER_GROUP; ++local_row) {
            indices[local_row] =
                __ldg(gIndices + (k + 1) * B_TOPK + local_row * NUM_GROUPS);
          }
        }

        auto [buf_idx, bar_phase] = rs.get<NUM_BUFS>();
        plan.bar_raw_ready[buf_idx].wait(bar_phase);
        const uint8_t* raw = plan.raw[buf_idx];

        uint64_t data[ROWS_PER_GROUP][NUM_STEPS];
        float2 scales[ROWS_PER_GROUP];
        CUTE_UNROLL
        for (int local_row = 0; local_row < ROWS_PER_GROUP; ++local_row) {
          const int row_offset = local_row * NUM_GROUPS * RAW_ROW_SMEM_BYTES;
          const bool valid = is_row_valid[local_row];
          scales[local_row] =
              valid ? *(const float2*)(raw + scale_offset + row_offset)
                    : make_float2(0.0f, 0.0f);
          CUTE_UNROLL
          for (int step = 0; step < NUM_STEPS; ++step) {
            data[local_row][step] =
                valid ? *(const uint64_t*)(raw + raw_offset + row_offset +
                                           step * 64)
                      : 0ull;
          }
        }

        // Wait for the tile to be free right before the first store, so that
        // the wait overlaps with the loads
        bar_tile_free[buf_idx].wait(bar_phase ^ 1);
        if (k == 1) {
          if (part == 0) {
            // Q was staged in this K tile
            plan.bar_prologue_utccp.wait(args.outer_loop_phase);
          } else {
            // The previous job's output was staged in this V tile
            plan.bar_o_write_back_done.wait(args.outer_loop_phase);
            plan.bar_o_write_back_done_waited.arrive();
          }
        }
        const uint32_t dst =
            tiles_addr + buf_idx * TILE_ELEMS * sizeof(bf16) + dst_offset;
        CUTE_UNROLL
        for (int local_row = 0; local_row < ROWS_PER_GROUP; ++local_row) {
          // Exact: the scales are powers of two
          const nv_bfloat16 scale_lo = __float2bfloat16_rn(scales[local_row].x);
          const nv_bfloat16 scale_hi = __float2bfloat16_rn(scales[local_row].y);
          CUTE_UNROLL
          for (int step = 0; step < NUM_STEPS; ++step) {
            // Columns [step * 64, +64) use the scale of their 128-column half
            const nv_bfloat16 scale =
                step < NUM_STEPS / 2 ? scale_lo : scale_hi;
            ku::nvbf16x2 out[4];
            CUTE_UNROLL
            for (int i = 0; i < 4; ++i) {
              out[i] = fp8x2_to_bf16x2_with_scale(
                  ((ku::nve4m3x2*)&data[local_row][step])[i], scale);
            }
            asm volatile(
                "st.weak.shared::cta.b128 [%0], %1;\n"
                :
                : "r"(dst + local_row * NUM_GROUPS * 128 + step * B_TOPK * 128),
                  "q"(*(__int128_t*)out));
          }
        }
        fence_view_async_shared();
        bar_ready[buf_idx].arrive();
        plan.bar_raw_free[buf_idx].arrive();

        rs.update();
      }
    });
  } else {
    if (warp_idx == 12 && elect_one_sync()) {
      // MMA warp
      TiledMMA tiled_mma_P = TiledMMA_P{};
      TiledMMA tiled_mma_O = TiledMMA_O{};
      // NOTE These tXXX tensors are only for a forged layout (so that CuTe is
      // able to generate correct address in cute::gemm)
      Tensor tP =
          partition_fragment_C(tiled_mma_P, Shape<Int<B_H>, Int<B_TOPK>>{});
      Tensor tQ_part0 = tiled_mma_P.get_slice(_0{}).make_fragment_A(
          partition_shape_A(tiled_mma_P, Shape<Int<B_H>, Int<D_K / 2>>{}));
      Tensor tQ_part1 = tiled_mma_P.get_slice(_0{}).make_fragment_A(
          partition_shape_A(tiled_mma_P, Shape<Int<B_H>, Int<D_K / 2>>{}));
      Tensor tO =
          partition_fragment_C(tiled_mma_O, Shape<Int<B_H>, Int<D_V>>{});
      tP.data().get() = tmem_cols::P;
      tQ_part0.data().get() = tmem_cols::Q;
      tQ_part1.data().get() = tmem_cols::Q + D_K / 4;
      tO.data().get() = tmem_cols::O;

      run_outer_loop([&](const OuterloopArgs& args) {
        // Load Q into the K tile of the job's second block. It is free: QK^T
        // of the previous job's last block (same tile) is done, since its S was
        // computed before the last SV gemm was issued, and the dequant
        // warpgroup waits for bar_prologue_utccp before filling it again
        int q_slot_idx = rs.offset_by(+1).get<NUM_BUFS>().first;
        bf16* sQ_ptr = plan.k_tiles[q_slot_idx];
        {
          Tensor gQ = flat_divide(
              tma_params.tma_Q.get_tma_tensor(tma_params.shape_Q)(_, _,
                                                                  args.s_q_idx),
              Shape<Int<B_H>, Int<D_K>>{})(_, _, args.head_block_idx, _0{});
          Tensor sQ = make_tensor(make_smem_ptr(sQ_ptr), SmemLayoutQ{});
          ku::launch_tma_copy(tma_params.tma_Q, gQ, sQ, plan.bar_prologue_q,
                              TMA::CacheHintSm90::EVICT_FIRST);
        }
        plan.bar_prologue_q.arrive_and_expect_tx(B_H * D_K * sizeof(bf16));
        plan.bar_prologue_q.wait(args.outer_loop_phase);
        ku::tcgen05_after_thread_sync();
        {
          UMMA::SmemDescriptor sQ_desc = UMMA::make_umma_desc<UMMA::Major::K>(
              make_tensor(make_smem_ptr(sQ_ptr),
                          tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                                        Shape<Int<B_H * 2>, Int<64>>{})));
          // Broadcast the full Q to both TMEM lane halves: row h goes to lanes
          // h and h + 64
          CUTE_UNROLL
          for (int col_block_idx = 0; col_block_idx < D_K / 64;
               ++col_block_idx) {
            // A column block is B_H rows * 64 cols (128B)
            CUTE_UNROLL
            for (int subtile_idx = 0; subtile_idx < 8; ++subtile_idx) {
              // A subtile is B_H rows * 8 cols (128b, 16B)
              SM100_UTCCP_2x64dp128bitlw0213_1cta::copy(
                  sQ_desc + (col_block_idx * (B_H * 128) + subtile_idx * 16) /
                                16,  // Remember that 4 LSBs are not included
                  tmem_cols::Q + col_block_idx * 32 + subtile_idx * 4);
            }
          }
          ku::umma_arrive_noelect(plan.bar_prologue_utccp);
        }

        CUTE_NO_UNROLL
        for (int k = 0; k < args.num_k_blocks + 1; ++k) {
          if (k < args.num_k_blocks) {
            // P = QK^T
            auto [buf_idx, bar_phase] = rs.get<NUM_BUFS>();
            auto [__, binary_bar_phase] = rs.get<1>();
            plan.bar_p_free.wait(binary_bar_phase ^ 1);
            if (k == 0) {
              plan.bar_prologue_utccp.wait(args.outer_loop_phase);
            }
            plan.bar_k_ready[buf_idx].wait(bar_phase);
            ku::tcgen05_after_thread_sync();

            Tensor sK = make_tensor(make_smem_ptr(plan.k_tiles[buf_idx]),
                                    SmemLayoutK{});
            Tensor sK_divided = flat_divide(
                sK, Tile<Int<B_TOPK>, Int<D_K / 2>>{})(_, _, _0{}, _);
            ku::utcmma_ts(tiled_mma_P, tQ_part0, sK_divided(_, _, _0{}), tP,
                          true);
            ku::utcmma_ts(tiled_mma_P, tQ_part1, sK_divided(_, _, _1{}), tP,
                          false);
            ku::umma_arrive_noelect(plan.bar_qk_done[buf_idx]);
          }
          if (k > 0) {
            // O += S(i-1)V(i-1)
            auto [buf_idx, bar_phase] = rs.offset_by(-1).get<NUM_BUFS>();
            Tensor sS = make_tensor(make_smem_ptr(plan.s), SmemLayoutS{});
            Tensor sV = make_tensor(make_smem_ptr(plan.v_tiles[buf_idx]),
                                    SmemLayoutV{});

            plan.bar_v_ready[buf_idx].wait(bar_phase);
            auto [__, binary_bar_phase] = rs.offset_by(-1).get<1>();
            plan.bar_so_ready.wait(binary_bar_phase);
            ku::tcgen05_after_thread_sync();

            ku::utcmma_ss(tiled_mma_O, sS, sV, tO, k == 1);
            ku::umma_arrive_noelect(plan.bar_sv_done[buf_idx]);
          }

          rs.update();
        }
        rs = rs.offset_by(-1);
      });
    } else if (warp_idx == 13) {
      // KV valid loading + CLC producer warp
      if (lane_idx < B_TOPK / 8) {
        run_outer_loop([&](const OuterloopArgs& args) {
          int* gIndices = params.indices +
                          args.s_q_idx * params.stride_indices_s_q +
                          args.first_k_block * B_TOPK;
          CUTE_NO_UNROLL
          for (int k = 0; k < args.num_k_blocks; ++k) {
            char k_validness_mask = load_indices_and_generate_mask_in_range(
                lane_idx, gIndices + k * B_TOPK, params.s_kv,
                (args.first_k_block + k) * B_TOPK, args.valid_begin,
                args.valid_end);

            auto [buf_idx, bar_phase] = rs.get<NUM_BUFS>();
            plan.bar_k_valid_free[buf_idx].wait(bar_phase ^ 1);
            plan.is_k_valid[buf_idx][lane_idx] = k_validness_mask;
            plan.bar_k_valid_ready[buf_idx].arrive();

            rs.update();
          }
        });
      } else if (lane_idx == B_TOPK / 8) {
        run_outer_loop([&](const OuterloopArgs& args) {
          plan.bar_clc_empty.wait(args.outer_loop_phase ^ 1);
          ku::issue_clc_query(plan.bar_clc_full, plan.clc_response_obj);
          plan.bar_clc_full.arrive_and_expect_tx(sizeof(plan.clc_response_obj));
        });
      }
    } else if (warp_idx == 14 && elect_one_sync()) {
      // Raw KV producer: one gather4 per 4 rows, each row a 544 B box (its 528
      // bytes and 16 zero bytes)
      run_outer_loop([&](const OuterloopArgs& args) {
        int* gIndices = params.indices +
                        args.s_q_idx * params.stride_indices_s_q +
                        args.first_k_block * B_TOPK;
        CUTE_NO_UNROLL
        for (int k = 0; k < args.num_k_blocks; ++k) {
          int4 indices[B_TOPK / 4];
          int max_indices = -1, min_indices = params.s_kv;
          CUTE_UNROLL
          for (int i = 0; i < B_TOPK / 4; ++i) {
            indices[i] = __ldg((int4*)(gIndices + k * B_TOPK) + i);
            max_indices = max(max_indices, int4_max(indices[i]));
            min_indices = min(min_indices, int4_min(indices[i]));
          }
          // The dequant warpgroup writes zeros for invalid rows without
          // reading them, so a block of invalid rows needs no load
          bool should_skip_tma =
              min_indices == params.s_kv || max_indices == -1;

          auto [buf_idx, bar_phase] = rs.get<NUM_BUFS>();
          plan.bar_raw_free[buf_idx].wait(bar_phase ^ 1);
          if (!should_skip_tma) {
            plan.bar_raw_ready[buf_idx].arrive_and_expect_tx(
                B_TOPK * RAW_ROW_SMEM_BYTES);
            CUTE_UNROLL
            for (int i = 0; i < B_TOPK / 4; ++i) {
              ku::tma_gather4(
                  &(tma_params.tensor_map_kv), plan.bar_raw_ready[buf_idx],
                  plan.raw[buf_idx] + i * 4 * RAW_ROW_SMEM_BYTES, 0, indices[i],
                  (int64_t)TMA::CacheHintSm90::EVICT_LAST);
            }
          } else {
            plan.bar_raw_ready[buf_idx].arrive();
          }

          rs.update();
        }
      });
    }
  }

#else
  if (cute::thread0()) {
    CUTE_INVALID_CONTROL_PATH("This kernel only supports sm100");
  }
#endif
}

template <typename Kernel, typename TmaParams>
__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 1)
    sparse_attn_fwd_kernel(
        __grid_constant__ const typename Kernel::Params params,
        __grid_constant__ const TmaParams tma_params) {
  Kernel::sparse_attn_fwd_kernel_devfunc(params, tma_params);
}

void KernelTemplate::run(const Params& params) {
  KU_ASSERT(params.h_kv == 1);
  KU_ASSERT(params.topk % B_TOPK == 0);  // To save some boundary checks
  KU_ASSERT(params.topk >= 2 * B_TOPK);  // At least 2 blocks, see the kernel
  KU_ASSERT(params.h_q >= 1 && params.h_q <= 2 * B_H);
  KU_ASSERT(params.d_qk == D_K);
  KU_ASSERT(params.d_v == D_V);
  KU_ASSERT((int64_t)params.kv % 16 == 0,
            "The FP8 kv rows must be 16 B aligned, got %p", params.kv);
  KU_ASSERT(
      params.stride_kv_s_kv % 16 == 0 && params.stride_kv_s_kv >= ROW_BYTES,
      "The FP8 kv row stride must be a multiple of 16 bytes and at "
      "least %d, got %d",
      ROW_BYTES, params.stride_kv_s_kv);
  int num_head_blocks = (params.h_q + B_H - 1) / B_H;

  // The TMA descriptors cover the real h_q rows, so that loads zero-fill and
  // stores skip the rows >= h_q, while the kernel indexes num_head_blocks * B_H
  // rows
  auto shape_Q = make_shape(params.h_q, D_K, params.s_q);
  auto tma_Q = cute::make_tma_copy(
      SM90_TMA_LOAD{},
      make_tensor(make_gmem_ptr((bf16*)params.q),
                  make_layout(shape_Q, make_stride(params.stride_q_h_q, _1{},
                                                   params.stride_q_s_q))),
      SmemLayoutQ{});
  shape_Q = make_shape(num_head_blocks * B_H, D_K, params.s_q);

  auto shape_O = make_shape(params.h_q, params.d_v, params.s_q);
  auto tma_O = cute::make_tma_copy(
      SM90_TMA_STORE{},
      make_tensor(make_gmem_ptr((bf16*)params.out),
                  make_layout(shape_O, make_stride(params.d_v, _1{},
                                                   params.h_q * params.d_v))),
      SmemLayoutTiles<1>{});
  shape_O = make_shape(num_head_blocks * B_H, params.d_v, params.s_q);

  // dim0: the 132 words of a row; the 136-word box adds 16 zero bytes per row
  CUtensorMap tensor_map_kv = ku::make_tensor_map(
      {(uint64_t)ROW_BYTES / 4, (uint64_t)params.s_kv},
      {(uint64_t)params.stride_kv_s_kv}, {RAW_ROW_SMEM_BYTES / 4, 1},
      (void*)params.kv, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT32,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
      CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_256B);

  TmaParams<decltype(shape_Q), decltype(tma_Q), decltype(shape_O),
            decltype(tma_O)>
      tma_params = {shape_Q, tma_Q,         shape_O,
                    tma_O,   tensor_map_kv, num_head_blocks};
  auto kernel = &sparse_attn_fwd_kernel<KernelTemplate, decltype(tma_params)>;

  constexpr size_t smem_size = sizeof(SharedMemoryPlan);
  KU_CUDA_CHECK(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  int num_jobs = params.s_q * get_num_splits(params) * num_head_blocks;
  kernel<<<num_jobs, NUM_THREADS, smem_size, params.stream>>>(params,
                                                              tma_params);
  KU_CHECK_KERNEL_LAUNCH();
}

void run_sparse_mqa_fp8_fwd_kernel(const SparseMqaFwdParams& params) {
  KernelTemplate::run(params);
}

}  // namespace sm100::prefill::sparse_mqa::head64_fp8
