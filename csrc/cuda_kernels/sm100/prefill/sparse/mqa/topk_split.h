#pragma once

#include <type_traits>

#include <cute/tensor.hpp>

#include "params.h"

namespace sm100::prefill::sparse_mqa {

// The part of one query's top-k list that a CTA (cluster) processes.
struct TopkSlice {
  int s_q_idx;
  int split_idx;
  // The CTA iterates over num_blocks blocks of B_TOPK indices starting at
  // first_block, and attends only to positions in [valid_begin, valid_end).
  int first_block;
  int num_blocks;
  int valid_begin;
  int valid_end;
};

template <typename Params>
CUTE_HOST_DEVICE int get_num_splits(const Params& params) {
  if constexpr (std::is_same_v<Params, SparseMqaFwdParams>) {
    return params.num_splits > 1 ? params.num_splits : 1;
  } else {
    return 1;
  }
}

/*
Map a job (a query, or with the sparse MQA split a (query, split) pair, splits
of a query being adjacent) to the slice of top-k indices it attends to.

Split j owns blocks [j * split_num_blocks, (j + 1) * split_num_blocks), cut at
topk_length. The kernels need at least MIN_BLOCKS iterations: a slice with fewer
blocks still iterates over MIN_BLOCKS, starting earlier when it would run past
the end of the indices row, and masks every position outside its own range.
Without a split this is exactly the unsplit kernel's loop.
*/
template <int B_TOPK, int MIN_BLOCKS, typename Params>
CUTE_DEVICE TopkSlice get_topk_slice(const Params& params, int job_idx) {
  int num_splits = get_num_splits(params);
  int s_q_idx = job_idx / num_splits;
  int split_idx = job_idx % num_splits;
  int topk_length = params.topk_length != nullptr
                        ? __ldg(params.topk_length + s_q_idx)
                        : params.topk;
  if constexpr (std::is_same_v<Params, SparseMqaFwdParams>) {
    if (num_splits > 1) {
      int total_blocks = params.topk / B_TOPK;
      int begin_block = split_idx * params.split_num_blocks;
      int end_block = min(begin_block + params.split_num_blocks,
                          cute::ceil_div(topk_length, B_TOPK));
      int num_blocks = max(end_block - begin_block, MIN_BLOCKS);
      int first_block = min(begin_block, total_blocks - num_blocks);
      int valid_end =
          min(topk_length, (begin_block + params.split_num_blocks) * B_TOPK);
      return {
          s_q_idx,  split_idx, first_block, num_blocks, begin_block * B_TOPK,
          valid_end};
    }
  }
  return {s_q_idx, 0,
          0,       max(cute::ceil_div(topk_length, B_TOPK), MIN_BLOCKS),
          0,       topk_length};
}

}  // namespace sm100::prefill::sparse_mqa
