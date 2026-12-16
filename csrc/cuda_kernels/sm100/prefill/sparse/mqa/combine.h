#pragma once

#include "params.h"

namespace sm100::prefill::sparse_mqa {

// The most top-k splits combine_sparse_mqa_splits merges (one per lane)
constexpr int SPARSE_MQA_MAX_SPLITS = 32;

/*
Merge the per-split partial results of the sparse MQA kernels (o_accum,
lse_accum and max_logits_accum, see SparseMqaFwdParams) into out,
lse and max_logits, applying attn_sink. A query with no valid index in any split
gets a zero output, lse = +inf and max_logits = -inf, as without splits.
*/
void combine_sparse_mqa_splits(const SparseMqaFwdParams& params);

}  // namespace sm100::prefill::sparse_mqa
