#pragma once

#include "params.h"
#include "../../fused_head_major.h"

namespace legacy::sm90::decode::sparse {

template<ModelType MODEL_TYPE, int NUM_HEADS>
void run_flash_splitkv_mla_fp8_sparse_kernel(const SparseAttnDecodeParams &params);

int choose_h64_compact_splits(int64_t rows, bool dual, int64_t total_blocks, int num_sms);
void run_h64_compact_decode(const H64CompactDecodeParams& params);

struct FusedDecodeArgs : HeadMajorFp8Args {};

void run_fused_decode(const SparseAttnDecodeParams& params, const FusedDecodeArgs& output);

}
