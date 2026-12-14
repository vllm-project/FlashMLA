#pragma once

#include "params.h"
#include "../../fused_head_major.h"

namespace legacy::sm90::prefill::sparse_fwd {

template<int D_QK, bool HAVE_TOPK_LENGTH>
void run_fwd_phase1_kernel(const SparseAttnFwdParams& params);

struct HeadMajorPrefillParams : SparseAttnFwdParams {
    HeadMajorFp8Args output;
    int64_t group_stride = 0;  // BF16 elements, including other chunks in this batch.
};

void run_head_major_prefill(const HeadMajorPrefillParams& params);

}
