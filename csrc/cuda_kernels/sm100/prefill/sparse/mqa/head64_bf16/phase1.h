#pragma once

#include "params.h"

namespace sm100::prefill::sparse_mqa::head64_bf16 {

template <SparseAttnFwdMode FWD_MODE, int D_QK, int D_V>
void run_sparse_fwd_phase1_kernel(const SparseFwdParamsT<D_QK>& params);

}
