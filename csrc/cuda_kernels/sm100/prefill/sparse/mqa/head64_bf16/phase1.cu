#include "phase1.h"
#include "phase1.cuh"

namespace sm100::prefill::sparse_mqa::head64_bf16 {

template void run_sparse_fwd_phase1_kernel<
    SparseAttnFwdMode::Prefill, 256, 256>(const SparseMqaFwdParams& params);

}  // namespace sm100::prefill::sparse_mqa::head64_bf16
