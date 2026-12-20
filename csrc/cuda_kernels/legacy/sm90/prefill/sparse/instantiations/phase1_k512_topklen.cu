#include "../phase1.h"
#include "../phase1.cuh"

namespace legacy::sm90::prefill::sparse_fwd {

// NOTE (intlsy): We instantiate run_fwd_phase1_kernel in two .cu files as functions with HAVE_TOPK_LENGTH
// = true / false respectively, to compile them in parallel.
template void run_fwd_phase1_kernel<512, true>(const SparseAttnFwdParams& params);

void run_head_major_prefill(const HeadMajorPrefillParams& params) {
    if (params.out) {
        KernelTemplate<512, true, true, true>::run(params);
    } else {
        KernelTemplate<512, true, true>::run(params);
    }
}

}
