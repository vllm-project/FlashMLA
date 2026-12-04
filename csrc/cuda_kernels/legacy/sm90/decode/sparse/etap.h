#pragma once

#include <algorithm>
#include <cstdint>

#include "params.h"

namespace legacy::sm90::decode::sparse {

constexpr int etap_decode_ctas_per_sm(ModelType model_type, int heads) {
    return model_type == ModelType::V4 && heads == 8 ? 2 : 1;
}

inline bool etap_decode_combine_output_is_aligned(const SparseAttnDecodeParams& params) {
    // The shared combine kernel stores four BF16 values (8 bytes) at a time.
    // ETAP's unsplit epilogue also supports unaligned output views.
    return reinterpret_cast<uintptr_t>(params.out) % 8 == 0
        && params.stride_o_b % 4 == 0
        && params.stride_o_s_q % 4 == 0
        && params.stride_o_h_q % 4 == 0;
}

inline int etap_decode_num_splits(const SparseAttnDecodeParams& params, bool force_unsplit) {
    if (force_unsplit) return 1;
    const int tiles = (params.topk + 63) / 64 + (params.extra_topk + 63) / 64;
    const int queries = params.b * params.s_q;
    // Expose individual tiles at low query concurrency. Round the CTA target
    // down so a nearly full wave does not require another persistent iteration.
    const int ctas = params.num_sm * etap_decode_ctas_per_sm(params.model_type, params.h_q);
    return std::min(tiles, std::clamp(ctas / queries, 1, 32));
}

void run_etap_decode(const SparseAttnDecodeParams& params, int num_splits);

}  // namespace legacy::sm90::decode::sparse
