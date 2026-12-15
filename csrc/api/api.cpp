#include <Python.h>

#include <torch/csrc/stable/library.h>

#include "interfaces.h"

STABLE_TORCH_LIBRARY(_flashmla_C, m) {
    m.def("sparse_decode_fwd(Tensor q, Tensor kv, Tensor indices, Tensor? topk_length, Tensor? attn_sink, Tensor(a!)? tile_scheduler_metadata, Tensor(b!)? num_splits, Tensor? extra_kv, Tensor? extra_indices, Tensor? extra_topk_length, int d_v, float sm_scale, Tensor(c!)? out_=None, bool enable_batch_invariant=False) -> (Tensor(c!), Tensor, Tensor(a)?, Tensor(b)?)");
    m.def("sparse_decode_h64_compact(Tensor q, Tensor kv, Tensor indices, Tensor topk_length, Tensor? extra_kv, Tensor? extra_indices, Tensor? extra_topk_length, Tensor attn_sink, Tensor? positions, Tensor? cos_sin, float sm_scale, bool fuse_q_rope=False, bool fuse_o_inv_rope=False, int num_splits=0, Tensor(a!)? out_=None) -> (Tensor(a!), Tensor)");
    m.def("dense_decode_fwd(Tensor q, Tensor kcache, int head_size_v, Tensor seqlens_k, Tensor block_table, float softmax_scale, bool is_causal, Tensor(a!)? tile_scheduler_metadata, Tensor(b!)? num_splits, Tensor(c!)? out_) -> (Tensor(c!), Tensor, Tensor(a)?, Tensor(b)?)");
    m.def("sparse_prefill_fwd(Tensor q, Tensor kv, Tensor indices, float sm_scale, int d_v, Tensor? attn_sink, Tensor? topk_length, Tensor(a!)? out_) -> Tensor[]");
    m.def("dense_prefill_fwd(Tensor workspace_buffer, Tensor q, Tensor k, Tensor v, Tensor cumulative_seqlen_q, Tensor cumulative_seqlen_kv, Tensor(a!) o, Tensor(b!) lse, int mask_mode_code, float softmax_scale, int max_seqlen_q, int max_seqlen_kv, bool is_varlen) -> ()");
    m.def("fused_norm_rope_attn_rope_cast_fwd(Tensor q, Tensor kv, Tensor indices, float sm_scale, int d_v, Tensor? attn_sink, Tensor? topk_length, bool enable_q_norm, float rms_norm_eps, Tensor token_positions, bool is_rope_neox_style, int rope_dim, Tensor cos_sin_cache, int n_wv_group, int num_per_channels, bool use_tma_aligned_col_major_sf, bool round_sf, bool use_packed_ue8m0, Tensor(d!)? out_fp8=None, Tensor(e!)? out_sf=None, bool head_major=False, Tensor(f!)? out_bf16=None) -> Tensor[]");
    m.def("fused_norm_rope_attn_rope_cast_decode(Tensor q, Tensor kv, Tensor indices, float sm_scale, int d_v, Tensor? attn_sink, Tensor? topk_length, Tensor? extra_kv, Tensor? extra_indices, Tensor? extra_topk_length, bool enable_q_norm, float rms_norm_eps, Tensor token_positions, bool is_rope_neox_style, int rope_dim, Tensor cos_sin_cache, int n_wv_group, int num_per_channels, bool use_tma_aligned_col_major_sf, bool round_sf, bool use_packed_ue8m0, Tensor(d!)? out_fp8=None, Tensor(e!)? out_sf=None, bool head_major=False, int num_splits=0) -> Tensor[]");
    m.def("permute_q_b_proj(Tensor q_b_proj, Tensor scale_factors, int h_q, int d_q) -> Tensor[]");
    m.def("permute_wv_proj(Tensor wv_proj, Tensor scale_factors, int wv_group_size, int d_o) -> Tensor[]");
#ifdef FLASH_MLA_ENABLE_DENSE_BWD
    // Dense prefill backward is only registered when its kernel is compiled
    // (standalone setup.py). vLLM's integrated build is inference-only and does
    // not compile fmha_cutlass_bwd_sm100.cu, matching the original 4-op library.
    m.def("dense_prefill_bwd(Tensor(a!) workspace_buffer, Tensor d_o, Tensor q, Tensor k, Tensor v, Tensor o, Tensor lse, Tensor cumulative_seqlen_q, Tensor cumulative_seqlen_kv, Tensor(b!) dq, Tensor(c!) dk, Tensor(d!) dv, int mask_mode_code, float softmax_scale, int max_seqlen_q, int max_seqlen_kv, bool is_varlen) -> ()");
#endif
}

STABLE_TORCH_LIBRARY_IMPL(_flashmla_C, CUDA, m) {
    m.impl("sparse_decode_fwd", TORCH_BOX(&sparse_attn_decode_interface));
    m.impl("sparse_decode_h64_compact", TORCH_BOX(&sparse_decode_h64_compact));
    m.impl("dense_decode_fwd", TORCH_BOX(&dense_attn_decode_interface));
    m.impl("sparse_prefill_fwd", TORCH_BOX(&sparse_attn_prefill_interface));
    m.impl("dense_prefill_fwd", TORCH_BOX(&FMHACutlassSM100FwdRun));
    m.impl("fused_norm_rope_attn_rope_cast_fwd", TORCH_BOX(&fused_norm_rope_attn_rope_cast_fwd));
    m.impl("fused_norm_rope_attn_rope_cast_decode", TORCH_BOX(&fused_norm_rope_attn_rope_cast_decode));
    m.impl("permute_q_b_proj", TORCH_BOX(&permute_q_b_proj));
    m.impl("permute_wv_proj", TORCH_BOX(&permute_wv_proj));
#ifdef FLASH_MLA_ENABLE_DENSE_BWD
    m.impl("dense_prefill_bwd", TORCH_BOX(&FMHACutlassSM100BwdRun));
#endif
}

// To enable vLLM to import vllm._flashmla_C as a python module
PyMODINIT_FUNC PyInit__flashmla_C() {
    static struct PyModuleDef module = {
        PyModuleDef_HEAD_INIT, "_flashmla_C", nullptr, 0, nullptr};
    return PyModule_Create(&module);
}
