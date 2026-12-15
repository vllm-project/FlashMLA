#include "common.h"

#include "params.h"
#include "cuda_kernels/legacy/sm90/decode/sparse/splitkv_mla.h"
#include "cuda_kernels/legacy/sm90/prefill/sparse/phase1.h"

#include "cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.h"
#include "cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/permute_q_b_proj/kernel.h"
#include "cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/permute_wv_proj/kernel.h"

// The V4 decode kernel, which upstream dropped in the 2026.09.30 release
#include "cuda_kernels/legacy/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.h"

using bf16 = cutlass::bfloat16_t;

using Params = sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::core_attn::ParamT<SparseAttnFwdMode::Prefill>;
using DecodeParams = sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::core_attn::ParamT<SparseAttnFwdMode::Decode>;
using Config = sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::core_attn::Config;
using LegacyConfig = legacy::sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::core_attn::Config;

static Tensor allocate_scale_factor(
    uint32_t batch_size,
    uint32_t hidden_dim,
    uint32_t scale_gran,
    const Tensor &like,
    std::optional<uint32_t> extra_dim = std::nullopt,
    ScalarType scale_type = ScalarType::Int) {
    const uint32_t channels_per_word = scale_gran * (scale_type == ScalarType::Int ? 4 : 1);
    STD_TORCH_CHECK(hidden_dim % channels_per_word == 0);
    uint32_t sf_align_requirement = 16u / sizeof(int32_t);
    uint32_t aligned_batch_size_for_sf = (batch_size + sf_align_requirement - 1) / sf_align_requirement * sf_align_requirement;
    uint32_t leading_dim = extra_dim.value_or(1);
    Tensor sf = torch::stable::new_empty(
        like,
        {leading_dim, hidden_dim / channels_per_word, aligned_batch_size_for_sf},
        scale_type);
    KU_CHECK_CONTIGUOUS(sf);
    sf = torch::stable::transpose(sf, 1, 2);
    sf = torch::stable::narrow(sf, 1, 0, batch_size);
    if (!extra_dim.has_value())
        sf = torch::stable::squeeze(sf, 0);
    return sf;
}

// Resolve the FP8 output pair (activation and scales) of the fused kernel: validate the caller-provided
// buffers, or allocate fresh ones. Both must be given or both omitted.
//
// Caller-provided buffers let several launches (e.g. the prefill and decode segments of one mixed step) write disjoint
// token ranges of one shared buffer, so that a single wv_proj einsum can consume the whole step without a concat copy.
// The checks below are exactly what the kernel needs, not what DeepGEMM needs:
//   - out_fp8: [s_q, n_wv_group, wv_group_size*d_v], e4m3, contiguous. The kernel hard-codes the token stride to
//     n_wv_group*wv_group_size*d_v, so a token range of a larger contiguous [N, n_wv_group, wv_group_size*d_v] buffer
//     is accepted, and nothing else. 32 B aligned since the epilogue uses 256-bit stores.
//   - out_sf: one 32-bit word per 128 channels, with stride 1 along the token dim (MN-major). The
//     word holds an FP32 scale on the Hopper head-major path or packed UE8M0 scales on Blackwell. The
//     group / head-dim strides are passed through to the kernel, so a token range of a shared scale buffer allocated for
//     N >= s_q tokens (head-dim stride == align(N, 4), see allocate_scale_factor) is accepted. DeepGEMM additionally
//     requires stride(2) == align(mn, 4) for the `mn` it is finally called with; that is the caller's responsibility.
static std::pair<Tensor, Tensor> resolve_fp8_outputs(
    const std::optional<Tensor> &out_fp8_,
    const std::optional<Tensor> &out_sf_,
    const Tensor &like,
    int64_t s_q,
    int64_t n_wv_group,
    int64_t wv_group_size,
    int64_t d_v,
    uint32_t out_sf_scale_gran,
    ScalarType scale_type = ScalarType::Int
) {
    STD_TORCH_CHECK(out_fp8_.has_value() == out_sf_.has_value(), "out_fp8 and out_sf must be provided together (or both omitted)");
    const int64_t row_elems = wv_group_size * d_v;
    const int64_t num_scale_words = row_elems / (out_sf_scale_gran * (scale_type == ScalarType::Int ? 4 : 1));

    Tensor out_fp8, out_sf;
    if (out_fp8_.has_value()) {
        out_fp8 = out_fp8_.value();
        out_sf = out_sf_.value();

        KU_CHECK_DEVICE(out_fp8);
        KU_CHECK_DEVICE(out_sf);
        KU_CHECK_DTYPE(out_fp8, ScalarType::Float8_e4m3fn);
        STD_TORCH_CHECK(out_sf.scalar_type() == scale_type,
            scale_type == ScalarType::Float ? "out_sf must contain float32 scales for head-major decode or prefill"
                                            : "out_sf must have dtype int32");
        KU_CHECK_NDIM(out_fp8, 3);
        KU_CHECK_NDIM(out_sf, 3);
        KU_CHECK_SHAPE(out_fp8, s_q, n_wv_group, row_elems);
        KU_CHECK_SHAPE(out_sf, s_q, n_wv_group, num_scale_words);

        KU_CHECK_CONTIGUOUS(out_fp8);
        STD_TORCH_CHECK(reinterpret_cast<uintptr_t>(out_fp8.data_ptr()) % 32 == 0,
            "out_fp8 must be 32-byte aligned (the epilogue uses 256-bit stores)");

        // Token dim must be the unit-stride dim. PyTorch normalizes the stride of a size-1 dim, so skip the check when s_q == 1.
        STD_TORCH_CHECK(s_q == 1 || out_sf.stride(0) == 1,
            "out_sf must have stride 1 along the token dimension (TMA-aligned MN-major layout), got stride(0) = ", out_sf.stride(0));
        // The remaining strides only need to keep the s_q tokens of the different (group, head-dim block) columns from overlapping.
        STD_TORCH_CHECK(num_scale_words == 1 || out_sf.stride(2) >= s_q,
            "out_sf.stride(2) (", out_sf.stride(2), ") must be >= s_q (", s_q, "): the head-dim blocks of one token range must not overlap");
        STD_TORCH_CHECK(n_wv_group == 1 || out_sf.stride(1) >= num_scale_words * out_sf.stride(2),
            "out_sf.stride(1) (", out_sf.stride(1), ") must be >= size(2) * stride(2) (", num_scale_words * out_sf.stride(2), "): the wv groups must not overlap");
    } else {
        out_fp8 = torch::stable::new_empty(like, {s_q, n_wv_group, row_elems}, ScalarType::Float8_e4m3fn);
        out_sf = allocate_scale_factor(s_q, row_elems, out_sf_scale_gran, like, n_wv_group, scale_type);
        out_sf = torch::stable::transpose(out_sf, 0, 1);
        KU_CHECK_CONTIGUOUS(out_fp8);
        STD_TORCH_CHECK(out_sf.stride(0) == 1);
    }
    return {out_fp8, out_sf};
}

std::vector<Tensor> fused_norm_rope_attn_rope_cast_fwd(
    const Tensor &q,
    const Tensor &kv,
    const Tensor &indices,
    double sm_scale,
    int64_t d_v,
    const std::optional<Tensor> &attn_sink,
    const std::optional<Tensor> &topk_length,
    bool enable_q_norm,
    double rms_norm_eps,
    const Tensor &token_positions,
    bool is_rope_neox_style,
    int64_t rope_dim,
    const Tensor &cos_sin_cache,

    int64_t n_wv_group,
    int64_t num_per_channels,
    bool use_tma_aligned_col_major_sf,
    bool round_sf,
    bool use_packed_ue8m0,
    const std::optional<Tensor> &out_fp8_,
    const std::optional<Tensor> &out_sf_,
    bool head_major,
    const std::optional<Tensor> &out_bf16
) {
    KU_CHECK_DEVICE(q);
    torch::stable::accelerator::DeviceGuard device_guard(q.get_device_index());
    Arch arch;
    STD_TORCH_CHECK(head_major ? arch.is_sm90a() : arch.is_sm100f(),
        head_major ? "Head-major fused prefill requires SM90" : "Fused prefill using permuted Q requires SM100f");

    KU_CHECK_NDIM(q, 3);
    KU_CHECK_NDIM(kv, 3);
    KU_CHECK_NDIM(indices, 3);
    KU_CHECK_NDIM(attn_sink, 1);
    KU_CHECK_NDIM(topk_length, 1);
    KU_CHECK_NDIM(token_positions, 1);
    KU_CHECK_NDIM(cos_sin_cache, 2);

    int s_q = q.size(0);
    int s_kv = kv.size(0);
    int h_q = q.size(1);
    int h_kv = kv.size(1);
    int d_qk = q.size(2);
    int topk = indices.size(2);
    STD_TORCH_CHECK(n_wv_group > 0 && h_q % n_wv_group == 0, "n_wv_group must be positive and divide h_q");
    uint32_t wv_group_size = h_q / n_wv_group;
    STD_TORCH_CHECK(is_rope_neox_style == false, "Only `is_rope_neox_style == False` is supported");
    STD_TORCH_CHECK(use_tma_aligned_col_major_sf == true, "`use_tma_aligned_col_major_sf` must be True");
    STD_TORCH_CHECK(round_sf == true, "`round_sf` must be True");
    STD_TORCH_CHECK(use_packed_ue8m0 == !head_major,
        head_major ? "Head-major prefill requires FP32 scales" : "Prefill requires packed UE8M0 scales");

    KU_CHECK_DEVICE(kv);
    KU_CHECK_DEVICE(indices);
    KU_CHECK_DEVICE(attn_sink);
    KU_CHECK_DEVICE(topk_length);
    KU_CHECK_DEVICE(token_positions);
    KU_CHECK_DEVICE(cos_sin_cache);
    
    KU_CHECK_DTYPE(q, ScalarType::BFloat16);
    KU_CHECK_DTYPE(kv, ScalarType::BFloat16);
    KU_CHECK_DTYPE(indices, ScalarType::Int);
    KU_CHECK_DTYPE(attn_sink, ScalarType::Float);
    KU_CHECK_DTYPE(topk_length, ScalarType::Int);
    KU_CHECK_DTYPE(token_positions, ScalarType::Long);
    KU_CHECK_DTYPE(cos_sin_cache, ScalarType::Float);
    
    KU_CHECK_SHAPE(q, s_q, h_q, d_qk);
    KU_CHECK_SHAPE(kv, s_kv, h_kv, d_qk);
    KU_CHECK_SHAPE(indices, s_q, h_kv, topk);
    KU_CHECK_SHAPE(attn_sink, h_q);
    KU_CHECK_SHAPE(topk_length, s_q);
    KU_CHECK_SHAPE(token_positions, s_q);
    KU_CHECK_SHAPE(cos_sin_cache, cos_sin_cache.size(0), rope_dim);
    
    KU_CHECK_LAST_DIM_CONTIGUOUS(q);
    STD_TORCH_CHECK(q.stride(1) == d_qk, "Q must be contiguous within each token");
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(indices);
    KU_CHECK_LAST_DIM_CONTIGUOUS(attn_sink);
    KU_CHECK_CONTIGUOUS(topk_length);
    KU_CHECK_CONTIGUOUS(token_positions);
    KU_CHECK_CONTIGUOUS(cos_sin_cache);

    STD_TORCH_CHECK(num_per_channels == (head_major ? 128 : 32), "Unsupported prefill scale granularity");
    if (head_major) {
        STD_TORCH_CHECK(h_q == 64 && h_kv == 1 && d_qk == 512 && d_v == 512 &&
            n_wv_group == 8 && rope_dim == 64 && !enable_q_norm,
            "SM90 prefill requires H64, one KV head, D512, eight groups, 64 RoPE channels and no Q norm");
        STD_TORCH_CHECK(s_q == 0 || cos_sin_cache.size(0) > 0, "Expected a nonempty RoPE table");
        STD_TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 && q.stride(0) % 8 == 0 &&
            reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 == 0 && kv.stride(0) % 8 == 0,
            "SM90 prefill requires 16-byte aligned Q and KV rows");
        auto device = q.get_device_index();
        auto on_device = [device](const std::optional<Tensor>& t) {
            return !t || t->get_device_index() == device;
        };
        STD_TORCH_CHECK(kv.get_device_index() == device && indices.get_device_index() == device &&
            token_positions.get_device_index() == device && cos_sin_cache.get_device_index() == device &&
            on_device(attn_sink) && on_device(topk_length) && on_device(out_fp8_) && on_device(out_sf_),
            "All SM90 prefill tensors must be on the same CUDA device");
    } else {
        STD_TORCH_CHECK(d_v % (num_per_channels * 4) == 0);
    }
    Tensor out_fp8, out_sf;
    if (out_bf16) {
        STD_TORCH_CHECK(head_major && !out_fp8_ && !out_sf_,
            "Grouped BF16 output requires head-major prefill and excludes FP8 buffers");
        const auto& y = *out_bf16;
        KU_CHECK_DEVICE(y);
        KU_CHECK_NDIM(y, 3);
        KU_CHECK_DTYPE(y, ScalarType::BFloat16);
        KU_CHECK_SHAPE(y, 8, s_q, 4096);
        STD_TORCH_CHECK(y.get_device_index() == q.get_device_index() &&
            y.stride(2) == 1 && y.stride(1) == 4096 && y.stride(0) % 4096 == 0 &&
            y.stride(0) >= int64_t(s_q) * 4096 && y.stride(0) < (int64_t(1) << 39) &&
            reinterpret_cast<uintptr_t>(y.data_ptr()) % 16 == 0,
            "Expected 16-byte aligned grouped BF16 output with full-batch group stride on Q device");
    } else {
        auto buffers = resolve_fp8_outputs(out_fp8_, out_sf_, q, s_q, n_wv_group,
            wv_group_size, d_v, num_per_channels, head_major ? ScalarType::Float : ScalarType::Int);
        out_fp8 = buffers.first;
        out_sf = buffers.second;
    }
    Tensor max_logits = torch::stable::new_empty(q, {s_q, h_q}, ScalarType::Float);
    Tensor lse = torch::stable::new_empty(q, {s_q, h_q}, ScalarType::Float);
    KU_CHECK_CONTIGUOUS(max_logits);
    KU_CHECK_CONTIGUOUS(lse);

    Params params = {
        s_q, s_kv, h_q, h_kv, d_qk, d_v, topk,
        sm_scale, sm_scale * LOG_2_E,

        (bf16*)q.data_ptr(),
        (bf16*)kv.data_ptr(),
        (int*)indices.data_ptr(),
        ku::get_optional_tensor_ptr<float>(attn_sink),
        ku::get_optional_tensor_ptr<int>(topk_length),

        int64_stride_to_int(q.stride(0)), int64_stride_to_int(q.stride(1)),
        int64_stride_to_int(kv.stride(0)), int64_stride_to_int(kv.stride(1)),
        int64_stride_to_int(indices.stride(0)), int64_stride_to_int(indices.stride(1)),

        out_bf16 ? (bf16*)out_bf16->data_ptr() : nullptr,
        (float*)max_logits.data_ptr(),
        (float*)lse.data_ptr(),

        // Grouped and FP8 output have their own strides.
        0, 0,

        SparseAttnFwdMode::Prefill,
        arch.num_sms,
        get_current_cuda_stream(q),

        enable_q_norm,
        rms_norm_eps,
        (int64_t*)token_positions.data_ptr(),
        is_rope_neox_style,
        rope_dim,
        (float*)cos_sin_cache.data_ptr(),

        n_wv_group,
        wv_group_size,
        num_per_channels,
        use_tma_aligned_col_major_sf,
        round_sf,
        use_packed_ue8m0,

        out_bf16 ? nullptr : (fp8_e4m3*)out_fp8.data_ptr(),
        out_bf16 ? nullptr : (uint32_t*)out_sf.data_ptr(),
        out_bf16 ? 0u : (uint32_t)int64_stride_to_int(out_sf.stride(1)),
        out_bf16 ? 0u : (uint32_t)int64_stride_to_int(out_sf.stride(2))
    };

    if (head_major) {
        if (out_bf16) {
            if (s_q > 0) {
                legacy::sm90::prefill::sparse_fwd::run_head_major_prefill({
                    params, {params.token_positions, params.cos_sin_cache, nullptr, nullptr, 0, 0},
                    out_bf16->stride(0)
                });
            }
            return {*out_bf16, max_logits, lse};
        }
        if (s_q > 0) {
            legacy::sm90::prefill::sparse_fwd::run_head_major_prefill({
                params, {params.token_positions, params.cos_sin_cache,
                         static_cast<uint8_t*>(out_fp8.data_ptr()), static_cast<float*>(out_sf.data_ptr()),
                         int64_stride_to_int(out_sf.stride(1)), int64_stride_to_int(out_sf.stride(2))}
            });
        }
        return {out_fp8, out_sf, max_logits, lse};
    }

    STD_TORCH_CHECK(h_q == 64 || h_q == 128, "Only h_q == 64 or 128 is supported for fused_norm_rope_attn_rope_cast_fwd, got ", h_q);
    DISPATCH_NUM_HEADS(h_q, H_Q, ([&]() {
        DISPATCH_BOOLEAN_FLAG(enable_q_norm, ENABLE_Q_NORM, ([&]() {
            // The KV of a prefill is bf16, so the KV cache format is inert and V4 uses this kernel too
            sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::core_attn::run_fused_norm_rope_attn_rope_cast_fwd_kernel<Config{SparseAttnFwdMode::Prefill, ModelType::V41, ModelType::V41, H_Q, ENABLE_Q_NORM}>(params);
        }));
    }));

    return {out_fp8, out_sf, max_logits, lse};
}


std::vector<Tensor> fused_norm_rope_attn_rope_cast_decode(
    const Tensor &q,        // [s_q, h_q, d_qk]
    const Tensor &kv,       // [num_blocks, page_block_size, h_kv, bytes_per_token], paged quantized KV cache
    const Tensor &indices,  // [s_q, topk]
    double sm_scale,
    int64_t d_v,
    const std::optional<Tensor> &attn_sink,         // [h_q]
    const std::optional<Tensor> &topk_length,       // [s_q]
    const std::optional<Tensor> &extra_kv,          // [extra_num_blocks, extra_page_block_size, h_kv, bytes_per_token]
    const std::optional<Tensor> &extra_indices,     // [s_q, extra_topk]
    const std::optional<Tensor> &extra_topk_length, // [s_q]
    bool enable_q_norm,
    double rms_norm_eps,
    const Tensor &token_positions,  // [s_q]
    bool is_rope_neox_style,
    int64_t rope_dim,
    const Tensor &cos_sin_cache,    // [*, rope_dim]

    int64_t n_wv_group,
    int64_t num_per_channels,
    bool use_tma_aligned_col_major_sf,
    bool round_sf,
    bool use_packed_ue8m0,
    const std::optional<Tensor> &out_fp8_,
    const std::optional<Tensor> &out_sf_,
    bool head_major,
    int64_t num_splits
) {
    KU_CHECK_DEVICE(q);
    torch::stable::accelerator::DeviceGuard device_guard(q.get_device_index());
    Arch arch;
    if (head_major) {
        STD_TORCH_CHECK(arch.is_sm90a(), "Head-major fused decode requires SM90");
    } else {
        STD_TORCH_CHECK(arch.is_sm100f(), "Fused decode using permuted Q requires SM100f");
    }

    KU_CHECK_NDIM(q, 3);
    KU_CHECK_NDIM(kv, 4);
    KU_CHECK_NDIM(indices, 2);
    KU_CHECK_NDIM(attn_sink, 1);
    KU_CHECK_NDIM(topk_length, 1);
    KU_CHECK_NDIM(extra_kv, 4);
    KU_CHECK_NDIM(extra_indices, 2);
    KU_CHECK_NDIM(extra_topk_length, 1);
    KU_CHECK_NDIM(token_positions, 1);
    KU_CHECK_NDIM(cos_sin_cache, 2);

    int s_q = int64_stride_to_int(q.size(0));
    int h_q = q.size(1);
    int d_qk = q.size(2);
    int num_blocks = kv.size(0);
    int page_block_size = kv.size(1);
    int h_kv = kv.size(2);
    int topk = indices.size(1);

    bool have_extra_kvcache = extra_kv.has_value();

    int extra_num_blocks = 0, extra_page_block_size = 0, extra_topk = 0;
    if (have_extra_kvcache) {
        extra_num_blocks = extra_kv->size(0);
        extra_page_block_size = extra_kv->size(1);
    }
    if (extra_indices.has_value()) {
        extra_topk = extra_indices->size(-1);
    }

    // Metadata sanity check
    STD_TORCH_CHECK(s_q > 0);
    STD_TORCH_CHECK(h_q == 64 || h_q == 128, "Only h_q == 64 or 128 is supported for fused_norm_rope_attn_rope_cast_decode, got ", h_q);
    STD_TORCH_CHECK(h_kv == 1, "Currently only MQA (i.e. h_kv == 1) is supported");
    STD_TORCH_CHECK(d_qk == 512, "Only head_size_k == 512 (V4 / V4.1) is supported");
    STD_TORCH_CHECK(d_v == 512, "Only head_size_v == 512 is supported");
    STD_TORCH_CHECK(topk > 0);
    STD_TORCH_CHECK(n_wv_group > 0 && h_q % n_wv_group == 0, "h_q %% n_wv_group != 0");
    uint32_t wv_group_size = h_q / n_wv_group;

    if (have_extra_kvcache) {
        STD_TORCH_CHECK(extra_indices.has_value(), "extra_indices must be provided when extra_kv is provided");
    } else {
        STD_TORCH_CHECK(!extra_indices.has_value(), "extra_indices must not be provided when extra_kv is not provided");
        STD_TORCH_CHECK(!extra_topk_length.has_value(), "extra_topk_length must not be provided when extra_kv is not provided");
    }

    STD_TORCH_CHECK(num_per_channels == (head_major ? 128 : 32),
        head_major ? "head-major decode requires num_per_channels=128" : "num_per_channels must be 32");
    STD_TORCH_CHECK(is_rope_neox_style == false, "Only `is_rope_neox_style == False` is supported");
    STD_TORCH_CHECK(use_tma_aligned_col_major_sf == true, "`use_tma_aligned_col_major_sf` must be True");
    STD_TORCH_CHECK(round_sf == true, "`round_sf` must be True");
    STD_TORCH_CHECK(use_packed_ue8m0 == !head_major,
        head_major ? "head-major decode requires FP32 scales" : "decode requires packed UE8M0 scales");

    // Check device
    KU_CHECK_DEVICE(q);
    KU_CHECK_DEVICE(kv);
    KU_CHECK_DEVICE(indices);
    KU_CHECK_DEVICE(attn_sink);
    KU_CHECK_DEVICE(topk_length);
    KU_CHECK_DEVICE(extra_kv);
    KU_CHECK_DEVICE(extra_indices);
    KU_CHECK_DEVICE(extra_topk_length);
    KU_CHECK_DEVICE(token_positions);
    KU_CHECK_DEVICE(cos_sin_cache);

    // Check data type
    KU_CHECK_DTYPE(q, ScalarType::BFloat16);
    STD_TORCH_CHECK(kv.scalar_type() == ScalarType::Float8_e4m3fn || kv.scalar_type() == ScalarType::Char || kv.scalar_type() == ScalarType::Byte, "kv must have dtype fp8_e4m3fn, int8 or uint8");
    if (have_extra_kvcache) {
        STD_TORCH_CHECK(extra_kv->scalar_type() == ScalarType::Float8_e4m3fn || extra_kv->scalar_type() == ScalarType::Char || extra_kv->scalar_type() == ScalarType::Byte, "extra_kv must have dtype fp8_e4m3fn, int8 or uint8");
    }
    KU_CHECK_DTYPE(indices, ScalarType::Int);
    KU_CHECK_DTYPE(attn_sink, ScalarType::Float);
    KU_CHECK_DTYPE(topk_length, ScalarType::Int);
    KU_CHECK_DTYPE(extra_indices, ScalarType::Int);
    KU_CHECK_DTYPE(extra_topk_length, ScalarType::Int);
    KU_CHECK_DTYPE(token_positions, ScalarType::Long);
    KU_CHECK_DTYPE(cos_sin_cache, ScalarType::Float);

    // Check layout
    KU_CHECK_LAST_DIM_CONTIGUOUS(q);
    STD_TORCH_CHECK(q.stride(1) == d_qk, "q must be contiguous within each token, got q.stride(1) = ", q.stride(1));
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(indices);
    KU_CHECK_CONTIGUOUS(attn_sink);
    KU_CHECK_CONTIGUOUS(topk_length);
    KU_CHECK_LAST_DIM_CONTIGUOUS(extra_kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(extra_indices);
    KU_CHECK_CONTIGUOUS(extra_topk_length);
    KU_CHECK_CONTIGUOUS(token_positions);
    KU_CHECK_CONTIGUOUS(cos_sin_cache);

    // The formats of `kv` and `extra_kv` (V4 / V4.1 / V4.1 fp4, see KVCacheFormat), detected by bytes_per_token
    ModelType model_type = detect_kv_cache_format_for_headdim_512(kv.size(3));
    ModelType extra_model_type = have_extra_kvcache ? detect_kv_cache_format_for_headdim_512(extra_kv->size(3)) : model_type;
    STD_TORCH_CHECK(model_type != ModelType::V41_FP4, "The fp4 KV cache is only supported as extra_kv");
    STD_TORCH_CHECK(is_valid_kv_format_pair(model_type, extra_model_type), "extra_kv must have the format of kv, or the V4.1 fp4 format when kv has the V4.1 format, got ",
        get_dynamic_enum_name(model_type), " and ", get_dynamic_enum_name(extra_model_type));
    KU_CHECK_SHAPE(kv, num_blocks, page_block_size, h_kv, kv_cache_bytes_per_token(model_type));
    KU_CHECK_SHAPE(extra_kv, extra_num_blocks, extra_page_block_size, h_kv, kv_cache_bytes_per_token(extra_model_type));
    STD_TORCH_CHECK(kv.stride(1) == kv_cache_bytes_per_token(model_type), "The whole block must be contiguous for the paged KV cache");
    if (have_extra_kvcache) {
        STD_TORCH_CHECK(extra_kv->stride(1) == kv_cache_bytes_per_token(extra_model_type), "The whole block must be contiguous for the paged extra KV cache");
    }

    // Check shape
    KU_CHECK_SHAPE(q, s_q, h_q, d_qk);
    KU_CHECK_SHAPE(indices, s_q, topk);
    KU_CHECK_SHAPE(attn_sink, h_q);
    KU_CHECK_SHAPE(topk_length, s_q);
    KU_CHECK_SHAPE(extra_indices, s_q, extra_topk);
    KU_CHECK_SHAPE(extra_topk_length, s_q);
    KU_CHECK_SHAPE(token_positions, s_q);
    KU_CHECK_SHAPE(cos_sin_cache, cos_sin_cache.size(0), rope_dim);

    if (head_major) {
        STD_TORCH_CHECK(h_q == 64 && n_wv_group == 8 && !enable_q_norm && rope_dim == 64,
            "Head-major SM90 decode requires 64 heads, 8 output groups, 64 RoPE channels and no Q norm");
        STD_TORCH_CHECK((model_type == ModelType::V4 && extra_model_type == ModelType::V4) ||
            (model_type == ModelType::V41 && (!have_extra_kvcache || extra_model_type == ModelType::V41_FP4)),
            "SM90 expects 584/584 or 528/288 byte paged KV");
        STD_TORCH_CHECK(have_extra_kvcache || !extra_topk_length.has_value(),
            "extra_topk_length requires extra_kv");
        STD_TORCH_CHECK(cos_sin_cache.size(0) > 0);
        KU_CHECK_CONTIGUOUS(q);
        STD_TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0, "Q must be 16-byte aligned");
        auto check_cache = [](const Tensor& cache, const Tensor& slots) {
            STD_TORCH_CHECK(cache.size(0) > 0 && cache.size(1) > 0 &&
                cache.stride(0) >= cache.size(1) * cache.size(3) && cache.stride(0) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0, "Invalid SM90 paged KV alignment or extent");
            STD_TORCH_CHECK(slots.size(1) > 0 && slots.size(1) % 64 == 0 && slots.stride(0) % 2 == 0 &&
                reinterpret_cast<uintptr_t>(slots.data_ptr()) % 8 == 0, "SM90 index rows must be 8-byte aligned and padded to 64");
        };
        check_cache(kv, indices);
        if (have_extra_kvcache) check_cache(*extra_kv, *extra_indices);
        auto on_query_device = [&](const std::optional<Tensor>& tensor) {
            return !tensor || tensor->get_device_index() == q.get_device_index();
        };
        STD_TORCH_CHECK(on_query_device(kv) && on_query_device(indices) && on_query_device(attn_sink) &&
            on_query_device(topk_length) && on_query_device(extra_kv) && on_query_device(extra_indices) &&
            on_query_device(extra_topk_length) && on_query_device(token_positions) && on_query_device(cos_sin_cache) &&
            on_query_device(out_fp8_) && on_query_device(out_sf_), "All tensors must be on the same GPU as Q");
    }

    auto [out_fp8, out_sf] = resolve_fp8_outputs(out_fp8_, out_sf_, q, s_q, n_wv_group,
        wv_group_size, d_v, num_per_channels, head_major ? ScalarType::Float : ScalarType::Int);
    STD_TORCH_CHECK(num_splits == 0 || (head_major && model_type == ModelType::V41),
        "Explicit split selection requires SM90 compact KV");
    Tensor lse = torch::stable::new_empty(q, {s_q, h_q}, ScalarType::Float);
    KU_CHECK_CONTIGUOUS(lse);

    SparseAttnDecodeParams base_params = {
        1 /* b */, s_q, h_q, h_kv, d_qk, d_v,
        sm_scale, sm_scale * LOG_2_E,
        num_blocks, page_block_size, topk,
        model_type, extra_model_type,

        (bf16*)q.data_ptr(),
        (bf16*)kv.data_ptr(),
        (int*)indices.data_ptr(),
        ku::get_optional_tensor_ptr<int>(topk_length),
        ku::get_optional_tensor_ptr<float>(attn_sink),
        (float*)lse.data_ptr(),
        nullptr,    // `out` (bf16) is unused; the FP8 output goes to `out_fp8` + `out_sf`

        extra_num_blocks, extra_page_block_size, extra_topk,
        ku::get_optional_tensor_ptr<bf16>(extra_kv),
        ku::get_optional_tensor_ptr<int>(extra_indices),
        ku::get_optional_tensor_ptr<int>(extra_topk_length),

        0, int64_stride_to_int(q.stride(0)), int64_stride_to_int(q.stride(1)),  // stride_q_b is unused since b == 1
        int64_stride_to_int(kv.stride(0)), int64_stride_to_int(kv.stride(1)),
        0, int64_stride_to_int(indices.stride(0)),      // stride_indices_b is unused since b == 1
        0, int64_stride_to_int(lse.stride(0)),          // stride_lse_b is unused since b == 1
        0, 0, 0,    // stride_o_b, stride_o_s_q, stride_o_h_q: unused since `out` is unused

        have_extra_kvcache ? int64_stride_to_int(extra_kv->stride(0)) : 0,
        have_extra_kvcache ? int64_stride_to_int(extra_kv->stride(1)) : 0,
        0,                                              // stride_extra_indices_b is unused since b == 1
        have_extra_kvcache ? int64_stride_to_int(extra_indices->stride(0)) : 0,

        arch.num_sms,
        get_current_cuda_stream(q),

        false,      // enable_split_kv: split-KV is not supported by this kernel
        // The remaining split-KV related fields are zero-initialized
    };

    if (head_major) {
        // The Hopper sparse mainloop addresses one query per batch row.
        base_params.b = s_q;
        base_params.s_q = 1;
        base_params.stride_q_b = base_params.stride_q_s_q;
        base_params.stride_indices_b = base_params.stride_indices_s_q;
        base_params.stride_extra_indices_b = base_params.stride_extra_indices_s_q;
        base_params.stride_lse_b = base_params.stride_lse_s_q;
        if (model_type == ModelType::V41) {
            const int64_t ntiles = (int64_t(topk) + extra_topk) / 64;
            STD_TORCH_CHECK(num_splits >= 0 && num_splits <= 10 && num_splits <= ntiles,
                "Invalid compact split count");
            STD_TORCH_CHECK(kv.scalar_type() == ScalarType::Byte &&
                (!extra_kv || extra_kv->scalar_type() == ScalarType::Byte),
                "Compact KV pools must use uint8 storage");
            STD_TORCH_CHECK(indices.stride(0) >= topk &&
                (!extra_indices || extra_indices->stride(0) >= extra_topk),
                "Overlapping compact index rows");
            const int splits = num_splits ? int(num_splits) :
                legacy::sm90::decode::sparse::choose_h64_compact_splits(s_q, have_extra_kvcache, ntiles, arch.num_sms);
            STD_TORCH_CHECK(s_q <= 65535 / splits, "Too many SM90 compact partitions");
            H64CompactDecodeParams compact{base_params};
            compact.h64_pos = static_cast<const int64_t*>(token_positions.data_ptr());
            compact.h64_rope = static_cast<const float*>(cos_sin_cache.data_ptr());
            compact.h64_rope_rows = int64_stride_to_int(cos_sin_cache.size(0));
            compact.h64_forward = compact.h64_inverse = true;
            compact.h64_fp8_out = static_cast<uint8_t*>(out_fp8.data_ptr());
            compact.h64_sf = static_cast<float*>(out_sf.data_ptr());
            compact.h64_sf_group = int64_stride_to_int(out_sf.stride(1));
            compact.h64_sf_block = int64_stride_to_int(out_sf.stride(2));
            compact.h64_splits = splits;
            compact.num_sm_parts = s_q * splits;
            compact.enable_split_kv = splits > 1;
            Tensor partial, stats;
            if (compact.enable_split_kv) {
                partial = torch::stable::new_empty(q, {compact.num_sm_parts, 64, 512}, ScalarType::Float);
                stats = torch::stable::new_empty(q, {compact.num_sm_parts, 64}, ScalarType::Float);
                compact.o_accum = partial.mutable_data_ptr<float>();
                compact.lse_accum = stats.mutable_data_ptr<float>();
                compact.stride_o_accum_split = compact.stride_o_accum_s_q = 64 * 512;
                compact.stride_o_accum_h_q = 512;
                compact.stride_lse_accum_split = compact.stride_lse_accum_s_q = 64;
            }
            legacy::sm90::decode::sparse::run_h64_compact_decode(compact);
            return {out_fp8, out_sf, lse};
        }
        legacy::sm90::decode::sparse::run_fused_decode(base_params, {
            static_cast<const int64_t*>(token_positions.data_ptr()), static_cast<const float*>(cos_sin_cache.data_ptr()),
            static_cast<uint8_t*>(out_fp8.data_ptr()), static_cast<float*>(out_sf.data_ptr()),
            int64_stride_to_int(out_sf.stride(1)), int64_stride_to_int(out_sf.stride(2))
        });
        return {out_fp8, out_sf, lse};
    }

    DecodeParams params = {
        base_params,

        enable_q_norm,
        rms_norm_eps,
        (int64_t*)token_positions.data_ptr(),
        is_rope_neox_style,
        rope_dim,
        (float*)cos_sin_cache.data_ptr(),

        n_wv_group,
        wv_group_size,
        num_per_channels,
        use_tma_aligned_col_major_sf,
        round_sf,
        use_packed_ue8m0,

        (fp8_e4m3*)out_fp8.data_ptr(),
        (uint32_t*)out_sf.data_ptr(),
        (uint32_t)int64_stride_to_int(out_sf.stride(1)),
        (uint32_t)int64_stride_to_int(out_sf.stride(2))
    };

    DISPATCH_NUM_HEADS(h_q, H_Q, ([&]() {
        DISPATCH_BOOLEAN_FLAG(enable_q_norm, ENABLE_Q_NORM, ([&]() {
            if (extra_model_type == ModelType::V41_FP4) {
                sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::core_attn::run_fused_norm_rope_attn_rope_cast_fwd_kernel<Config{SparseAttnFwdMode::Decode, ModelType::V41, ModelType::V41_FP4, H_Q, ENABLE_Q_NORM}>(params);
            } else if (model_type == ModelType::V4) {
                legacy::sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::core_attn::run_fused_norm_rope_attn_rope_cast_fwd_kernel<LegacyConfig{SparseAttnFwdMode::Decode, ModelType::V4, ModelType::V4, H_Q, ENABLE_Q_NORM}>(params);
            } else if (model_type == ModelType::V41) {
                sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::core_attn::run_fused_norm_rope_attn_rope_cast_fwd_kernel<Config{SparseAttnFwdMode::Decode, ModelType::V41, ModelType::V41, H_Q, ENABLE_Q_NORM}>(params);
            } else {
                STD_TORCH_CHECK(false, "Unsupported model_type: ", get_dynamic_enum_name(model_type));
            }
        }));
    }));

    return {out_fp8, out_sf, lse};
}


std::vector<Tensor> permute_q_b_proj(
    const Tensor &q_b_proj,
    const Tensor &scale_factors,
    int64_t h_q,
    int64_t d_q
) {
    KU_CHECK_NDIM(q_b_proj, 2);
    KU_CHECK_NDIM(scale_factors, 2);

    int h_q_d_q = h_q * d_q;
    int q_lora_rank = q_b_proj.size(1);

    int gran = q_lora_rank / (4 * scale_factors.size(1));
    STD_TORCH_CHECK(gran == 32 || gran == 128, "gran must be 32 or 128, got ", gran);
    STD_TORCH_CHECK(q_lora_rank % (gran * 4) == 0, "q_lora_rank must be divisible by gran * 4");

    KU_CHECK_DEVICE(q_b_proj);
    KU_CHECK_DEVICE(scale_factors);

    KU_CHECK_DTYPE(q_b_proj, ScalarType::Float8_e4m3fn);
    KU_CHECK_DTYPE(scale_factors, ScalarType::Int);

    KU_CHECK_SHAPE(q_b_proj, h_q_d_q, q_lora_rank);
    KU_CHECK_SHAPE(scale_factors, h_q_d_q, q_lora_rank / gran / 4);

    KU_CHECK_LAST_DIM_CONTIGUOUS(q_b_proj);
    STD_TORCH_CHECK(scale_factors.stride(0) == 1, "scale_factors must be contiguous on the first dimension");

    torch::stable::accelerator::DeviceGuard device_guard(q_b_proj.get_device_index());

    Tensor q_b_proj_permuted = torch::stable::empty_like(q_b_proj);
    Tensor scale_factors_permuted = allocate_scale_factor(h_q_d_q, q_lora_rank, gran, q_b_proj);
    KU_CHECK_CONTIGUOUS(q_b_proj_permuted);

    sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::permute_q_b_proj::Params params = {
        (uint32_t)h_q,
        (uint32_t)d_q,
        (uint32_t)q_lora_rank,
        (uint32_t)gran,

        (fp8_e4m3*)q_b_proj.data_ptr(),
        (uint64_t)q_b_proj.stride(0),
        (int32_t*)scale_factors.data_ptr(),
        (uint64_t)scale_factors.stride(1),

        (fp8_e4m3*)q_b_proj_permuted.data_ptr(),
        (uint64_t)q_b_proj_permuted.stride(0),
        (int32_t*)scale_factors_permuted.data_ptr(),
        (uint64_t)scale_factors_permuted.stride(1),
        
        get_current_cuda_stream(q_b_proj),
    };

    sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::permute_q_b_proj::run_permute_q_b_proj_kernel(params);

    return {q_b_proj_permuted, scale_factors_permuted};
}


std::vector<Tensor> permute_wv_proj(
    const Tensor &wv_proj,
    const Tensor &scale_factors,
    int64_t wv_group_size,
    int64_t d_o
) {
    KU_CHECK_NDIM(wv_proj, 3);
    KU_CHECK_NDIM(scale_factors, 3);

    KU_CHECK_DEVICE(wv_proj);
    KU_CHECK_DEVICE(scale_factors);
    
    KU_CHECK_DTYPE(wv_proj, ScalarType::Float8_e4m3fn);
    KU_CHECK_DTYPE(scale_factors, ScalarType::Int);
    
    int n_wv_group = wv_proj.size(0);
    int d_proj_out = wv_proj.size(1);
    KU_CHECK_SHAPE(wv_proj, n_wv_group, d_proj_out, wv_group_size * d_o);

    int input_gran = wv_group_size * d_o / (4 * scale_factors.size(2));
    int output_gran = 32;   // Fixed to 32, otherwise permution between chunk (which has 32 elements) will be impossible
    STD_TORCH_CHECK(input_gran == 32, "input scale granularity must be 32, got ", input_gran);
    STD_TORCH_CHECK((wv_group_size * d_o) % (input_gran * 4) == 0, "q_lora_rank must be divisible by gran * 4");
    KU_CHECK_SHAPE(scale_factors, n_wv_group, d_proj_out, (wv_group_size * d_o) / input_gran / 4);

    KU_CHECK_LAST_DIM_CONTIGUOUS(wv_proj);
    STD_TORCH_CHECK(scale_factors.stride(1) == 1, "scale_factors must be contiguous on the second dimension");

    torch::stable::accelerator::DeviceGuard device_guard(wv_proj.get_device_index());

    Tensor wv_proj_permuted = torch::stable::empty_like(wv_proj);
    Tensor scale_factors_permuted = allocate_scale_factor(d_proj_out, wv_group_size * d_o, output_gran, wv_proj, n_wv_group);
    KU_CHECK_CONTIGUOUS(wv_proj_permuted);

    sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::permute_wv_proj::Params params = {
        (uint32_t)d_o,
        (uint32_t)input_gran,
        (uint32_t)wv_group_size,
        (uint32_t)n_wv_group,
        (uint32_t)d_proj_out,

        (fp8_e4m3*)wv_proj.data_ptr(),
        (uint64_t)wv_proj.stride(0),
        (uint64_t)wv_proj.stride(1),
        (int32_t*)scale_factors.data_ptr(),
        (uint64_t)scale_factors.stride(0),
        (uint64_t)scale_factors.stride(2),

        (fp8_e4m3*)wv_proj_permuted.data_ptr(),
        (uint64_t)wv_proj_permuted.stride(0),
        (uint64_t)wv_proj_permuted.stride(1),
        (int32_t*)scale_factors_permuted.data_ptr(),
        (uint64_t)scale_factors_permuted.stride(0),
        (uint64_t)scale_factors_permuted.stride(2),
        
        get_current_cuda_stream(wv_proj),
    };

    sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::permute_wv_proj::run_permute_wv_proj_kernel(params);

    return {wv_proj_permuted, scale_factors_permuted};
}
