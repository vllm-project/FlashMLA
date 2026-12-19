#include "common.h"

#include "params.h"

#include "cuda_kernels/sm100/prefill/sparse/fwd/head64/phase1.h"
#include "cuda_kernels/sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.h"

#include "cuda_kernels/legacy/sm90/prefill/sparse/phase1.h"
#include "cuda_kernels/legacy/sm100/prefill/sparse/fwd/head128/phase1.h"
#include "cuda_kernels/legacy/sm100/prefill/sparse/fwd/head64/phase1.h"

#include "cuda_kernels/sm100/prefill/sparse/mqa/combine.h"
#include "cuda_kernels/sm100/prefill/sparse/mqa/head128_bf16/phase1.h"
#include "cuda_kernels/sm100/prefill/sparse/mqa/head64_bf16/phase1.h"
#include "cuda_kernels/sm100/prefill/sparse/mqa/head64_fp8/gather.h"
#include "cuda_kernels/sm100/prefill/sparse/mqa/head64_fp8/phase1.h"

enum class FwdFeatures : int {
    SMALL_HEADS,
    HEAD_64,
    HEAD_128,

    HEAD_DIM_576,
    HEAD_DIM_512,

    ATTN_SINK,
    TOPK_LENGTH
};

class FwdImplBase : public ImplBase<
    SparseAttnFwdParams,
    FwdFeatures
> {};

class Fwd_Sm90_Impl : public FwdImplBase {
    DECLARE_SUPPORTED_FEATURES(
        FwdFeatures::SMALL_HEADS,
        FwdFeatures::HEAD_64,
        FwdFeatures::HEAD_128,
        FwdFeatures::HEAD_DIM_512,
        FwdFeatures::HEAD_DIM_576,
        FwdFeatures::ATTN_SINK,
        FwdFeatures::TOPK_LENGTH
    )

protected:
    void run_(const SparseAttnFwdParams &params, const std::vector<FeatureT> &required_features) override {
        DISPATCH_HEAD_DIM(params.d_qk, HEAD_DIM_QK, [&]() {
            DISPATCH_BOOLEAN_FLAG(params.topk_length != nullptr, HAVE_TOPK_LENGTH, [&]() {
                legacy::sm90::prefill::sparse_fwd::run_fwd_phase1_kernel<HEAD_DIM_QK, HAVE_TOPK_LENGTH>(params);
            });
        });
    }
};

// =============================================================================
// d_qk = 512 (DeepSeek V4 / V4.1). The KV of a prefill is bf16, so these kernels
// do not depend on the quantized KV cache format and serve both models.
// =============================================================================

class Fwd_Sm100_Head64_Impl : public FwdImplBase {
    DECLARE_SUPPORTED_FEATURES(
        FwdFeatures::HEAD_64,
        FwdFeatures::HEAD_DIM_512,
        FwdFeatures::ATTN_SINK,
        FwdFeatures::TOPK_LENGTH
    )

protected:
    void run_(const SparseAttnFwdParams &params, const std::vector<FeatureT> &required_features) override {
        STD_TORCH_CHECK(params.h_q == 64, "Unsupported h_q: ", params.h_q);
        sm100::prefill::sparse_fwd::head64::run_sparse_fwd_phase1_kernel(params);
    }
};

// The only head-128 kernel for d_qk = 512, whatever the topk: upstream removed the regular
// head-128 prefill kernel, which used to take topk > 1280, in favour of this one.
class Fwd_Sm100_Head128_Small_TopK_Impl : public FwdImplBase {
    DECLARE_SUPPORTED_FEATURES(
        FwdFeatures::HEAD_128,
        FwdFeatures::HEAD_DIM_512,
        FwdFeatures::ATTN_SINK,
        FwdFeatures::TOPK_LENGTH
    )

protected:
    void run_(const SparseAttnFwdParams &params, const std::vector<FeatureT> &required_features) override {
        sm100::prefill::sparse_fwd_for_small_topk::head128::run_sparse_fwd_for_small_topk_phase1_kernel<SparseAttnFwdMode::Prefill, ModelType::V41, ModelType::V41>(params);
    }
};

// =============================================================================
// d_qk = 576 (DeepSeek V3.2). Upstream dropped this head dimension in the
// 2026.09.30 release, so these dispatch to the kernels kept under legacy/.
// =============================================================================

class Fwd_Sm100_Head64_HeadDim576_Impl : public FwdImplBase {
    DECLARE_SUPPORTED_FEATURES(
        FwdFeatures::HEAD_64,
        FwdFeatures::HEAD_DIM_576,
        FwdFeatures::ATTN_SINK,
        FwdFeatures::TOPK_LENGTH
    )

protected:
    void run_(const SparseAttnFwdParams &params, const std::vector<FeatureT> &required_features) override {
        STD_TORCH_CHECK(params.h_q == 64, "Unsupported h_q: ", params.h_q);
        legacy::sm100::prefill::sparse_fwd::head64::run_sparse_fwd_phase1_kernel<SparseAttnFwdMode::Prefill, 576>(params);
    }
};

class Fwd_Sm100_Head128_HeadDim576_Impl : public FwdImplBase {
    DECLARE_SUPPORTED_FEATURES(
        FwdFeatures::HEAD_128,
        FwdFeatures::HEAD_DIM_576,
        FwdFeatures::ATTN_SINK,
        FwdFeatures::TOPK_LENGTH
    )

protected:
    void run_(const SparseAttnFwdParams &params, const std::vector<FeatureT> &required_features) override {
        legacy::sm100::prefill::sparse_fwd::head128::run_sparse_fwd_phase1_kernel<576>(params);
    }
};

std::vector<Tensor> sparse_attn_prefill_interface(
    const Tensor &q,
    const Tensor &kv,
    const Tensor &indices,
    double sm_scale,
    int64_t d_v,
    const std::optional<Tensor> &attn_sink,
    const std::optional<Tensor> &topk_length,
    const std::optional<Tensor> &out_
) {
    using bf16 = cutlass::bfloat16_t;

    Arch arch = Arch();
    bool is_sm90a = arch.is_sm90a();
    bool is_sm100f = arch.is_sm100f();
    STD_TORCH_CHECK(is_sm90a || is_sm100f, "Sparse Attention Forward Kernel is only supported on SM90a and SM100f architectures.");

    KU_CHECK_NDIM(q, 3);
    KU_CHECK_NDIM(kv, 3);
    KU_CHECK_NDIM(indices, 3);
    KU_CHECK_NDIM(attn_sink, 1);
    KU_CHECK_NDIM(topk_length, 1);

    int s_q = q.size(0);
    int s_kv = kv.size(0);
    int h_q = q.size(1);
    int h_kv = kv.size(1);
    int d_qk = q.size(2);
    int topk = indices.size(2);
    bool have_topk_length = topk_length.has_value();
    const bool small_heads = is_sm90a && is_sm90_small_heads_h_q(h_q);
    STD_TORCH_CHECK(small_heads || h_q == 64 || h_q == 128,
                    "Unsupported h_q: ", h_q,
                    ". SM90a supports 8, 16, 32, 64 and 128 heads; SM100f supports 64 and 128.");
    STD_TORCH_CHECK(h_kv == 1, "Sparse prefill requires h_kv == 1, got ", h_kv);

    STD_TORCH_CHECK(d_qk == 576 || d_qk == 512, "Invalid d_qk: ", d_qk);
    STD_TORCH_CHECK(d_v == 512, "Invalid d_v", d_v);
    if (is_sm100f && d_qk == 512) {
        // The current (non-legacy) SM100 kernels walk the topk axis in B_TOPK-sized blocks and skip
        // the bound check on `indices`
        STD_TORCH_CHECK(topk % 64 == 0, "topk must be a multiple of 64, got ", topk);
    }

    KU_CHECK_DEVICE(q);
    KU_CHECK_DEVICE(kv);
    KU_CHECK_DEVICE(indices);
    KU_CHECK_DEVICE(attn_sink);
    KU_CHECK_DEVICE(topk_length);

    KU_CHECK_DTYPE(q, ScalarType::BFloat16);
    KU_CHECK_DTYPE(kv, ScalarType::BFloat16);
    KU_CHECK_DTYPE(indices, ScalarType::Int);
    KU_CHECK_DTYPE(attn_sink, ScalarType::Float);
    KU_CHECK_DTYPE(topk_length, ScalarType::Int);

    KU_CHECK_SHAPE(q, s_q, h_q, d_qk);
    KU_CHECK_SHAPE(kv, s_kv, h_kv, d_qk);
    KU_CHECK_SHAPE(indices, s_q, h_kv, topk);
    KU_CHECK_SHAPE(attn_sink, h_q);
    KU_CHECK_SHAPE(topk_length, s_q);

    KU_CHECK_LAST_DIM_CONTIGUOUS(q);
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(indices);
    KU_CHECK_LAST_DIM_CONTIGUOUS(attn_sink);
    KU_CHECK_LAST_DIM_CONTIGUOUS(topk_length);

    // Allocate results and buffers
    torch::stable::accelerator::DeviceGuard device_guard(q.get_device_index());

    Tensor out;
    if (out_.has_value()) {
        out = out_.value();
        KU_CHECK_DTYPE(out, ScalarType::BFloat16);
        KU_CHECK_SHAPE(out, s_q, h_q, d_v);
        KU_CHECK_LAST_DIM_CONTIGUOUS(out);
        KU_CHECK_DEVICE(out);
    } else {
        out = torch::stable::new_empty(q, {s_q, h_q, d_v});
    }
    Tensor lse = torch::stable::new_empty(q, {s_q, h_q}, ScalarType::Float);
    Tensor max_logits = torch::stable::new_empty(q, {s_q, h_q}, ScalarType::Float);
    if (small_heads) {
        STD_TORCH_CHECK(out.stride(1) >= d_v &&
                        out.stride(0) >= (h_q - 1) * out.stride(1) + d_v,
                        "out must not have overlapping rows");
    } else {
        KU_CHECK_CONTIGUOUS(out);
    }
    KU_CHECK_CONTIGUOUS(lse);
    KU_CHECK_CONTIGUOUS(max_logits);

    SparseAttnFwdParams params = {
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

        (bf16*)out.data_ptr(),
        (float*)max_logits.data_ptr(),
        (float*)lse.data_ptr(),

        int64_stride_to_int(out.stride(0)), int64_stride_to_int(out.stride(1)),

        SparseAttnFwdMode::Prefill,
        arch.num_sms,
        get_current_cuda_stream(q)
    };

    Tensor partial_state;
    legacy::sm90::prefill::sparse_fwd::EtapSplitParams etap_params{params};
    if (is_sm90a) {
        const bool allow_auto = std::strcmp(arch.device_prop->name, "NVIDIA H20") == 0 ||
                                std::strcmp(arch.device_prop->name, "NVIDIA H100 80GB HBM3") == 0;
        etap_params.etap_splits = legacy::sm90::prefill::sparse_fwd::get_etap_splits(params, allow_auto);
    }
    if (etap_params.etap_splits > 1) {
        const int64_t states = s_q * etap_params.etap_splits * h_q;
        partial_state = torch::stable::new_empty(q, {states * (d_v + 2)}, ScalarType::Float);
        etap_params.etap_out_accum = static_cast<float*>(partial_state.data_ptr());
        etap_params.etap_lse_accum = etap_params.etap_out_accum + states * d_v;
        etap_params.etap_max_accum = etap_params.etap_lse_accum + states;
    }

    std::vector<FwdFeatures> required_features;
    if (small_heads) {
        required_features.push_back(FwdFeatures::SMALL_HEADS);
    } else if (h_q == 64) {
        required_features.push_back(FwdFeatures::HEAD_64);
    } else if (h_q == 128) {
        required_features.push_back(FwdFeatures::HEAD_128);
    } else {
        STD_TORCH_CHECK(false, "Unsupported h_q: ", h_q);
    }
    if (d_qk == 576) {
        required_features.push_back(FwdFeatures::HEAD_DIM_576);
    } else if (d_qk == 512) {
        required_features.push_back(FwdFeatures::HEAD_DIM_512);
    } else {
        STD_TORCH_CHECK(false, "Unsupported d_qk: ", d_qk);
    }
    if (attn_sink.has_value()) {
        required_features.push_back(FwdFeatures::ATTN_SINK);
    }
    if (have_topk_length) {
        required_features.push_back(FwdFeatures::TOPK_LENGTH);
    }

    if (is_sm90a) {
        if (etap_params.etap_splits > 1) {
            DISPATCH_HEAD_DIM(d_qk, HEAD_DIM_QK, [&]() {
                DISPATCH_BOOLEAN_FLAG(have_topk_length, HAVE_TOPK_LENGTH, [&]() {
                    legacy::sm90::prefill::sparse_fwd::run_etap_split_kernel<HEAD_DIM_QK, HAVE_TOPK_LENGTH>(etap_params);
                });
            });
        } else {
            Fwd_Sm90_Impl fwd_impl;
            fwd_impl.run(params, required_features);
        }
    } else if (is_sm100f) {
        if (h_q == 64) {
            if (d_qk == 576) {
                Fwd_Sm100_Head64_HeadDim576_Impl fwd_impl;
                fwd_impl.run(params, required_features);
            } else {
                Fwd_Sm100_Head64_Impl fwd_impl;
                fwd_impl.run(params, required_features);
            }
        } else if (h_q == 128) {
            if (d_qk == 576) {
                // The small-topk kernel is only instantiated for d_qk = 512
                Fwd_Sm100_Head128_HeadDim576_Impl fwd_impl;
                fwd_impl.run(params, required_features);
            } else {
                Fwd_Sm100_Head128_Small_TopK_Impl fwd_impl;
                fwd_impl.run(params, required_features);
            }
        } else {
            STD_TORCH_CHECK(false, "Unsupported h_q: ", h_q);
        }
    } else {
        STD_TORCH_CHECK(false, "Unsupported architecture");
    }

    return {out, max_logits, lse};
}

// Sparse MQA: kv rows hold [K (256) | V (256)], scores use K and the output V.
// bf16 rows (kv of dtype bfloat16, 512 wide): h_q <= 64 runs the head64 kernel
// and h_q > 64 the head128 one, both padding the heads internally. FP8 rows (kv
// of dtype uint8, 528 bytes: [K e4m3 | V e4m3 | 4 fp32 power-of-two scales, one
// per 128 values]) run the head64_fp8 kernel, as two head blocks above 64
// heads. num_splits <= 0 picks the number of top-k splits.
std::vector<Tensor> sparse_mqa_prefill_interface(
    const Tensor &q,
    const Tensor &kv,
    const Tensor &indices,
    double sm_scale,
    const std::optional<Tensor> &attn_sink,
    const std::optional<Tensor> &topk_length,
    const std::optional<Tensor> &out_,
    int64_t num_splits
) {
    using bf16 = cutlass::bfloat16_t;
    constexpr int D = 256;

    Arch arch = Arch();
    STD_TORCH_CHECK(arch.is_sm100f(),
                    "Sparse MQA prefill is only supported on SM100f");

    KU_CHECK_NDIM(q, 3);
    KU_CHECK_NDIM(kv, 3);
    KU_CHECK_NDIM(indices, 3);
    KU_CHECK_NDIM(attn_sink, 1);
    KU_CHECK_NDIM(topk_length, 1);

    int s_q = q.size(0);
    int s_kv = kv.size(0);
    int h_q = q.size(1);
    int topk = indices.size(2);
    STD_TORCH_CHECK(h_q >= 1 && h_q <= 128,
                    "Sparse MQA prefill needs 1 to 128 query heads, got ", h_q);
    STD_TORCH_CHECK(topk > 0 && topk % 128 == 0,
                    "Sparse MQA prefill needs topk to be a positive multiple "
                    "of 128, got ", topk);

    KU_CHECK_DEVICE(q);
    KU_CHECK_DEVICE(kv);
    KU_CHECK_DEVICE(indices);
    KU_CHECK_DEVICE(attn_sink);
    KU_CHECK_DEVICE(topk_length);

    // FP8 rows: [K e4m3 (256) | V e4m3 (256) | 4 fp32 scales]
    constexpr int FP8_ROW_BYTES = 2 * D + 4 * sizeof(float);
    bool is_fp8 = kv.scalar_type() == ScalarType::Byte;

    KU_CHECK_DTYPE(q, ScalarType::BFloat16);
    STD_TORCH_CHECK(
        is_fp8 || kv.scalar_type() == ScalarType::BFloat16,
        "Sparse MQA prefill needs kv of dtype bfloat16 or uint8 (FP8 rows)");
    KU_CHECK_DTYPE(indices, ScalarType::Int);
    KU_CHECK_DTYPE(attn_sink, ScalarType::Float);
    KU_CHECK_DTYPE(topk_length, ScalarType::Int);

    KU_CHECK_SHAPE(q, s_q, h_q, D);
    KU_CHECK_SHAPE(kv, s_kv, 1, is_fp8 ? FP8_ROW_BYTES : 2 * D);
    KU_CHECK_SHAPE(indices, s_q, 1, topk);
    KU_CHECK_SHAPE(attn_sink, h_q);
    KU_CHECK_SHAPE(topk_length, s_q);

    KU_CHECK_LAST_DIM_CONTIGUOUS(q);
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(indices);
    KU_CHECK_LAST_DIM_CONTIGUOUS(attn_sink);
    KU_CHECK_LAST_DIM_CONTIGUOUS(topk_length);

    torch::stable::accelerator::DeviceGuard device_guard(q.get_device_index());

    Tensor out;
    if (out_.has_value()) {
        out = out_.value();
        KU_CHECK_DTYPE(out, ScalarType::BFloat16);
        KU_CHECK_SHAPE(out, s_q, h_q, D);
        KU_CHECK_DEVICE(out);
    } else {
        out = torch::stable::new_empty(q, {s_q, h_q, D});
    }
    Tensor lse = torch::stable::new_empty(q, {s_q, h_q}, ScalarType::Float);
    Tensor max_logits = torch::stable::new_empty(q, {s_q, h_q}, ScalarType::Float);
    KU_CHECK_CONTIGUOUS(out);

    // Split the top-k list of each query when the queries alone leave SMs idle,
    // keeping at least 256 indices per split.
    bool is_head64 = is_fp8 || h_q <= 64;
    int b_topk = is_head64 ? 64 : 128;
    int min_split_blocks = is_head64 ? 2 : 1;  // The kernels' minimum
    int total_blocks = topk / b_topk;
    if (num_splits <= 0) {
        // The head128 kernel's two-CTA clusters gain less from splitting: at 32
        // queries, 2 splits (128 CTAs) are slower than none on B200
        int num_ctas = s_q * (is_fp8 ? (h_q + 63) / 64 : (is_head64 ? 1 : 4));
        num_splits = std::clamp(arch.num_sms / std::max(num_ctas, 1), 1,
                                std::max(topk / 256, 1));
    }
    num_splits = std::min<int64_t>(
        num_splits, sm100::prefill::sparse_mqa::SPARSE_MQA_MAX_SPLITS);
    // Every split gets at least one top-k block
    int split_num_blocks = std::max(
        (total_blocks + (int)num_splits - 1) / (int)num_splits, min_split_blocks);
    num_splits = (total_blocks + split_num_blocks - 1) / split_num_blocks;

    SparseMqaFwdParams params = {
        {
            s_q, s_kv, h_q, 1, D, D, topk,
            (float)sm_scale, (float)sm_scale * LOG_2_E,

            (bf16*)q.data_ptr(),
            (bf16*)kv.data_ptr(),
            (int*)indices.data_ptr(),
            ku::get_optional_tensor_ptr<float>(attn_sink),
            ku::get_optional_tensor_ptr<int>(topk_length),

            int64_stride_to_int(q.stride(0)), int64_stride_to_int(q.stride(1)),
            int64_stride_to_int(kv.stride(0)), int64_stride_to_int(kv.stride(1)),
            int64_stride_to_int(indices.stride(0)), int64_stride_to_int(indices.stride(1)),

            (bf16*)out.data_ptr(),
            (float*)max_logits.data_ptr(),
            (float*)lse.data_ptr(),

            int64_stride_to_int(out.stride(0)), int64_stride_to_int(out.stride(1)),

            SparseAttnFwdMode::Prefill,
            arch.num_sms,
            get_current_cuda_stream(q)
        },
        (int)num_splits,
        split_num_blocks,
        nullptr,
        nullptr,
        nullptr
    };

    Tensor o_accum, lse_accum, max_logits_accum;
    if (num_splits > 1) {
        // Allocated per call (from the caching allocator, so CUDA-graph safe)
        o_accum = torch::stable::new_empty(q, {num_splits, s_q, h_q, D},
                                           ScalarType::Float);
        lse_accum =
            torch::stable::new_empty(q, {num_splits, s_q, h_q}, ScalarType::Float);
        max_logits_accum =
            torch::stable::new_empty(q, {num_splits, s_q, h_q}, ScalarType::Float);
        params.o_accum = (float*)o_accum.data_ptr();
        params.lse_accum = (float*)lse_accum.data_ptr();
        params.max_logits_accum = (float*)max_logits_accum.data_ptr();
    }

    if (is_fp8) {
        sm100::prefill::sparse_mqa::head64_fp8::run_sparse_mqa_fp8_fwd_kernel(
            params);
    } else if (is_head64) {
        sm100::prefill::sparse_mqa::head64_bf16::run_sparse_fwd_phase1_kernel<
            SparseAttnFwdMode::Prefill, D, D>(params);
    } else {
        sm100::prefill::sparse_mqa::head128_bf16::run_sparse_fwd_phase1_kernel<
            D, D>(params);
    }
    if (num_splits > 1) {
        sm100::prefill::sparse_mqa::combine_sparse_mqa_splits(params);
    }

    return {out, max_logits, lse};
}

// Dequantizes FP8 sparse MQA rows to bf16: out[i] = kv[rows[i]] as [K | V]
// bf16, zeros for rows[i] outside [0, s_kv)
void sparse_mqa_fp8_gather_bf16_interface(
    const Tensor &kv,
    const Tensor &rows,
    Tensor out
) {
    constexpr int FP8_ROW_BYTES = 528, D = 512;
    KU_CHECK_DEVICE(kv);
    KU_CHECK_DEVICE(rows);
    KU_CHECK_DEVICE(out);
    KU_CHECK_NDIM(kv, 3);
    KU_CHECK_NDIM(rows, 1);
    KU_CHECK_NDIM(out, 3);
    KU_CHECK_DTYPE(kv, ScalarType::Byte);
    KU_CHECK_DTYPE(rows, ScalarType::Int);
    KU_CHECK_DTYPE(out, ScalarType::BFloat16);
    int s_kv = kv.size(0);
    int num_rows = rows.size(0);
    KU_CHECK_SHAPE(kv, s_kv, 1, FP8_ROW_BYTES);
    KU_CHECK_SHAPE(out, num_rows, 1, D);
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv);
    KU_CHECK_CONTIGUOUS(rows);
    KU_CHECK_LAST_DIM_CONTIGUOUS(out);
    STD_TORCH_CHECK((int64_t)kv.data_ptr() % 16 == 0 && kv.stride(0) % 16 == 0,
                    "kv rows must be 16 B aligned");
    STD_TORCH_CHECK((int64_t)out.data_ptr() % 16 == 0 && out.stride(0) % 8 == 0,
                    "out rows must be 16 B aligned");
    torch::stable::accelerator::DeviceGuard device_guard(kv.get_device_index());
    sm100::prefill::sparse_mqa::head64_fp8::run_gather_mqa_fp8_rows(
        (const uint8_t*)kv.data_ptr(), kv.stride(0), s_kv,
        (const int*)rows.data_ptr(), num_rows, out.data_ptr(), out.stride(0),
        get_current_cuda_stream(kv));
}
