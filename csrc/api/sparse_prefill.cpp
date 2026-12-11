#include "common.h"

#include <cmath>
#include <limits>

#include "params.h"

#include "cuda_kernels/sm100/prefill/sparse/fwd/head64/phase1.h"
#include "cuda_kernels/sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.h"

#include "cuda_kernels/legacy/sm90/prefill/sparse/phase1.h"
#include "cuda_kernels/legacy/sm100/prefill/sparse/fwd/head128/phase1.h"
#include "cuda_kernels/legacy/sm100/prefill/sparse/fwd/head64/phase1.h"

std::tuple<Tensor, Tensor> sparse_prefill_h64_fused_rope(
    const Tensor& q,
    const Tensor& kv,
    const Tensor& indices,
    double sm_scale,
    const Tensor& attn_sink,
    const Tensor& topk_length,
    const Tensor& positions,
    const Tensor& cos_sin,
    const Tensor& out
) {
    using bf16 = cutlass::bfloat16_t;
    KU_CHECK_NDIM(q, 3);
    KU_CHECK_NDIM(kv, 3);
    KU_CHECK_NDIM(indices, 3);
    KU_CHECK_NDIM(cos_sin, 2);
    const int64_t rows = q.size(0), kv_rows = kv.size(0), width = indices.size(2);
    STD_TORCH_CHECK(width == 128 || width == 640, "Expected index width 128 or 640");
    STD_TORCH_CHECK(
        rows <= std::numeric_limits<int>::max() / width &&
        kv_rows > 0 && kv_rows <= std::numeric_limits<int>::max(),
        "Unsupported sparse prefill size"
    );
    STD_TORCH_CHECK(std::isfinite(sm_scale) && sm_scale > 0, "Expected positive finite sm_scale");
    KU_CHECK_SHAPE(q, rows, 64, 512);
    KU_CHECK_SHAPE(kv, kv_rows, 1, 512);
    KU_CHECK_SHAPE(indices, rows, 1, width);
    KU_CHECK_SHAPE(attn_sink, 64);
    KU_CHECK_SHAPE(topk_length, rows);
    KU_CHECK_SHAPE(positions, rows);
    KU_CHECK_SHAPE(cos_sin, cos_sin.size(0), 64);
    KU_CHECK_SHAPE(out, 8, rows, 4096);
    STD_TORCH_CHECK(
        cos_sin.size(0) > 0 && out.stride(2) == 1 && out.stride(1) == 4096 &&
        out.stride(0) >= rows * 4096 && out.stride(0) % 4096 == 0,
        "Expected a grouped BF16 output with full-batch group stride and a nonempty angle table"
    );

    KU_CHECK_DTYPE(q, ScalarType::BFloat16);
    KU_CHECK_DTYPE(kv, ScalarType::BFloat16);
    KU_CHECK_DTYPE(indices, ScalarType::Int);
    KU_CHECK_DTYPE(attn_sink, ScalarType::Float);
    KU_CHECK_DTYPE(topk_length, ScalarType::Int);
    KU_CHECK_DTYPE(positions, ScalarType::Long);
    KU_CHECK_DTYPE(cos_sin, ScalarType::Float);
    KU_CHECK_DTYPE(out, ScalarType::BFloat16);
    KU_CHECK_DEVICE(q);
    const auto device = q.get_device_index();
    STD_TORCH_CHECK(out.is_cuda() && out.get_device_index() == device, "Expected output on the Q device");
    const auto out_begin = reinterpret_cast<uintptr_t>(out.data_ptr());
    const auto out_end = out_begin + (7 * out.stride(0) + rows * 4096) * sizeof(bf16);
    const auto check_input = [&](const Tensor& tensor, int element_bytes) {
        STD_TORCH_CHECK(
            tensor.is_cuda() && tensor.get_device_index() == device && tensor.is_contiguous(),
            "Expected contiguous tensors on the Q device"
        );
        const auto begin = reinterpret_cast<uintptr_t>(tensor.data_ptr());
        const auto end = begin + tensor.numel() * element_bytes;
        STD_TORCH_CHECK(rows == 0 || begin >= out_end || end <= out_begin, "Input overlaps grouped output");
    };
    check_input(q, sizeof(bf16));
    check_input(kv, sizeof(bf16));
    check_input(indices, sizeof(int));
    check_input(attn_sink, sizeof(float));
    check_input(topk_length, sizeof(int));
    check_input(positions, sizeof(int64_t));
    check_input(cos_sin, sizeof(float));
    STD_TORCH_CHECK(
        reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 == 0 && out_begin % 16 == 0,
        "Expected 16-byte alignment for Q, KV and grouped output"
    );

    torch::stable::accelerator::DeviceGuard guard(device);
    const Arch arch;
    STD_TORCH_CHECK(arch.is_sm90a(), "Fused H64 sparse prefill requires SM90a");
    auto max_logits = torch::stable::new_empty(q, {rows, 64}, ScalarType::Float);
    auto lse = torch::stable::new_empty(q, {rows, 64}, ScalarType::Float);
    if (rows > 0) {
        const H64FusedRopePrefillParams params = {
            {
                static_cast<int>(rows), static_cast<int>(kv_rows), 64, 1, 512, 512, static_cast<int>(width),
                static_cast<float>(sm_scale), static_cast<float>(sm_scale * LOG_2_E),
                static_cast<bf16*>(q.data_ptr()), static_cast<bf16*>(kv.data_ptr()),
                static_cast<int*>(indices.data_ptr()), static_cast<float*>(attn_sink.data_ptr()),
                static_cast<int*>(topk_length.data_ptr()),
                64 * 512, 512, 512, 512, static_cast<int>(width), static_cast<int>(width),
                static_cast<bf16*>(out.data_ptr()), static_cast<float*>(max_logits.data_ptr()),
                static_cast<float*>(lse.data_ptr()), 4096, 512,
                SparseAttnFwdMode::Prefill, arch.num_sms, get_current_cuda_stream(q),
            },
            out.stride(0) / 4096, static_cast<const int64_t*>(positions.data_ptr()),
            static_cast<const float*>(cos_sin.data_ptr()), cos_sin.size(0),
        };
        legacy::sm90::prefill::sparse_fwd::run_h64_fused_rope_prefill(params);
    }
    return {max_logits, lse};
}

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
        Fwd_Sm90_Impl fwd_impl;
        fwd_impl.run(params, required_features);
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
