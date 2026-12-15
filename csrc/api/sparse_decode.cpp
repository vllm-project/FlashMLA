#include "common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "params.h"

// Current (DeepSeek V4.1) kernels and the shared decoding helpers
#include "cuda_kernels/sm100/decode/sparse/head64/kernel.h"
#include "cuda_kernels/sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.h"
#include "cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.h"
#include "cuda_kernels/smxx/decode/combine/combine.h"

// Kernels for the KV cache formats and the architecture that upstream dropped in 2026.09.30
#include "cuda_kernels/legacy/sm90/decode/sparse/splitkv_mla.h"
#include "cuda_kernels/legacy/sm100/decode/sparse/head64/kernel.h"
#include "cuda_kernels/legacy/sm100/decode/sparse/nvfp4_head64/kernel.h"
#include "cuda_kernels/legacy/sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.h"

template<bool ENABLE_SPLIT_KV>
static constexpr SparseAttnFwdMode get_decode_fwd_mode() {
    if constexpr (ENABLE_SPLIT_KV) {
        return SparseAttnFwdMode::DecodeWithSplitKV;
    } else {
        return SparseAttnFwdMode::Decode;
    }
}

// Feature set of sparse decoding kernels
enum class DecodeFeatures : int {
    HEAD_64,
    HEAD_128,

    HEAD_DIM_576,
    HEAD_DIM_512,

    V32_KVCACHE_FORMAT,
    V4_KVCACHE_FORMAT,
    V41_KVCACHE_FORMAT,
    V41_FP4_KVCACHE_FORMAT,
    NVFP4_FP8ROPE_KVCACHE_FORMAT,

    ATTN_SINK,
    TOPK_LENGTH,
    EXTRA_KVCACHE,
    EXTRA_TOPK_LENGTH,

    // Results must not depend on how the batch is partitioned, which rules out split-KV.
    // The kernels that have no unsplit path do not declare it.
    BATCH_INVARIANT
};

struct DecodeImplMeta {
    int num_sm_parts;
    int fixed_overhead_num_blocks;
    int block_size_topk;
};

class DecodeImplBase : public ImplBase<
    SparseAttnDecodeParams,
    DecodeFeatures
> {
public:
    virtual DecodeImplMeta get_meta(int h_q, int s_q) = 0;
};

// =============================================================================
// Current kernels: DeepSeek V4.1, where each token of the KV cache carries its
// own scales. SM100 only.
// =============================================================================

class Decode_Sm100_Head64_Impl : public DecodeImplBase {
    DECLARE_SUPPORTED_FEATURES(
        DecodeFeatures::HEAD_64,
        DecodeFeatures::HEAD_DIM_512,
        DecodeFeatures::V41_KVCACHE_FORMAT,
        DecodeFeatures::V41_FP4_KVCACHE_FORMAT,
        DecodeFeatures::ATTN_SINK,
        DecodeFeatures::TOPK_LENGTH,
        DecodeFeatures::EXTRA_KVCACHE,
        DecodeFeatures::EXTRA_TOPK_LENGTH,
        DecodeFeatures::BATCH_INVARIANT
    )
    using SupportedKVFormats = KVFormatPairs<KVFormatPair<ModelType::V41>,
                                             KVFormatPair<ModelType::V41, ModelType::V41_FP4>>;

public:
    DecodeImplMeta get_meta(int h_q, int s_q) override {
        Arch arch = Arch();
        return {
            std::max(arch.num_sms / s_q, 1),
            5,
            64
        };
    }

protected:
    void run_(const SparseAttnDecodeParams &params, const std::vector<FeatureT> &required_features) override {
        dispatch_kv_formats(SupportedKVFormats{}, params.model_type, params.extra_model_type, [&]<ModelType MODEL_TYPE, ModelType EXTRA_MODEL_TYPE>() {
            DISPATCH_BOOLEAN_FLAG(params.enable_split_kv, ENABLE_SPLIT_KV, ([&]() {
                STD_TORCH_CHECK(params.h_q == 64, "Unsupported h_q: ", params.h_q);
                using sm100::decode::sparse::head64::Config;
                sm100::decode::sparse::head64::run_flash_splitkv_mla_fp8_sparse_kernel<Config{MODEL_TYPE, EXTRA_MODEL_TYPE, ENABLE_SPLIT_KV}>(params);
            }));
        });
    }
};

class Decode_Sm100_Head128_Impl : public DecodeImplBase {
    DECLARE_SUPPORTED_FEATURES(
        DecodeFeatures::HEAD_128,
        DecodeFeatures::HEAD_DIM_512,
        DecodeFeatures::V41_KVCACHE_FORMAT,
        DecodeFeatures::V41_FP4_KVCACHE_FORMAT,
        DecodeFeatures::ATTN_SINK,
        DecodeFeatures::TOPK_LENGTH,
        DecodeFeatures::EXTRA_KVCACHE,
        DecodeFeatures::EXTRA_TOPK_LENGTH,
        DecodeFeatures::BATCH_INVARIANT
    )
    using SupportedKVFormats = KVFormatPairs<KVFormatPair<ModelType::V41>,
                                             KVFormatPair<ModelType::V41, ModelType::V41_FP4>>;

public:
    DecodeImplMeta get_meta(int h_q, int s_q) override {
        Arch arch = Arch();
        return {
            std::max(arch.num_sms / s_q / 2, 1),
            3,  // TODO Tune
            64
        };
    }

protected:
    void run_(const SparseAttnDecodeParams &params, const std::vector<FeatureT> &required_features) override {
        SparseAttnDecodeParams hotfixed_params = params;
        if (params.s_q == 1 && params.b > 1) {
            // For this kernel, we require `params.stride_q_b % params.stride_q_s_q == 0`, since we "squeeze" the batch size dimention and the sequence length q dimension together during tensormap creation
            hotfixed_params.stride_q_s_q = hotfixed_params.stride_q_b;
        }
        dispatch_kv_formats(SupportedKVFormats{}, params.model_type, params.extra_model_type, [&]<ModelType MODEL_TYPE, ModelType EXTRA_MODEL_TYPE>() {
            DISPATCH_BOOLEAN_FLAG(params.enable_split_kv, ENABLE_SPLIT_KV, ([&]() {
                sm100::prefill::sparse_fwd_for_small_topk::head128::run_sparse_fwd_for_small_topk_phase1_kernel<get_decode_fwd_mode<ENABLE_SPLIT_KV>(), MODEL_TYPE, EXTRA_MODEL_TYPE>(hotfixed_params);
            }));
        });
    }
};

// =============================================================================
// Kernels kept from before the 2026.09.30 release: DeepSeek V3.2 / V4 (whose page
// blocks keep the scales in a region of their own) and everything on SM90.
// =============================================================================

class Decode_Sm90_Impl : public DecodeImplBase {
    DECLARE_SUPPORTED_FEATURES(
        DecodeFeatures::HEAD_64,
        DecodeFeatures::HEAD_128,
        DecodeFeatures::HEAD_DIM_512,
        DecodeFeatures::HEAD_DIM_576,
        DecodeFeatures::V32_KVCACHE_FORMAT,
        DecodeFeatures::V4_KVCACHE_FORMAT,
        DecodeFeatures::ATTN_SINK,
        DecodeFeatures::TOPK_LENGTH,
        DecodeFeatures::EXTRA_KVCACHE,
        DecodeFeatures::EXTRA_TOPK_LENGTH
        // No BATCH_INVARIANT: this kernel always splits the KV
    )

public:
    DecodeImplMeta get_meta(int h_q, int s_q) override {
        Arch arch = Arch();
        return {
            std::max(arch.num_sms / s_q / (h_q/64), 1),
            5,
            64
        };
    }

protected:
    void run_(const SparseAttnDecodeParams &params, const std::vector<FeatureT> &required_features) override {
        DISPATCH_MODEL_TYPE(params.model_type, MODEL_TYPE, [&]() {
            DISPATCH_NUM_HEADS(params.h_q, NUM_HEADS, [&]() {
                legacy::sm90::decode::sparse::run_flash_splitkv_mla_fp8_sparse_kernel<MODEL_TYPE, NUM_HEADS>(params);
            });
        });
    }
};

class Decode_Sm100_Head64_Legacy_Impl : public DecodeImplBase {
    DECLARE_SUPPORTED_FEATURES(
        DecodeFeatures::HEAD_64,
        DecodeFeatures::HEAD_DIM_512,
        DecodeFeatures::HEAD_DIM_576,
        DecodeFeatures::V32_KVCACHE_FORMAT,
        DecodeFeatures::V4_KVCACHE_FORMAT,
        DecodeFeatures::ATTN_SINK,
        DecodeFeatures::TOPK_LENGTH,
        DecodeFeatures::EXTRA_KVCACHE,
        DecodeFeatures::EXTRA_TOPK_LENGTH,
        DecodeFeatures::BATCH_INVARIANT
    )
    using SupportedKVFormats = KVFormatPairs<KVFormatPair<ModelType::V32>, KVFormatPair<ModelType::V4>>;

public:
    DecodeImplMeta get_meta(int h_q, int s_q) override {
        Arch arch = Arch();
        return {
            std::max(arch.num_sms / s_q, 1),
            5,
            64
        };
    }

protected:
    void run_(const SparseAttnDecodeParams &params, const std::vector<FeatureT> &required_features) override {
        dispatch_kv_formats(SupportedKVFormats{}, params.model_type, params.extra_model_type, [&]<ModelType MODEL_TYPE, ModelType EXTRA_MODEL_TYPE>() {
            DISPATCH_BOOLEAN_FLAG(params.enable_split_kv, ENABLE_SPLIT_KV, ([&]() {
                STD_TORCH_CHECK(params.h_q == 64, "Unsupported h_q: ", params.h_q);
                using legacy::sm100::decode::sparse::head64::Config;
                legacy::sm100::decode::sparse::head64::run_flash_splitkv_mla_fp8_sparse_kernel<Config{MODEL_TYPE, EXTRA_MODEL_TYPE, ENABLE_SPLIT_KV}>(params);
            }));
        });
    }
};

// Calls the head64 kernel twice to cover head128, which is how the V3.2 shape
// (h_q = 128, d_qk = 576) and the NVFP4 cache run on SM100f.
class Decode_Sm100_Head64x2_Legacy_Impl : public DecodeImplBase {
    DECLARE_SUPPORTED_FEATURES(
        DecodeFeatures::HEAD_128,
        DecodeFeatures::HEAD_DIM_512,
        DecodeFeatures::HEAD_DIM_576,
        DecodeFeatures::V32_KVCACHE_FORMAT,
        DecodeFeatures::V4_KVCACHE_FORMAT,
        DecodeFeatures::NVFP4_FP8ROPE_KVCACHE_FORMAT,
        DecodeFeatures::ATTN_SINK,
        DecodeFeatures::TOPK_LENGTH,
        DecodeFeatures::EXTRA_KVCACHE,
        DecodeFeatures::EXTRA_TOPK_LENGTH
        // No BATCH_INVARIANT: the NVFP4 kernel it also serves always splits the KV
    )
    using SupportedKVFormats = KVFormatPairs<KVFormatPair<ModelType::V32>, KVFormatPair<ModelType::V4>>;

public:
    DecodeImplMeta get_meta(int h_q, int s_q) override {
        Arch arch = Arch();
        return {
            std::max(arch.num_sms / s_q, 1),
            5,
            64
        };
    }

protected:
    void run_(const SparseAttnDecodeParams &params, const std::vector<FeatureT> &required_features) override {
        if (params.model_type == ModelType::V32_NVFP4_FP8ROPE) {
            STD_TORCH_CHECK(params.extra_model_type == ModelType::V32_NVFP4_FP8ROPE,
                            "NVFP4 does not support a mixed extra KV-cache format");
            STD_TORCH_CHECK(params.enable_split_kv, "NVFP4 requires split-KV scheduling");
            for (int start_head_idx = 0; start_head_idx < 128; start_head_idx += 64) {
                SparseAttnDecodeParams cur_params = params;
                cur_params.q += start_head_idx * params.stride_q_h_q;
                if (cur_params.attn_sink) {
                    cur_params.attn_sink += start_head_idx;
                }
                cur_params.lse += start_head_idx;
                cur_params.out += start_head_idx * params.stride_o_h_q;
                cur_params.lse_accum += start_head_idx;
                cur_params.o_accum += start_head_idx * params.stride_o_accum_h_q;
                cur_params.h_q = 64;
                legacy::sm100::decode::head64::run_flash_splitkv_mla_fp8_sparse_kernel<ModelType::V32_NVFP4_FP8ROPE>(cur_params);
            }
            return;
        }
        dispatch_kv_formats(SupportedKVFormats{}, params.model_type, params.extra_model_type, [&]<ModelType MODEL_TYPE, ModelType EXTRA_MODEL_TYPE>() {
            DISPATCH_BOOLEAN_FLAG(params.enable_split_kv, ENABLE_SPLIT_KV, ([&]() {
                for (int start_head_idx = 0; start_head_idx < 128; start_head_idx += 64) {
                    SparseAttnDecodeParams cur_params = params;
                    cur_params.q += start_head_idx * params.stride_q_h_q;
                    if (cur_params.attn_sink) {
                        cur_params.attn_sink += start_head_idx;
                    }
                    cur_params.lse += start_head_idx;
                    cur_params.out += start_head_idx * params.stride_o_h_q;
                    if (cur_params.enable_split_kv) {
                        cur_params.lse_accum += start_head_idx;
                        cur_params.o_accum += start_head_idx * params.stride_o_accum_h_q;
                    }
                    cur_params.h_q = 64;
                    using legacy::sm100::decode::sparse::head64::Config;
                    legacy::sm100::decode::sparse::head64::run_flash_splitkv_mla_fp8_sparse_kernel<Config{MODEL_TYPE, EXTRA_MODEL_TYPE, ENABLE_SPLIT_KV}>(cur_params);
                }
            }));
        });
    }
};

// The NVFP4 cache is head64-only on its own; head128 goes through the x2 impl above
class Decode_Sm100_Head64_Nvfp4_Impl : public DecodeImplBase {
    DECLARE_SUPPORTED_FEATURES(
        DecodeFeatures::HEAD_64,
        DecodeFeatures::HEAD_DIM_576,
        DecodeFeatures::NVFP4_FP8ROPE_KVCACHE_FORMAT,
        DecodeFeatures::ATTN_SINK,
        DecodeFeatures::TOPK_LENGTH,
        DecodeFeatures::EXTRA_KVCACHE,
        DecodeFeatures::EXTRA_TOPK_LENGTH
        // No BATCH_INVARIANT: this kernel always splits the KV
    )

public:
    DecodeImplMeta get_meta(int h_q, int s_q) override {
        Arch arch = Arch();
        return {
            std::max(arch.num_sms / s_q, 1),
            5,
            64
        };
    }

protected:
    void run_(const SparseAttnDecodeParams &params, const std::vector<FeatureT> &required_features) override {
        STD_TORCH_CHECK(params.extra_model_type == ModelType::V32_NVFP4_FP8ROPE,
                        "NVFP4 does not support a mixed extra KV-cache format");
        STD_TORCH_CHECK(params.enable_split_kv, "NVFP4 requires split-KV scheduling");
        legacy::sm100::decode::head64::run_flash_splitkv_mla_fp8_sparse_kernel<ModelType::V32_NVFP4_FP8ROPE>(params);
    }
};

class Decode_Sm100_Head128_Legacy_Impl : public DecodeImplBase {
    DECLARE_SUPPORTED_FEATURES(
        DecodeFeatures::HEAD_128,
        DecodeFeatures::HEAD_DIM_512,
        DecodeFeatures::V4_KVCACHE_FORMAT,
        DecodeFeatures::ATTN_SINK,
        DecodeFeatures::TOPK_LENGTH,
        DecodeFeatures::EXTRA_KVCACHE,
        DecodeFeatures::EXTRA_TOPK_LENGTH,
        DecodeFeatures::BATCH_INVARIANT
    )
    using SupportedKVFormats = KVFormatPairs<KVFormatPair<ModelType::V4>>;

public:
    DecodeImplMeta get_meta(int h_q, int s_q) override {
        Arch arch = Arch();
        return {
            std::max(arch.num_sms / s_q / 2, 1),
            3,
            64
        };
    }

protected:
    void run_(const SparseAttnDecodeParams &params, const std::vector<FeatureT> &required_features) override {
        SparseAttnDecodeParams hotfixed_params = params;
        if (params.s_q == 1 && params.b > 1) {
            // For this kernel, we require `params.stride_q_b % params.stride_q_s_q == 0`, since we "squeeze" the batch size dimention and the sequence length q dimension together during tensormap creation
            hotfixed_params.stride_q_s_q = hotfixed_params.stride_q_b;
        }
        dispatch_kv_formats(SupportedKVFormats{}, params.model_type, params.extra_model_type, [&]<ModelType MODEL_TYPE, ModelType EXTRA_MODEL_TYPE>() {
            DISPATCH_BOOLEAN_FLAG(params.enable_split_kv, ENABLE_SPLIT_KV, ([&]() {
                legacy::sm100::prefill::sparse_fwd_for_small_topk::head128::run_sparse_fwd_for_small_topk_phase1_kernel<get_decode_fwd_mode<ENABLE_SPLIT_KV>(), 512, MODEL_TYPE, EXTRA_MODEL_TYPE>(hotfixed_params);
            }));
        });
    }
};

std::tuple<Tensor, Tensor, std::optional<Tensor>, std::optional<Tensor>>
sparse_attn_decode_interface(
    const Tensor &q,   // [b, s_q, h_q, d_qk]
    const Tensor &kv,   // [num_blocks, page_block_size, h_k, d_qk]
    const Tensor &indices,    // [b, s_q, topk]
    const std::optional<Tensor> &topk_length,   // [b, s_q]
    const std::optional<Tensor> &attn_sink, // [h_q]
    std::optional<Tensor> tile_scheduler_metadata,    // num_sm_parts x (DecodingSchedMetaSize/4)
    std::optional<Tensor> num_splits,                 // batch_size + 1
    const std::optional<Tensor> &extra_kv,
    const std::optional<Tensor> &extra_indices,
    const std::optional<Tensor> &extra_topk_length,
    int64_t d_v,
    double sm_scale,
    const std::optional<Tensor> &out_,
    bool enable_batch_invariant
) {
    using bf16 = cutlass::bfloat16_t;

    // Check the architecture
    Arch arch = Arch();

    KU_CHECK_NDIM(q, 4);
    KU_CHECK_NDIM(kv, 4);
    KU_CHECK_NDIM(indices, 3);

    int b = q.size(0);
    int s_q = q.size(1);
    int h_q = q.size(2);
    int d_qk = q.size(3);
    int num_blocks = kv.size(0);
    int page_block_size = kv.size(1);
    int h_kv = kv.size(2);
    int topk = indices.size(2);

    bool have_topk_length = topk_length.has_value();
    bool have_extra_kcache = extra_kv.has_value();
    bool have_extra_topk_length = extra_topk_length.has_value();
    bool have_attn_sink = attn_sink.has_value();

    int extra_num_blocks = 0, extra_page_block_size = 0, extra_topk = 0;
    if (have_extra_kcache) {
        extra_num_blocks = extra_kv->size(0);
        extra_page_block_size = extra_kv->size(1);
    }
    if (extra_indices.has_value()) {
        extra_topk = extra_indices->size(-1);
    }

    // metadata sanity check
    STD_TORCH_CHECK(b > 0);
    STD_TORCH_CHECK(s_q > 0);
    STD_TORCH_CHECK(h_q > 0);
    STD_TORCH_CHECK(h_kv == 1, "Currently only MQA (i.e. h_kv == 1) is supported for sparse decoding");
    STD_TORCH_CHECK(d_qk == 576 || d_qk == 512, "Only head_size_k == 576 or 512 is supported for sparse decoding");
    STD_TORCH_CHECK(d_v == 512, "Only head_size_v == 512 is supported for sparse decoding");
    STD_TORCH_CHECK(topk > 0);

    if (have_extra_kcache) {
        STD_TORCH_CHECK(extra_indices.has_value(), "extra_indices_in_kvcache must be provided when extra_kcache is provided for sparse attention");
    } else {
        STD_TORCH_CHECK(!extra_indices.has_value(), "extra_indices_in_kvcache must not be provided when extra_k_cache is not provided");
        STD_TORCH_CHECK(!extra_topk_length.has_value(), "extra_topk_length must not be provided when extra_k_cache is not provided");
    }

    // Check device
    KU_CHECK_DEVICE(q);
    KU_CHECK_DEVICE(kv);
    KU_CHECK_DEVICE(indices);
    KU_CHECK_DEVICE(topk_length);
    KU_CHECK_DEVICE(attn_sink);
    KU_CHECK_DEVICE(tile_scheduler_metadata);
    KU_CHECK_DEVICE(num_splits);
    KU_CHECK_DEVICE(extra_kv);
    KU_CHECK_DEVICE(extra_indices);
    KU_CHECK_DEVICE(extra_topk_length);

    // Check data type
    KU_CHECK_DTYPE(q, ScalarType::BFloat16);
    STD_TORCH_CHECK(kv.scalar_type() == ScalarType::Float8_e4m3fn || kv.scalar_type() == ScalarType::Char || kv.scalar_type() == ScalarType::Byte, "key must have dtype fp8_e4m3fn, int8 or uint8");
    if (extra_kv.has_value()) {
        STD_TORCH_CHECK(extra_kv->scalar_type() == ScalarType::Float8_e4m3fn || extra_kv->scalar_type() == ScalarType::Char || extra_kv->scalar_type() == ScalarType::Byte, "extra k cache must have dtype fp8_e4m3fn, int8 or uint8");
    }
    KU_CHECK_DTYPE(indices, ScalarType::Int);
    KU_CHECK_DTYPE(topk_length, ScalarType::Int);
    KU_CHECK_DTYPE(attn_sink, ScalarType::Float);
    KU_CHECK_DTYPE(tile_scheduler_metadata, ScalarType::Int);
    KU_CHECK_DTYPE(num_splits, ScalarType::Int);
    KU_CHECK_DTYPE(extra_indices, ScalarType::Int);
    KU_CHECK_DTYPE(extra_topk_length, ScalarType::Int);

    // Check layout
    KU_CHECK_LAST_DIM_CONTIGUOUS(q);
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(indices);
    KU_CHECK_CONTIGUOUS(topk_length);
    KU_CHECK_CONTIGUOUS(attn_sink);

    KU_CHECK_CONTIGUOUS(tile_scheduler_metadata);
    KU_CHECK_CONTIGUOUS(num_splits);

    KU_CHECK_LAST_DIM_CONTIGUOUS(extra_kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(extra_indices);
    KU_CHECK_CONTIGUOUS(extra_topk_length);

    // Check shape
    KU_CHECK_SHAPE(q, b, s_q, h_q, d_qk);
    // The formats of `kv` and `extra_kv`
    ModelType model_type, extra_model_type;
    if (d_qk == 576 && d_v == 512) {
        model_type = detect_kv_cache_format_for_headdim_576(kv.size(3));
        extra_model_type = have_extra_kcache ? detect_kv_cache_format_for_headdim_576(extra_kv->size(3)) : model_type;
    } else if (d_qk == 512 && d_v == 512) {
        model_type = detect_kv_cache_format_for_headdim_512(kv.size(3));
        extra_model_type = have_extra_kcache ? detect_kv_cache_format_for_headdim_512(extra_kv->size(3)) : model_type;
    } else {
        STD_TORCH_CHECK(false, "Unsupported head sizes for is_fp8_kvcache == True");
    }
    STD_TORCH_CHECK(model_type != ModelType::V41_FP4, "The fp4 KV cache is only supported as extra_kv");
    STD_TORCH_CHECK(is_valid_kv_format_pair(model_type, extra_model_type), "invalid kv format pair, ", get_dynamic_enum_name(model_type), " and ", get_dynamic_enum_name(extra_model_type));

    // Split-KV only pays off when a request has enough work, but the SM90 kernels and the
    // preserved NVFP4 kernel have no unsplit path and always consume the split metadata.
    bool must_split_kv = arch.is_sm90a() || model_type == ModelType::V32_NVFP4_FP8ROPE;
    bool enable_split_kv = must_split_kv || (!enable_batch_invariant && !(topk + extra_topk <= 640));

    KU_CHECK_SHAPE(kv, num_blocks, page_block_size, h_kv, kv_cache_bytes_per_token(model_type));
    KU_CHECK_SHAPE(extra_kv, extra_num_blocks, extra_page_block_size, h_kv, kv_cache_bytes_per_token(extra_model_type));
    STD_TORCH_CHECK(kv.stride(1) == kv_cache_bytes_per_token(model_type), "The whole block must be contiguous when is_fp8_cache is True for kv cache");
    if (have_extra_kcache) {
        STD_TORCH_CHECK(extra_kv->stride(1) == kv_cache_bytes_per_token(extra_model_type), "The whole block must be contiguous when is_fp8_cache is True for extra kv cache");
    }
    KU_CHECK_SHAPE(indices, b, s_q, topk);
    KU_CHECK_SHAPE(topk_length, b);
    KU_CHECK_SHAPE(attn_sink, h_q);
    KU_CHECK_SHAPE(extra_indices, b, s_q, extra_topk);
    KU_CHECK_SHAPE(extra_topk_length, b);

    torch::stable::accelerator::DeviceGuard device_guard(q.get_device_index());

    Tensor out;
    if (out_.has_value()) {
        out = out_.value();
        KU_CHECK_DTYPE(out, ScalarType::BFloat16);
        KU_CHECK_SHAPE(out, b, s_q, h_q, d_v);
        KU_CHECK_LAST_DIM_CONTIGUOUS(out);
        KU_CHECK_DEVICE(out);
    } else {
        out = torch::stable::new_empty(q, {b, s_q, h_q, d_v});
    }
    Tensor lse = torch::stable::new_empty(q, {b, s_q, h_q}, ScalarType::Float);
    std::vector<DecodeFeatures> features;
    if (h_q == 64) {
        features.push_back(DecodeFeatures::HEAD_64);
    } else if (h_q == 128) {
        features.push_back(DecodeFeatures::HEAD_128);
    } else {
        STD_TORCH_CHECK(false, "Unsupported h_q: ", h_q);
    }
    if (d_qk == 576) {
        features.push_back(DecodeFeatures::HEAD_DIM_576);
    } else if (d_qk == 512) {
        features.push_back(DecodeFeatures::HEAD_DIM_512);
    } else {
        STD_TORCH_CHECK(false, "Unsupported d_qk: ", d_qk);
    }
    if (have_attn_sink) {
        features.push_back(DecodeFeatures::ATTN_SINK);
    }
    if (have_topk_length) {
        features.push_back(DecodeFeatures::TOPK_LENGTH);
    }
    if (have_extra_kcache) {
        features.push_back(DecodeFeatures::EXTRA_KVCACHE);
    }
    if (have_extra_topk_length) {
        features.push_back(DecodeFeatures::EXTRA_TOPK_LENGTH);
    }
    if (enable_batch_invariant) {
        features.push_back(DecodeFeatures::BATCH_INVARIANT);
    }
    for (ModelType mt : {model_type, extra_model_type}) {
        if (mt == ModelType::V32) {
            features.push_back(DecodeFeatures::V32_KVCACHE_FORMAT);
        } else if (mt == ModelType::V4) {
            features.push_back(DecodeFeatures::V4_KVCACHE_FORMAT);
        } else if (mt == ModelType::V41) {
            features.push_back(DecodeFeatures::V41_KVCACHE_FORMAT);
        } else if (mt == ModelType::V41_FP4) {
            features.push_back(DecodeFeatures::V41_FP4_KVCACHE_FORMAT);
        } else if (mt == ModelType::V32_NVFP4_FP8ROPE) {
            features.push_back(DecodeFeatures::NVFP4_FP8ROPE_KVCACHE_FORMAT);
        } else {
            STD_TORCH_CHECK(false, "Unsupported model type: ", (int)mt);
        }
    }

    // Pick the implementation. V4.1 runs on the current kernels; V3.2 / V4 and everything on
    // SM90 run on the ones kept under cuda_kernels/legacy/.
    bool is_v41 = model_type == ModelType::V41;
    DecodeImplBase* impl;
    if (arch.is_sm100f()) {
        if (h_q == 64) {
            if (is_v41) {
                impl = new Decode_Sm100_Head64_Impl();
            } else if (model_type == ModelType::V32_NVFP4_FP8ROPE) {
                impl = new Decode_Sm100_Head64_Nvfp4_Impl();
            } else {
                impl = new Decode_Sm100_Head64_Legacy_Impl();
            }
        } else if (h_q == 128) {
            if (is_v41) {
                impl = new Decode_Sm100_Head128_Impl();
            } else if (d_qk == 576) {
                impl = new Decode_Sm100_Head64x2_Legacy_Impl();
            } else if (d_qk == 512) {
                impl = new Decode_Sm100_Head128_Legacy_Impl();
            } else {
                STD_TORCH_CHECK(false, "Unsupported d_qk: ", d_qk);
            }
        } else {
            STD_TORCH_CHECK(false, "Unsupported h_q: ", h_q);
        }
    } else if (arch.is_sm90a()) {
        impl = new Decode_Sm90_Impl();
    } else {
        STD_TORCH_CHECK(false, "Unsupported architecture for sparse decode fwd");
    }

    DecodeImplMeta impl_meta = impl->get_meta(h_q, s_q);

    SparseAttnDecodeParams params = {
        b, s_q, h_q, h_kv, d_qk, d_v,
        sm_scale, sm_scale * LOG_2_E,
        num_blocks, page_block_size, topk,
        model_type, extra_model_type,

        (bf16*)q.data_ptr(),
        (bf16*)kv.data_ptr(),
        (int*)indices.data_ptr(),
        ku::get_optional_tensor_ptr<int>(topk_length),
        ku::get_optional_tensor_ptr<float>(attn_sink),
        (float*)lse.data_ptr(),
        (bf16*)out.data_ptr(),

        extra_num_blocks, extra_page_block_size, extra_topk,
        ku::get_optional_tensor_ptr<bf16>(extra_kv),
        ku::get_optional_tensor_ptr<int>(extra_indices),
        ku::get_optional_tensor_ptr<int>(extra_topk_length),

        int64_stride_to_int(q.stride(0)), int64_stride_to_int(q.stride(1)), int64_stride_to_int(q.stride(2)),
        int64_stride_to_int(kv.stride(0)), int64_stride_to_int(kv.stride(1)),
        int64_stride_to_int(indices.stride(0)), int64_stride_to_int(indices.stride(1)),
        int64_stride_to_int(lse.stride(0)), int64_stride_to_int(lse.stride(1)),
        int64_stride_to_int(out.stride(0)), int64_stride_to_int(out.stride(1)), int64_stride_to_int(out.stride(2)),

        have_extra_kcache ? int64_stride_to_int(extra_kv->stride(0)) : 0,
        have_extra_kcache ? int64_stride_to_int(extra_kv->stride(1)) : 0,
        have_extra_kcache ? int64_stride_to_int(extra_indices->stride(0)) : 0,
        have_extra_kcache ? int64_stride_to_int(extra_indices->stride(1)) : 0,

        arch.num_sms,
        get_current_cuda_stream(q),

        enable_split_kv,
    };

    Tensor o_accum, lse_accum;
    if (enable_split_kv) {
        // Get MLA metadata if necessary
        if (!tile_scheduler_metadata.has_value()) {
            tile_scheduler_metadata = torch::stable::new_empty(q, {impl_meta.num_sm_parts, sizeof(DecodingSchedMeta)/4}, ScalarType::Int);
            num_splits = torch::stable::new_empty(q, {b+1}, ScalarType::Int);
            KU_CHECK_CONTIGUOUS(tile_scheduler_metadata);
            KU_CHECK_CONTIGUOUS(num_splits);

            GetDecodeSchedMetaParams get_sched_meta_params = {
                b, s_q,
                impl_meta.block_size_topk,
                impl_meta.fixed_overhead_num_blocks,
                impl_meta.num_sm_parts,
                topk,
                extra_topk,
                ku::get_optional_tensor_ptr<int>(topk_length),
                ku::get_optional_tensor_ptr<int>(extra_topk_length),
                nullptr,    // seqlens_k_ptr, only used by the dense scheduler
                (DecodingSchedMeta*)tile_scheduler_metadata->data_ptr(),
                num_splits->mutable_data_ptr<int>(),
                get_current_cuda_stream(q)
            };
            smxx::decode::run_get_decoding_sched_meta_kernel(get_sched_meta_params);
        }
        KU_CHECK_DEVICE(tile_scheduler_metadata);
        KU_CHECK_DEVICE(num_splits);
        KU_CHECK_DTYPE(tile_scheduler_metadata, ScalarType::Int);
        KU_CHECK_DTYPE(num_splits, ScalarType::Int);
        KU_CHECK_CONTIGUOUS(tile_scheduler_metadata);
        KU_CHECK_CONTIGUOUS(num_splits);
        KU_CHECK_SHAPE(tile_scheduler_metadata, impl_meta.num_sm_parts, sizeof(DecodingSchedMeta)/4);
        KU_CHECK_SHAPE(num_splits, b+1);
        // Stick the metadata pointers to `params`
        params.tile_scheduler_metadata_ptr = (DecodingSchedMeta*)tile_scheduler_metadata->data_ptr();
        params.num_splits_ptr = num_splits->mutable_data_ptr<int>();
        params.num_sm_parts = impl_meta.num_sm_parts;
        // Allocate intermediate buffers for split-KV
        const int total_num_splits = b + params.num_sm_parts;
        lse_accum = torch::stable::new_empty(q, {total_num_splits, s_q, h_q}, ScalarType::Float);
        o_accum = torch::stable::new_empty(q, {total_num_splits, s_q, h_q, d_v}, ScalarType::Float);
        KU_CHECK_CONTIGUOUS(lse_accum);
        KU_CHECK_CONTIGUOUS(o_accum);
        params.lse_accum = lse_accum.mutable_data_ptr<float>();
        params.o_accum = o_accum.mutable_data_ptr<float>();
        params.stride_lse_accum_split = int64_stride_to_int(lse_accum.stride(0));
        params.stride_lse_accum_s_q = int64_stride_to_int(lse_accum.stride(1));
        params.stride_o_accum_split = int64_stride_to_int(o_accum.stride(0));
        params.stride_o_accum_s_q = int64_stride_to_int(o_accum.stride(1));
        params.stride_o_accum_h_q = int64_stride_to_int(o_accum.stride(2));
    }

    impl->run(params, features);
    if (enable_split_kv) {
        smxx::decode::run_flash_mla_combine_kernel(params);
    }

    delete impl;

    return {out, torch::stable::transpose(lse, 1, 2), tile_scheduler_metadata, num_splits};
}

int legacy::sm90::decode::sparse::choose_h64_compact_splits(int64_t rows, bool dual, int64_t total_blocks, int num_sms) {
    if (!dual || total_blocks <= 2 || rows <= 0 || num_sms <= 0) {
        return 1;
    }
    // Keep the attention grid within a single SM wave (rows * splits <= num_sms),
    // and choose the smallest split count that achieves the same ceiling blocks/split.
    const int64_t wave_cap = std::max<int64_t>(1, num_sms / rows);
    const int64_t cap = std::min<int64_t>(wave_cap, std::min<int64_t>(total_blocks, 10));
    const int64_t max_blocks = (total_blocks + cap - 1) / cap;
    return static_cast<int>((total_blocks + max_blocks - 1) / max_blocks);
}

namespace {

void check_compact_pool(
    const Tensor &pool,
    const Tensor &indices,
    const Tensor &lengths,
    int64_t rows,
    int64_t width_bytes,
    int32_t device
) {
    KU_CHECK_NDIM(pool, 3);
    KU_CHECK_DTYPE(pool, ScalarType::Byte);
    STD_TORCH_CHECK(
        pool.is_cuda() && pool.get_device_index() == device &&
        pool.size(0) > 0 && pool.size(1) > 0 && pool.size(2) == width_bytes &&
        pool.stride(2) == 1 && pool.stride(1) == width_bytes &&
        pool.stride(0) >= pool.size(1) * width_bytes &&
        pool.stride(0) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(pool.data_ptr()) % 16 == 0,
        "Expected paged 16-byte aligned ", width_bytes, " B KV records on Q device"
    );
    KU_CHECK_NDIM(indices, 2);
    KU_CHECK_DTYPE(indices, ScalarType::Int);
    STD_TORCH_CHECK(
        indices.is_cuda() && indices.get_device_index() == device &&
        indices.size(0) == rows && indices.size(1) > 0 && indices.size(1) % 64 == 0 &&
        indices.stride(1) == 1 && indices.stride(0) >= indices.size(1) &&
        indices.stride(0) % 2 == 0 &&
        reinterpret_cast<uintptr_t>(indices.data_ptr()) % 8 == 0,
        "Expected int32 candidate indices padded to 64 on Q device"
    );
    KU_CHECK_NDIM(lengths, 1);
    KU_CHECK_DTYPE(lengths, ScalarType::Int);
    STD_TORCH_CHECK(
        lengths.is_cuda() && lengths.get_device_index() == device &&
        lengths.is_contiguous() && lengths.size(0) == rows,
        "Expected contiguous per-row int32 lengths on Q device"
    );
}

}  // namespace

std::tuple<Tensor, Tensor>
sparse_decode_h64_compact(
    const Tensor &q,
    const Tensor &kv,
    const Tensor &indices,
    const Tensor &topk_length,
    const std::optional<Tensor> &extra_kv,
    const std::optional<Tensor> &extra_indices,
    const std::optional<Tensor> &extra_topk_length,
    const Tensor &attn_sink,
    const std::optional<Tensor> &positions,
    const std::optional<Tensor> &cos_sin,
    double sm_scale,
    bool fuse_q_rope,
    bool fuse_o_inv_rope,
    int64_t num_splits,
    const std::optional<Tensor> &out_
) {
    KU_CHECK_NDIM(q, 3);
    KU_CHECK_DTYPE(q, ScalarType::BFloat16);
    KU_CHECK_DEVICE(q);
    KU_CHECK_CONTIGUOUS(q);
    const int64_t rows = q.size(0);
    KU_CHECK_SHAPE(q, rows, 64, 512);
    STD_TORCH_CHECK(
        reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0,
        "Expected 16-byte aligned Q"
    );
    STD_TORCH_CHECK(
        std::isfinite(sm_scale) && sm_scale > 0.0,
        "Expected positive finite sm_scale"
    );

    const auto device = q.get_device_index();
    KU_CHECK_SHAPE(attn_sink, 64);
    KU_CHECK_DTYPE(attn_sink, ScalarType::Float);
    STD_TORCH_CHECK(
        attn_sink.is_cuda() && attn_sink.get_device_index() == device &&
        attn_sink.is_contiguous(),
        "Expected contiguous FP32 attn_sink[64] on Q device"
    );

    const bool dual = extra_kv.has_value();
    STD_TORCH_CHECK(
        extra_indices.has_value() == dual && extra_topk_length.has_value() == dual,
        "extra_kv, extra_indices and extra_topk_length must be supplied together"
    );

    const bool need_rope = fuse_q_rope || fuse_o_inv_rope;
    if (need_rope) {
        STD_TORCH_CHECK(
            positions.has_value() && cos_sin.has_value(),
            "positions and cos_sin are required when fuse_q_rope or fuse_o_inv_rope is enabled"
        );
        KU_CHECK_NDIM(*positions, 1);
        KU_CHECK_DTYPE(*positions, ScalarType::Long);
        STD_TORCH_CHECK(
            positions->is_cuda() && positions->get_device_index() == device &&
            positions->is_contiguous() && positions->size(0) >= rows,
            "Expected contiguous int64 positions with at least rows entries on Q device"
        );
        KU_CHECK_NDIM(*cos_sin, 2);
        KU_CHECK_DTYPE(*cos_sin, ScalarType::Float);
        STD_TORCH_CHECK(
            cos_sin->is_cuda() && cos_sin->get_device_index() == device &&
            cos_sin->is_contiguous() && cos_sin->size(0) > 0 && cos_sin->size(1) == 64,
            "Expected contiguous FP32 cos_sin[num_positions, 64] on Q device"
        );
    }

    Tensor out = out_.has_value()
        ? *out_
        : torch::stable::new_empty(q, {rows, 64, 512}, ScalarType::BFloat16);
    KU_CHECK_SHAPE(out, rows, 64, 512);
    KU_CHECK_DTYPE(out, ScalarType::BFloat16);
    STD_TORCH_CHECK(
        out.is_cuda() && out.get_device_index() == device && out.is_contiguous() &&
        reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
        "Expected contiguous 16-byte aligned BF16 output on Q device"
    );
    Tensor lse = torch::stable::new_empty(q, {rows, 64}, ScalarType::Float);

    if (rows == 0) {
        return {out, lse};
    }

    check_compact_pool(kv, indices, topk_length, rows, 528, device);
    if (dual) {
        check_compact_pool(*extra_kv, *extra_indices, *extra_topk_length, rows, 288, device);
    }

    torch::stable::accelerator::DeviceGuard guard(device);
    const Arch arch;
    STD_TORCH_CHECK(arch.is_sm90a(), "H64 compact decode requires SM90a");

    const int64_t width = indices.size(1);
    const int64_t extra_width = dual ? extra_indices->size(1) : 0;
    const int64_t total_blocks = (width + extra_width) / 64;
    const int splits = num_splits > 0
        ? static_cast<int>(num_splits)
        : legacy::sm90::decode::sparse::choose_h64_compact_splits(rows, dual, total_blocks, arch.num_sms);
    STD_TORCH_CHECK(
        splits >= 1 && splits <= 10 && splits <= total_blocks &&
        rows * splits <= 65535,
        "Invalid H64 compact decode split count: ", splits
    );

    const int64_t work = splits > 1 ? rows * splits : 0;
    Tensor lse_accum = torch::stable::new_empty(q, {work, 64}, ScalarType::Float);
    Tensor o_accum = torch::stable::new_empty(q, {work, 64, 512}, ScalarType::Float);

    H64CompactDecodeParams p{};
    p.b = static_cast<int>(rows);
    p.s_q = 1;
    p.h_q = 64;
    p.h_kv = 1;
    p.d_qk = 512;
    p.d_v = 512;
    p.sm_scale = static_cast<float>(sm_scale);
    p.sm_scale_div_log2 = p.sm_scale * static_cast<float>(LOG_2_E);
    p.num_blocks = static_cast<int>(kv.size(0));
    p.page_block_size = static_cast<int>(kv.size(1));
    p.topk = static_cast<int>(width);
    p.model_type = ModelType::V41;
    p.extra_model_type = ModelType::V41_FP4;

    p.q = static_cast<bf16*>(q.data_ptr());
    p.kv = static_cast<bf16*>(kv.data_ptr());
    p.indices = static_cast<int*>(indices.data_ptr());
    p.topk_length = static_cast<int*>(topk_length.data_ptr());
    p.attn_sink = static_cast<float*>(attn_sink.data_ptr());
    p.lse = static_cast<float*>(lse.data_ptr());
    p.out = static_cast<bf16*>(out.data_ptr());

    p.extra_num_blocks = dual ? static_cast<int>(extra_kv->size(0)) : 0;
    p.extra_page_block_size = dual ? static_cast<int>(extra_kv->size(1)) : 1;
    p.extra_topk = static_cast<int>(extra_width);
    p.extra_kv = dual ? static_cast<bf16*>(extra_kv->data_ptr()) : nullptr;
    p.extra_indices = dual ? static_cast<int*>(extra_indices->data_ptr()) : p.indices;
    p.extra_topk_length = dual ? static_cast<int*>(extra_topk_length->data_ptr()) : nullptr;

    p.stride_q_b = p.stride_q_s_q = 64 * 512;
    p.stride_q_h_q = 512;
    p.stride_kv_block = int64_stride_to_int(kv.stride(0));
    p.stride_kv_row = 528;
    p.stride_indices_b = p.stride_indices_s_q = int64_stride_to_int(indices.stride(0));
    p.stride_lse_b = p.stride_lse_s_q = 64;
    p.stride_o_b = p.stride_o_s_q = 64 * 512;
    p.stride_o_h_q = 512;
    p.stride_extra_kv_block = dual ? int64_stride_to_int(extra_kv->stride(0)) : 0;
    p.stride_extra_kv_row = 288;
    p.stride_extra_indices_b = p.stride_extra_indices_s_q =
        dual ? int64_stride_to_int(extra_indices->stride(0)) : 0;

    p.num_sm = arch.num_sms;
    p.stream = get_current_cuda_stream(q);
    p.enable_split_kv = splits > 1;
    p.lse_accum = lse_accum.mutable_data_ptr<float>();
    p.o_accum = o_accum.mutable_data_ptr<float>();
    p.stride_lse_accum_split = p.stride_lse_accum_s_q = 64;
    p.stride_o_accum_split = p.stride_o_accum_s_q = 64 * 512;
    p.stride_o_accum_h_q = 512;
    p.num_sm_parts = static_cast<int>(rows * splits);

    p.h64_pos = need_rope ? static_cast<const int64_t*>(positions->data_ptr()) : nullptr;
    p.h64_rope = need_rope ? static_cast<const float*>(cos_sin->data_ptr()) : nullptr;
    p.h64_splits = splits;
    p.h64_rope_rows = need_rope ? static_cast<int>(cos_sin->size(0)) : 0;
    p.h64_inverse = fuse_o_inv_rope;
    p.h64_forward = fuse_q_rope;

    legacy::sm90::decode::sparse::run_h64_compact_decode(p);
    return {out, lse};
}
