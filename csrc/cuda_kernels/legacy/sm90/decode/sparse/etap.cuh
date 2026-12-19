#pragma once

#include <cute/tensor.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <kerutils/kerutils.cuh>

#include "etap.h"
#include "components/dequant.h"
#include "cuda_kernels/kv_cache_format.h"

#include "cuda_kernels/legacy/utils.h"
#include "../../etap_common.cuh"

namespace legacy::sm90::decode::sparse {

using namespace cute;

__host__ __device__ inline bool etap_pages_aligned(const void* cache, int page_stride) {
    return (reinterpret_cast<uintptr_t>(cache) & 15) == 0 && page_stride % 16 == 0;
}

// One producer gathers and dequantizes paged KV. Each math warpgroup owns
// a KV buffer and an online softmax state; two groups merge in the epilogue.
// Up to 16 heads use one math group so two CTAs, and two producers, reside on each SM.
// SplitKV keeps partial outputs and log2 LSE in FP32 for the shared combine.
template<ModelType MODEL_TYPE, ModelType EXTRA_MODEL_TYPE, int H, bool SPLIT, bool ALIGNED_V32>
struct EtapDecodeKernel {

static_assert(MODEL_TYPE == ModelType::V4 || MODEL_TYPE == ModelType::V32 || MODEL_TYPE == ModelType::V41);
static_assert(is_valid_kv_format_pair(MODEL_TYPE, EXTRA_MODEL_TYPE));
using Format = KVCacheFormat<MODEL_TYPE>;
using ExtraFormat = KVCacheFormat<EXTRA_MODEL_TYPE>;
static constexpr int D_QK = Format::D_QK;
static constexpr int CTAS_PER_SM = etap_decode_ctas_per_sm(H);
// A single math group avoids spilling the 32-head FP32 partials on V3.2.
static constexpr int NUM_MATH_WARPGROUPS = Format::IS_V32 && SPLIT ? 1 : 2 / CTAS_PER_SM;
using Math = Etap<D_QK, H, NUM_MATH_WARPGROUPS, SPLIT>;
static constexpr int NUM_THREADS = Math::NUM_THREADS;
static constexpr int B_TOPK = Math::B_TOPK;

struct SharedMemoryPlanWithScales : Math::SharedMemoryPlan {
    static constexpr int SCALE_SLOTS = std::max(Format::NUM_SCALES_EACH_TOKEN, ExtraFormat::NUM_SCALES_EACH_TOKEN);
    __nv_bfloat16 scales[NUM_MATH_WARPGROUPS][B_TOPK][SCALE_SLOTS];
};
using SharedMemoryPlan = std::conditional_t<Format::IS_V32, typename Math::SharedMemoryPlan, SharedMemoryPlanWithScales>;

static __device__ __forceinline__ int key_length(const SparseAttnDecodeParams &params, int query, bool extra) {
    const int width = extra ? params.extra_topk : params.topk;
    const int* lengths = extra ? params.extra_topk_length : params.topk_length;
    return lengths ? min(width, max(0, __ldg(lengths + query / params.s_q))) : width;
}

struct QueryTiles {
    int main_tiles, begin, count, main_length, extra_length;
};

static __device__ __forceinline__ QueryTiles query_tiles(const SparseAttnDecodeParams &params, int query, int num_splits) {
    const int main_length = key_length(params, query, false), extra_length = key_length(params, query, true);
    const int main_tiles = ku::ceil_div(main_length, int(B_TOPK));
    const int tiles = main_tiles + ku::ceil_div(extra_length, int(B_TOPK));
    const int per_split = ku::ceil_div(tiles, num_splits);
    const int begin = min(tiles, int(blockIdx.y) * per_split);
    return {main_tiles, begin, min(per_split, tiles - begin), main_length, extra_length};
}

static constexpr int KV_GROUP_SIZE = 8, KV_NUM_GROUPS = 128/KV_GROUP_SIZE;
static constexpr int KV_ROWS = B_TOPK / KV_NUM_GROUPS;    // KV rows gathered by each producer thread

// Token indices of this thread's rows of one KV block; -1 beyond the query's key length
static __device__ __forceinline__ void load_indices(
    const SparseAttnDecodeParams& params, int query, int rel_tile, bool extra, int length,
    int group_idx, int (&tokens)[KV_ROWS]
) {
    const int* indices = extra ? params.extra_indices : params.indices;
    const int64_t indices_row = int64_t(query / params.s_q)*(extra ? params.stride_extra_indices_b : params.stride_indices_b)
        + int64_t(query % params.s_q)*(extra ? params.stride_extra_indices_s_q : params.stride_indices_s_q);
    CUTE_UNROLL
    for (int local_row = 0; local_row < KV_ROWS; ++local_row) {
        const int offs = rel_tile*B_TOPK + local_row*KV_NUM_GROUPS + group_idx;
        tokens[local_row] = offs < length ? __ldg(indices + indices_row + offs) : -1;
    }
}

template<typename F>
static __device__ __forceinline__ void load_kv_block(
    const SparseAttnDecodeParams& params, SharedMemoryPlan& plan, const int (&tokens)[KV_ROWS],
    bool extra, int buf, int phase, int idx_in_warpgroup
) {
    constexpr int ROW_BYTES = F::IS_INTERLEAVED ? F::BYTES_PER_TOKEN : F::TMA_K_STRIDE;
    constexpr int SCALE_ROW_BYTES = F::NUM_SCALES_EACH_TOKEN * F::SCALE_BYTES;
    constexpr int ROPE_OFFSET = F::QUANT_BYTES + (F::IS_V32 ? SCALE_ROW_BYTES : 0);
    constexpr int QUANT_DIMS = F::D_FP8 + F::D_FP4;
    const int idx_in_group = idx_in_warpgroup % KV_GROUP_SIZE;
    const int group_idx = idx_in_warpgroup / KV_GROUP_SIZE;
    auto sKV = make_tensor(make_smem_ptr(plan.k[buf].data()), typename Math::template SmemLayoutKTiles<1>{});
    bf16* my_sKV_base = &sKV(group_idx, idx_in_group*8);
    const int page_size = extra ? params.extra_page_block_size : params.page_block_size;
    const int num_pages = extra ? params.extra_num_blocks : params.num_blocks;
    const int page_stride = extra ? params.stride_extra_kv_block : params.stride_kv_block;
    const auto* cache = reinterpret_cast<const uint8_t*>(extra ? params.extra_kv : params.kv);
    // The token stride preserves each vector's alignment within an aligned page.
    static_assert(ROW_BYTES % 16 == 0 && ROPE_OFFSET % 16 == 0);
    // Each packed load covers eight columns with one scale. A trailing
    // unquantized RoPE tile has its own register buffer.
    static_assert(F::QUANT_TILE_SIZE % 8 == 0 && QUANT_DIMS % 64 == 0);
    static_assert(QUANT_DIMS <= 2 * Math::HALF_KTILES * 64 && F::D_BF16 <= 64);
    const bool pages_aligned = F::IS_V32 ? ALIGNED_V32 : etap_pages_aligned(cache, page_stride);
    auto load = [pages_aligned]<typename T>(T& value, const uint8_t* src) {
        if (pages_aligned)
            value = __ldg(reinterpret_cast<const T*>(src));
        else
            memcpy(&value, src, sizeof(T));
    };

    const uint8_t* rows[KV_ROWS];
    const uint8_t* scales[KV_ROWS];
    bool is_token_valid[KV_ROWS];
    CUTE_UNROLL
    for (int local_row = 0; local_row < KV_ROWS; ++local_row) {
        const int t = tokens[local_row];
        const bool valid = t >= 0 && int64_t(t) < int64_t(num_pages)*page_size;
        is_token_valid[local_row] = valid;
        rows[local_row] = scales[local_row] = cache;
        if (valid) {
            const int page = uint32_t(t) / uint32_t(page_size), slot = uint32_t(t) % uint32_t(page_size);
            const auto* page_ptr = cache + int64_t(page)*page_stride;
            rows[local_row] = page_ptr + slot*ROW_BYTES;
            if constexpr (F::IS_V32 || F::IS_INTERLEAVED)
                scales[local_row] = rows[local_row] + F::QUANT_BYTES;
            else
                scales[local_row] = page_ptr + page_size*ROW_BYTES + slot*SCALE_ROW_BYTES;
        }
    }

    // Each thread stages its packed bytes in registers and writes only its own BF16 slots.
    using Packed = std::conditional_t<F::IS_FP4, uint32_t, uint2>;
    Packed raw[2][Math::HALF_KTILES][KV_ROWS];
    uint4 rope[KV_ROWS];
    auto load_half = [&](int half) {
        CUTE_UNROLL
        for (int tile_idx = Math::k_half_begin(half); tile_idx < Math::k_half_end(half); ++tile_idx) {
            CUTE_UNROLL
            for (int local_row = 0; local_row < KV_ROWS; ++local_row) {
                const int col = tile_idx*64 + idx_in_group*8;
                const bool valid = is_token_valid[local_row];
                if (col < QUANT_DIMS) {
                    Packed value{};
                    const auto* src = rows[local_row] + col / (F::IS_FP4 ? 2 : 1);
                    if (valid) load(value, src);
                    raw[half][tile_idx - Math::k_half_begin(half)][local_row] = value;
                } else {
                    uint4 value{};
                    const auto* src = rows[local_row] + ROPE_OFFSET + (col - QUANT_DIMS)*2;
                    if (valid) load(value, src);
                    rope[local_row] = value;
                }
            }
        }
    };
    load_half(0);
    // With one CTA per SM, keep the whole block in flight.
    if constexpr (NUM_MATH_WARPGROUPS == 2) load_half(1);

    // V3.2 has four FP32 scales per row. Lanes 0..3 of each eight-lane group
    // hold one scale each and broadcast it for the two corresponding K tiles.
    float v32_scales[KV_ROWS]{};
    if constexpr (!F::IS_V32) __syncwarp();
    CUTE_UNROLL
    for (int local_row = 0; local_row < KV_ROWS; ++local_row) {
        if constexpr (F::IS_V32) {
            static_assert(F::NUM_SCALES_EACH_TOKEN <= KV_GROUP_SIZE);
            if (is_token_valid[local_row] && idx_in_group < F::NUM_SCALES_EACH_TOKEN)
                load(v32_scales[local_row], scales[local_row] + idx_in_group*sizeof(float));
        } else {
            // V4 and V4.1 share scales in producer-private shared memory.
            CUTE_UNROLL
            for (int scale_idx = idx_in_group; scale_idx < QUANT_DIMS / F::QUANT_TILE_SIZE; scale_idx += KV_GROUP_SIZE) {
                __nv_bfloat16 scale = __float2bfloat16(0.f);
                if (is_token_valid[local_row]) {
                    if constexpr (F::IS_FP4) {
                        __nv_fp8_e4m3 value;
                        value.__x = scales[local_row][scale_idx];
                        scale = __float2bfloat16(float(value));
                    } else {
                        const uint16_t value = scales[local_row][scale_idx];
                        // Preserve ue8m0's subnormal minimum and NaN code without FP32 FTZ.
                        scale = __ushort_as_bfloat16(value == 0 ? 0x0040 : (value == 255 ? 0x7fc0 : value << 7));
                    }
                }
                plan.scales[buf][local_row*KV_NUM_GROUPS + group_idx][scale_idx] = scale;
            }
        }
    }

    CUTE_UNROLL
    for (int half = 0; half < 2; ++half) {
        if (NUM_MATH_WARPGROUPS == 1 && half == 1) load_half(1);
        plan.bar_k_free[buf][half].wait(phase);
        if constexpr (!F::IS_V32) __syncwarp();
        CUTE_UNROLL
        for (int tile_idx = Math::k_half_begin(half); tile_idx < Math::k_half_end(half); ++tile_idx) {
            CUTE_UNROLL
            for (int local_row = 0; local_row < KV_ROWS; ++local_row) {
                auto* dst = my_sKV_base + tile_idx*B_TOPK*64 + local_row*KV_NUM_GROUPS*64;
                if (tile_idx*64 < QUANT_DIMS) {
                    const auto& word = raw[half][tile_idx - Math::k_half_begin(half)][local_row];
                    bf16x8 value;
                    if constexpr (F::IS_V32) {
                        const float scale = __shfl_sync(0xffffffff, v32_scales[local_row], tile_idx*64 / F::QUANT_TILE_SIZE, KV_GROUP_SIZE);
                        value = cvt_fp8x8_bf16x8(*reinterpret_cast<const fp8x8*>(&word), scale);
                    } else {
                        const int row = local_row*KV_NUM_GROUPS + group_idx;
                        const int group = (tile_idx*64 + idx_in_group*8) / F::QUANT_TILE_SIZE;
                        const auto scale = __bfloat162bfloat162(plan.scales[buf][row][group]);
                        if constexpr (F::IS_FP4)
                            value = cvt_fp4x8_bf16x8(word, scale);
                        else
                            value = cvt_fp8x8_bf16x8(*reinterpret_cast<const fp8x8*>(&word), scale);
                    }
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&value);
                } else {
                    *reinterpret_cast<uint4*>(dst) = rope[local_row];
                }
            }
        }
        fence_view_async_shared();
        plan.bar_k_ready[buf][half].arrive();
    }

    // Valid mask
    // NOTE: The buffer being free implies that the masking of its previous block has finished
    if (idx_in_group == 0) {
        CUTE_UNROLL
        for (int local_row = 0; local_row < KV_ROWS; ++local_row)
            plan.is_kv_valid[buf][local_row*KV_NUM_GROUPS + group_idx] = is_token_valid[local_row];
        plan.bar_is_kv_valid_ready[buf].arrive();
    }
}

static __device__ __forceinline__ void devfunc(const SparseAttnDecodeParams &params, int num_splits) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)) || (defined(__CLION_IDE__) || defined(__VSCODE_IDE__))
    const unsigned warpgroup_idx = cutlass::canonical_warp_group_idx();
    const int idx_in_warpgroup = threadIdx.x % 128;

    extern __shared__ char wksp_buf[];
    SharedMemoryPlan &plan = *reinterpret_cast<SharedMemoryPlan*>(wksp_buf);

    Math::init_barriers(plan);

    if (warpgroup_idx < NUM_MATH_WARPGROUPS) {
        if constexpr (NUM_MATH_WARPGROUPS == 2) {
            // Budget all three warpgroups together: 2 * math_regs + producer_regs
            // is 504 registers per lane, below the SM's 512-register aggregate.
            cutlass::arch::warpgroup_reg_alloc<192>();
        }
        typename Math::Phases phases;
        CUTE_NO_UNROLL
        for (int query = blockIdx.x; query < params.b * params.s_q; query += gridDim.x) {
            const int num_blocks = query_tiles(params, query, num_splits).count;
            const int batch = query / params.s_q, seq = query % params.s_q;
            typename Math::Output output;
            if constexpr (SPLIT) {
                if (threadIdx.x == 0 && seq == 0 && blockIdx.y == 0) {
                    params.num_splits_ptr[batch] = batch * num_splits;
                    if (batch == params.b - 1) params.num_splits_ptr[batch + 1] = params.b * num_splits;
                }
                const int split = batch * num_splits + blockIdx.y;
                output = {
                    params.o_accum + int64_t(split)*params.stride_o_accum_split + seq*params.stride_o_accum_s_q,
                    params.stride_o_accum_h_q,
                    params.lse_accum + int64_t(split)*params.stride_lse_accum_split + seq*params.stride_lse_accum_s_q
                };
            } else {
                output = {
                    params.out + int64_t(batch)*params.stride_o_b + int64_t(seq)*params.stride_o_s_q,
                    params.stride_o_h_q,
                    params.lse + int64_t(batch)*params.stride_lse_b + seq*params.stride_lse_s_q
                };
            }
            Math::compute(plan, phases, warpgroup_idx, num_blocks, params.sm_scale_div_log2, params.attn_sink, output);
        }
    } else {
        // Producer warpgroup
        if constexpr (NUM_MATH_WARPGROUPS == 2) cutlass::arch::warpgroup_reg_dealloc<120>();

        int free_phases = (1 << NUM_MATH_WARPGROUPS) - 1;    // Bit b: the phase to wait on bar_k_free[b][*]
        int q_free_phase = 0;
        bool is_first_query = true;

        CUTE_NO_UNROLL
        for (int s_q_idx = blockIdx.x; s_q_idx < params.b * params.s_q; s_q_idx += gridDim.x) {
            const auto tiles = query_tiles(params, s_q_idx, num_splits);

            // Q is free once all math warpgroups have issued their last QK of the previous query
            if (!is_first_query) {
                plan.bar_q_free.wait(q_free_phase);
                q_free_phase ^= 1;
            }
            is_first_query = false;
            const bf16* q = params.q + int64_t(s_q_idx / params.s_q)*params.stride_q_b
                + int64_t(s_q_idx % params.s_q)*params.stride_q_s_q;
            Math::load_q(plan, q, params.stride_q_h_q, idx_in_warpgroup);

            const int group_idx = idx_in_warpgroup / KV_GROUP_SIZE;
            auto fetch_indices = [&](int block_idx, int (&tokens)[KV_ROWS]) {
                const int tile = tiles.begin + block_idx;
                const bool extra = tile >= tiles.main_tiles;
                load_indices(params, s_q_idx, tile - (extra ? tiles.main_tiles : 0), extra,
                             extra ? tiles.extra_length : tiles.main_length, group_idx, tokens);
            };
            int tokens[KV_ROWS];
            if (tiles.count > 0) fetch_indices(0, tokens);
            CUTE_NO_UNROLL
            for (int block_idx = 0; block_idx < tiles.count; ++block_idx) {
                // Prefetch the next block's indices so its gather does not wait on them.
                int next_tokens[KV_ROWS] = {};
                if (block_idx + 1 < tiles.count) fetch_indices(block_idx + 1, next_tokens);
                const int buf = block_idx % NUM_MATH_WARPGROUPS;
                const bool extra = tiles.begin + block_idx >= tiles.main_tiles;
                const int phase = (free_phases >> buf) & 1;
                if constexpr (MODEL_TYPE == EXTRA_MODEL_TYPE) {
                    load_kv_block<Format>(params, plan, tokens, extra, buf, phase, idx_in_warpgroup);
                } else if (extra) {
                    load_kv_block<ExtraFormat>(params, plan, tokens, true, buf, phase, idx_in_warpgroup);
                } else {
                    load_kv_block<Format>(params, plan, tokens, false, buf, phase, idx_in_warpgroup);
                }
                CUTE_UNROLL
                for (int i = 0; i < KV_ROWS; ++i) tokens[i] = next_tokens[i];
                free_phases ^= 1 << buf;
            }
        }
    }
#else
    if (cute::thread0()) {
        CUTE_INVALID_CONTROL_PATH("This kernel only supports sm90");
    }
#endif
}

};

template<typename Kernel>
__global__ void __launch_bounds__(Kernel::NUM_THREADS, Kernel::CTAS_PER_SM, 1)
sparse_attn_decode_etap_kernel(__grid_constant__ const SparseAttnDecodeParams params, int num_splits) {
    Kernel::devfunc(params, num_splits);
}

template<ModelType MODEL_TYPE, ModelType EXTRA_MODEL_TYPE, int H, bool SPLIT, bool ALIGNED_V32>
void launch_etap_decode(const SparseAttnDecodeParams& params, int num_splits) {
    using Kernel = EtapDecodeKernel<MODEL_TYPE, EXTRA_MODEL_TYPE, H, SPLIT, ALIGNED_V32>;
    auto kernel = &sparse_attn_decode_etap_kernel<Kernel>;
    constexpr size_t smem_size = sizeof(typename Kernel::SharedMemoryPlan);
    KU_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    const int query_ctas = std::min(params.b * params.s_q, (params.num_sm*Kernel::CTAS_PER_SM + num_splits - 1) / num_splits);
    kernel<<<dim3(query_ctas, num_splits), Kernel::NUM_THREADS, smem_size, params.stream>>>(params, num_splits);
    KU_CHECK_KERNEL_LAUNCH();
}

void run_etap_decode(const SparseAttnDecodeParams& params, int num_splits) {
    auto launch = [&]<ModelType MODEL_TYPE, ModelType EXTRA_MODEL_TYPE, int H, bool ALIGNED_V32>() {
        if (num_splits > 1) launch_etap_decode<MODEL_TYPE, EXTRA_MODEL_TYPE, H, true, ALIGNED_V32>(params, num_splits);
        else launch_etap_decode<MODEL_TYPE, EXTRA_MODEL_TYPE, H, false, ALIGNED_V32>(params, 1);
    };
    auto dispatch_heads = [&]<ModelType MODEL_TYPE, ModelType EXTRA_MODEL_TYPE = MODEL_TYPE, bool ALIGNED_V32 = false>() {
        if (params.h_q == 8) launch.template operator()<MODEL_TYPE, EXTRA_MODEL_TYPE, 8, ALIGNED_V32>();
        else if (params.h_q == 16) launch.template operator()<MODEL_TYPE, EXTRA_MODEL_TYPE, 16, ALIGNED_V32>();
        else {
            KU_ASSERT(params.h_q == 32);
            launch.template operator()<MODEL_TYPE, EXTRA_MODEL_TYPE, 32, ALIGNED_V32>();
        }
    };
    if (params.model_type == ModelType::V4) dispatch_heads.template operator()<ModelType::V4>();
    else if (params.model_type == ModelType::V41) {
        if (params.extra_model_type == ModelType::V41_FP4)
            dispatch_heads.template operator()<ModelType::V41, ModelType::V41_FP4>();
        else {
            KU_ASSERT(params.extra_model_type == ModelType::V41);
            dispatch_heads.template operator()<ModelType::V41>();
        }
    }
    else {
        KU_ASSERT(params.model_type == ModelType::V32);
        // Specialize V3.2 so the nine K tiles share a branch-free vector load path.
        if (etap_pages_aligned(params.kv, params.stride_kv_block) &&
            etap_pages_aligned(params.extra_kv, params.stride_extra_kv_block))
            dispatch_heads.template operator()<ModelType::V32, ModelType::V32, true>();
        else
            dispatch_heads.template operator()<ModelType::V32>();
    }
}

}  // namespace legacy::sm90::decode::sparse
