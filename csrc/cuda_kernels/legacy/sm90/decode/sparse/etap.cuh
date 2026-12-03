#pragma once

#include <cute/tensor.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <kerutils/kerutils.cuh>

#include "etap.h"
#include "components/dequant.h"
#include "cuda_kernels/kv_cache_format.h"

#include "cuda_kernels/legacy/utils.h"
#include "../../helpers.h"

namespace legacy::sm90::decode::sparse {

using namespace cute;

// ETAP (transposed attention) for h_q = 8 / 16 / 32 and D_QK = 512 / 576. Keys
// sit on the WGMMA M dim and heads on the N dim, so small head counts need no
// padding:
//   S^T [64 keys x H] = K Q^T,    O^T [512 x H] = V^T P^T
// V is the first 512 dims of every KV row, so for D_QK = 576 the trailing RoPE
// tile only enters the QK GEMM.
// One producer gathers and dequantizes paged KV. Each math warpgroup owns
// a KV buffer and an online softmax state; two groups merge in the epilogue.
// V4 with eight heads uses one math group so two CTAs can reside on each SM.
// SplitKV keeps partial outputs and log2 LSE in FP32 for the shared combine.
template<ModelType MODEL_TYPE, ModelType EXTRA_MODEL_TYPE, int H, bool SPLIT, bool ALIGNED_KV = true>
struct EtapDecodeKernel {

static_assert(H == 8 || H == 16 || H == 32);
static_assert(MODEL_TYPE == ModelType::V4 || MODEL_TYPE == ModelType::V32 || MODEL_TYPE == ModelType::V41);
static_assert(is_valid_kv_format_pair(MODEL_TYPE, EXTRA_MODEL_TYPE));
using Format = KVCacheFormat<MODEL_TYPE>;
using ExtraFormat = KVCacheFormat<EXTRA_MODEL_TYPE>;
static constexpr int D_QK = Format::D_QK;
static constexpr int SCALE_SLOTS = std::max(8, std::max(Format::NUM_SCALES_EACH_TOKEN, ExtraFormat::NUM_SCALES_EACH_TOKEN));
static constexpr int D_V = 512;
static constexpr int NUM_KTILES = D_QK/64;         // 64-element tiles along d_qk (8 or 9)
static constexpr int HALF_KTILES = NUM_KTILES/2;   // Tiles in the first half of a KV buffer; the
                                                   // second half also holds the trailing RoPE tile.
static constexpr int B_TOPK = 64;
static constexpr int CTAS_PER_SM = etap_decode_ctas_per_sm(MODEL_TYPE, H);
static constexpr int NUM_MATH_WARPGROUPS = 2 / CTAS_PER_SM;
static constexpr int NUM_THREADS = 128*(NUM_MATH_WARPGROUPS + 1);
static constexpr int OUTPUT_DIMS = D_V / NUM_MATH_WARPGROUPS;
static constexpr float MAX_INIT_VAL = -1e30;
static constexpr int NUM_COLS = H/4;      // Head columns held by each thread of a 64xH accumulator
static constexpr int O_LD = D_V + 8;      // Padded row stride of the output staging tile

template<int NUM_TILES>
using SmemLayoutKTiles = decltype(coalesce(tile_to_shape(
    GMMA::Layout_SW128_Atom<bf16, GMMA::Major::K>{},
    Shape<Int<B_TOPK>, Int<64*NUM_TILES>>{},
    Step<_1, _2>{}
), Shape<_1, _1>{}));

using SmemLayoutQ = decltype(coalesce(tile_to_shape(
    GMMA::Layout_K_SW128_Atom<bf16>{},
    Shape<Int<H>, Int<D_QK>>{},
    Step<_1, _2>{}
), Shape<_1, _1>{}));
using SmemLayoutK = SmemLayoutKTiles<D_QK/64>;
// V^T over half of the value dims, i.e. an MN-major view of 4 K tiles
using SmemLayoutHalfVt = decltype(composition(
    SmemLayoutKTiles<D_V/64/2>{},
    Layout<Shape<Int<D_V/2>, Int<B_TOPK>>, Stride<Int<B_TOPK>, _1>>{}
));
// P^T is the K-major B operand of the PV GEMM: [head][key]
using SmemLayoutP = decltype(coalesce(tile_to_shape(
    GMMA::Layout_K_SW128_Atom<bf16>{},
    Shape<Int<H>, Int<B_TOPK>>{}
), Shape<_1, _1>{}));
using SmemLayoutPTransposed = decltype(composition(
    SmemLayoutP{},
    Layout<Shape<Int<B_TOPK>, Int<H>>, Stride<Int<H>, _1>>{}
));
// O [head][dim] with a padded row stride, viewed as (dim, head)
using SmemLayoutOTransposed = Layout<Shape<Int<OUTPUT_DIMS>, Int<H>>, Stride<_1, Int<O_LD>>>;

// fp32 elements of half of a warpgroup's O^T accumulator
static constexpr int HALF_O = D_V/2*H/128;

struct SharedMemoryPlan {
    array_aligned<bf16, cosize_v<SmemLayoutQ>, 1024> q;
    array_aligned<bf16, cosize_v<SmemLayoutK>, 1024> k[NUM_MATH_WARPGROUPS];
    array_aligned<bf16, cosize_v<SmemLayoutP>, 1024> p[NUM_MATH_WARPGROUPS];
    union {
        float exchange[HALF_O*128];     // Half of a partial O^T, indexed [elem][thread]
        bf16 o[H*O_LD];
    } epilogue;
    float col_max[NUM_MATH_WARPGROUPS][4][H];             // Per-warp column max of the current block, [WG][warp][head]
    float col_sum[NUM_MATH_WARPGROUPS][4][H], final_max[NUM_MATH_WARPGROUPS][H];
    bool is_kv_valid[NUM_MATH_WARPGROUPS][B_TOPK];
    __nv_bfloat16 scales[NUM_MATH_WARPGROUPS][B_TOPK][SCALE_SLOTS];
    // [buffer][half]: half 0 / 1 holds value dims [0, 256) / [256, 512)
    transac_bar_t bar_q_ready, bar_q_free, bar_k_ready[NUM_MATH_WARPGROUPS][2], bar_k_free[NUM_MATH_WARPGROUPS][2], bar_is_kv_valid_ready[NUM_MATH_WARPGROUPS], bar_epilogue;
};
static_assert(sizeof(SharedMemoryPlan::k[0]) == B_TOPK*D_QK*sizeof(bf16));

// Tiles of the first ([0, HALF_KTILES)) and second ([HALF_KTILES, NUM_KTILES)) half of a
// KV buffer. The math warpgroup releases each half after the matching half of the PV,
// so the producer can refill it while the other half is still in use.
static constexpr int k_half_begin(int half) { return half ? HALF_KTILES : 0; }
static constexpr int k_half_end(int half) { return half ? NUM_KTILES : HALF_KTILES; }

using TiledMMA_QK = decltype(make_tiled_mma(
    SM90::GMMA::ss_op_selector<bf16, bf16, float, Shape<_64, Int<H>, _16>, GMMA::Major::K, GMMA::Major::K>(),
    Layout<Shape<_1, _1, _1>>{}
));

using TiledMMA_PV = decltype(make_tiled_mma(
    SM90::GMMA::ss_op_selector<bf16, bf16, float, Shape<_64, Int<H>, _16>, GMMA::Major::MN, GMMA::Major::K>(),
    Layout<Shape<_1, _1, _1>>{}
));

// Transposing stmatrix for a 64xH accumulator; a warp holds 16 x H of it.
using STSM_T = std::conditional_t<H == 8, SM90_U16x4_STSM_T, SM90_U16x8_STSM_T>;

enum NamedBarriers : uint32_t {
    wg0_sync = 0,
    wg1_sync = 1,
    producer_sync = 2
};

static __device__ __forceinline__ void sync_epilogue(SharedMemoryPlan& plan, int& phase) {
    // A phase-tracked barrier orders both directions of the exchange and its
    // reuse as output staging, including across persistent query iterations.
    if constexpr (NUM_MATH_WARPGROUPS == 1) {
        NamedBarrier(128, NamedBarriers::wg0_sync).arrive_and_wait_unaligned();
    } else {
        plan.bar_epilogue.arrive();
        plan.bar_epilogue.wait(phase);
        phase ^= 1;
    }
}

// Head column of the s-th column slot of this thread in a 64xH accumulator
static __device__ __forceinline__ int get_col(int s, int idx_in_warpgroup) {
    return 8*(s/2) + (idx_in_warpgroup%4)*2 + (s&1);
}

// Column slot of the i-th element of this thread in an mxH accumulator
static __device__ __forceinline__ constexpr int get_col_slot(int i) {
    return (i % (H/2))/4*2 + (i&1);
}

static __device__ __forceinline__ int key_length(const SparseAttnDecodeParams &params, int query, bool extra) {
    const int width = extra ? params.extra_topk : params.topk;
    const int* lengths = extra ? params.extra_topk_length : params.topk_length;
    return lengths ? min(width, max(0, __ldg(lengths + query / params.s_q))) : width;
}

static __device__ __forceinline__ int tile_begin(const SparseAttnDecodeParams &params, int query, int num_splits) {
    const int tiles = ku::ceil_div(key_length(params, query, false), int(B_TOPK))
                    + ku::ceil_div(key_length(params, query, true), int(B_TOPK));
    return min(tiles, int(blockIdx.y) * ku::ceil_div(tiles, num_splits));
}

static __device__ __forceinline__ int num_tiles(const SparseAttnDecodeParams &params, int query, int num_splits) {
    const int tiles = ku::ceil_div(key_length(params, query, false), int(B_TOPK))
                    + ku::ceil_div(key_length(params, query, true), int(B_TOPK));
    const int per_split = ku::ceil_div(tiles, num_splits);
    return max(0, min(per_split, tiles - int(blockIdx.y) * per_split));
}

// Issued by the producer warpgroup; arrives on `bar` once Q is in shared memory
static __device__ __forceinline__ void load_q(const SparseAttnDecodeParams &params, bf16* sq, int s_q_idx, int tid, transac_bar_t &bar) {
    Tensor sQ = make_tensor(make_smem_ptr(sq), SmemLayoutQ{});
    const bf16* q = params.q + int64_t(s_q_idx / params.s_q)*params.stride_q_b + int64_t(s_q_idx % params.s_q)*params.stride_q_s_q;
    if (params.stride_q_b % 8 == 0 && params.stride_q_s_q % 8 == 0 && params.stride_q_h_q % 8 == 0 && (reinterpret_cast<uintptr_t>(params.q) & 15) == 0) {
        CUTE_UNROLL
        for (int i = tid; i < H*(D_QK/8); i += 128) {
            int row = i / (D_QK/8), col = (i % (D_QK/8))*8;
            uint32_t dst = cute::cast_smem_ptr_to_uint(&sQ(row, col));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(q + row*params.stride_q_h_q + col));
        }
        cutlass::arch::cpasync_barrier_arrive_noinc((uint64_t*)(&bar));
    } else {
        for (int i = tid; i < H*D_QK; i += 128) {
            sQ(i / D_QK, i % D_QK) = q[(i / D_QK)*params.stride_q_h_q + i % D_QK];
        }
        fence_view_async_shared();
        bar.arrive();
    }
}

template<typename F>
static __device__ __forceinline__ void load_kv_block(
    const SparseAttnDecodeParams& params, SharedMemoryPlan& plan, int query,
    int rel_tile, bool extra, int buf, int phase, int idx_in_warpgroup
) {
    constexpr int GROUP_SIZE = 8, NUM_GROUPS = 128/GROUP_SIZE;
    constexpr int NUM_ROWS_PER_GROUP = B_TOPK / NUM_GROUPS;
    constexpr int ROW_BYTES = F::IS_INTERLEAVED ? F::BYTES_PER_TOKEN : F::TMA_K_STRIDE;
    constexpr int SCALE_ROW_BYTES = F::NUM_SCALES_EACH_TOKEN * F::SCALE_BYTES;
    constexpr int ROPE_OFFSET = F::QUANT_BYTES + (F::IS_V32 ? SCALE_ROW_BYTES : 0);
    constexpr int QUANT_DIMS = F::D_FP8 + F::D_FP4;
    constexpr int PACKED_BYTES = F::IS_FP4 ? 4 : 8;
    constexpr int RAW_ROW_BYTES = PACKED_BYTES * GROUP_SIZE;
    const int idx_in_group = idx_in_warpgroup % GROUP_SIZE;
    const int group_idx = idx_in_warpgroup / GROUP_SIZE;
    const int batch = query / params.s_q, seq = query % params.s_q;
    const int topk_length = key_length(params, query, extra);
    bf16* my_sKV_base = &(make_tensor(make_smem_ptr(plan.k[0].data()), SmemLayoutKTiles<1>{})(group_idx, idx_in_group*8));
    const int page_size = extra ? params.extra_page_block_size : params.page_block_size;
    const int num_pages = extra ? params.extra_num_blocks : params.num_blocks;
    const int page_stride = extra ? params.stride_extra_kv_block : params.stride_kv_block;
    const auto* cache = reinterpret_cast<const uint8_t*>(extra ? params.extra_kv : params.kv);
    const int* indices = extra ? params.extra_indices : params.indices;
    const int64_t indices_row = int64_t(batch)*(extra ? params.stride_extra_indices_b : params.stride_indices_b)
        + int64_t(seq)*(extra ? params.stride_extra_indices_s_q : params.stride_indices_s_q);
    const uint8_t* rows[NUM_ROWS_PER_GROUP];
    const uint8_t* scales[NUM_ROWS_PER_GROUP];
    bool is_token_valid[NUM_ROWS_PER_GROUP];
    CUTE_UNROLL
    for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
        const int offs = rel_tile*B_TOPK + local_row*NUM_GROUPS + group_idx;
        const int t = offs < topk_length ? __ldg(indices + indices_row + offs) : -1;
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

    if constexpr (NUM_MATH_WARPGROUPS == 2 || !ALIGNED_KV) plan.bar_k_free[buf][0].wait(phase);
    // Scale groups are 128 / 64 / 32 / 16 elements for V3.2 / V4 / V4.1 FP8 / FP4.
    CUTE_UNROLL
    for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
        CUTE_UNROLL
        for (int scale_idx = idx_in_group; scale_idx < QUANT_DIMS / F::QUANT_TILE_SIZE; scale_idx += GROUP_SIZE) {
            __nv_bfloat16 scale = __float2bfloat16(0.f);
            if (is_token_valid[local_row]) {
                if constexpr (F::IS_V32) {
                    float value;
                    const auto* src = scales[local_row] + scale_idx*sizeof(float);
                    if ((reinterpret_cast<uintptr_t>(src) & 3) == 0)
                        value = __ldg(reinterpret_cast<const float*>(src));
                    else
                        memcpy(&value, src, sizeof(float));
                    scale = __float2bfloat16(value);
                } else if constexpr (F::IS_FP4) {
                    __nv_fp8_e4m3 value;
                    value.__x = scales[local_row][scale_idx];
                    scale = __float2bfloat16(float(value));
                } else {
                    const uint16_t value = scales[local_row][scale_idx];
                    // Preserve ue8m0's subnormal minimum and NaN code without FP32 FTZ.
                    scale = __ushort_as_bfloat16(value == 0 ? 0x0040 : (value == 255 ? 0x7fc0 : value << 7));
                }
            }
            plan.scales[buf][local_row*NUM_GROUPS + group_idx][scale_idx] = scale;
        }
    }

    CUTE_UNROLL
    for (int half = 0; half < 2; ++half) {
        if constexpr (NUM_MATH_WARPGROUPS == 1 && ALIGNED_KV) {
            uint2 raw[HALF_KTILES][NUM_ROWS_PER_GROUP];
            uint4 rope[NUM_ROWS_PER_GROUP];
            CUTE_UNROLL
            for (int tile_idx = k_half_begin(half); tile_idx < k_half_end(half); ++tile_idx) {
                CUTE_UNROLL
                for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                    const int col = tile_idx*64 + idx_in_group*8;
                    if (col < QUANT_DIMS) {
                        uint2 value{};
                        const auto* src = rows[local_row] + col;
                        if (is_token_valid[local_row])
                            value = __ldg(reinterpret_cast<const uint2*>(src));
                        raw[tile_idx - k_half_begin(half)][local_row] = value;
                    } else {
                        uint4 value{};
                        const auto* src = rows[local_row] + ROPE_OFFSET + (col - QUANT_DIMS)*2;
                        if (is_token_valid[local_row])
                            value = __ldg(reinterpret_cast<const uint4*>(src));
                        rope[local_row] = value;
                    }
                }
            }
            // Prefetch before waiting for the consumer; each scale group is
            // contained in one warp, so scale exchange needs only a warp sync.
            plan.bar_k_free[buf][half].wait(phase);
            __syncwarp();
            CUTE_UNROLL
            for (int tile_idx = k_half_begin(half); tile_idx < k_half_end(half); ++tile_idx) {
                CUTE_UNROLL
                for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                    auto* dst = my_sKV_base + tile_idx*B_TOPK*64 + local_row*NUM_GROUPS*64;
                    if (tile_idx*64 < QUANT_DIMS) {
                        const int row = local_row*NUM_GROUPS + group_idx;
                        const auto scale = plan.scales[buf][row][tile_idx*64 / F::QUANT_TILE_SIZE];
                        const auto& word = raw[tile_idx - k_half_begin(half)][local_row];
                        bf16x8 value = cvt_fp8x8_bf16x8(*reinterpret_cast<const fp8x8*>(&word), __bfloat162bfloat162(scale));
                        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&value);
                    } else {
                        *reinterpret_cast<uint4*>(dst) = rope[local_row];
                    }
                }
            }
        } else {
            if (half == 1) plan.bar_k_free[buf][half].wait(phase);
            // Stage each packed tile inside its larger BF16 destination.
            // This avoids a separate raw buffer, which would exceed SM90's
            // shared-memory budget for H=32, D=576.
            CUTE_UNROLL
            for (int tile_idx = k_half_begin(half); tile_idx < k_half_end(half); ++tile_idx) {
                CUTE_UNROLL
                for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                    const int row = local_row*NUM_GROUPS + group_idx;
                    const int col = tile_idx*64 + idx_in_group*8;
                    const bool valid = is_token_valid[local_row];
                    if (col < QUANT_DIMS) {
                        auto* dst = reinterpret_cast<uint8_t*>(plan.k[buf].data() + tile_idx*B_TOPK*64) + row*RAW_ROW_BYTES + idx_in_group*PACKED_BYTES;
                        const auto* src = rows[local_row] + col / (F::IS_FP4 ? 2 : 1);
                        if ((reinterpret_cast<uintptr_t>(src) & (PACKED_BYTES - 1)) == 0) {
                            asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;" ::
                                "r"(cute::cast_smem_ptr_to_uint(dst)), "l"(src), "n"(PACKED_BYTES), "r"(valid ? PACKED_BYTES : 0));
                        } else {
                            using Raw = std::conditional_t<F::IS_FP4, uint32_t, uint64_t>;
                            Raw raw = 0;
                            if (valid) memcpy(&raw, src, sizeof(raw));
                            *reinterpret_cast<Raw*>(dst) = raw;
                        }
                    } else {
                        auto* dst = my_sKV_base + buf*B_TOPK*D_QK + tile_idx*B_TOPK*64 + local_row*NUM_GROUPS*64;
                        const auto* src = rows[local_row] + ROPE_OFFSET + (col - QUANT_DIMS)*2;
                        if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
                            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                                "r"(cute::cast_smem_ptr_to_uint(dst)), "l"(src), "r"(valid ? 16 : 0));
                        } else {
                            uint4 value{};
                            if (valid) memcpy(&value, src, sizeof(value));
                            *reinterpret_cast<uint4*>(dst) = value;
                        }
                    }
                }
            }
            asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
            NamedBarrier(128, NamedBarriers::producer_sync).arrive_and_wait_unaligned();
            CUTE_UNROLL
            for (int tile_idx = k_half_begin(half); tile_idx < k_half_end(half); ++tile_idx) {
                if (tile_idx*64 < QUANT_DIMS) {
                    bf16x8 values[NUM_ROWS_PER_GROUP];
                    CUTE_UNROLL
                    for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                        const int row = local_row*NUM_GROUPS + group_idx;
                        const auto* src = reinterpret_cast<const uint8_t*>(plan.k[buf].data() + tile_idx*B_TOPK*64) + row*RAW_ROW_BYTES + idx_in_group*PACKED_BYTES;
                        const auto scale = plan.scales[buf][row][(tile_idx*64 + idx_in_group*8) / F::QUANT_TILE_SIZE];
                        if constexpr (F::IS_FP4)
                            values[local_row] = cvt_fp4x8_bf16x8(*reinterpret_cast<const uint32_t*>(src), __bfloat162bfloat162(scale));
                        else
                            values[local_row] = cvt_fp8x8_bf16x8(*reinterpret_cast<const fp8x8*>(src), __bfloat162bfloat162(scale));
                    }
                    // Every producer must finish reading the packed tile
                    // before any lane overwrites it with the larger BF16 tile.
                    NamedBarrier(128, NamedBarriers::producer_sync).arrive_and_wait_unaligned();
                    CUTE_UNROLL
                    for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row) {
                        auto* dst = my_sKV_base + buf*B_TOPK*D_QK + tile_idx*B_TOPK*64 + local_row*NUM_GROUPS*64;
                        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&values[local_row]);
                    }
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
        for (int local_row = 0; local_row < NUM_ROWS_PER_GROUP; ++local_row)
            plan.is_kv_valid[buf][local_row*NUM_GROUPS + group_idx] = is_token_valid[local_row];
        plan.bar_is_kv_valid_ready[buf].arrive();
    }
}

static __device__ __forceinline__ void devfunc(const SparseAttnDecodeParams &params, int num_splits) {
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)) || (defined(__CLION_IDE__) || defined(__VSCODE_IDE__))
    const int warpgroup_idx = cutlass::canonical_warp_group_idx();
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int idx_in_warpgroup = threadIdx.x % 128;

    extern __shared__ char wksp_buf[];
    SharedMemoryPlan &plan = *reinterpret_cast<SharedMemoryPlan*>(wksp_buf);

    if (warp_idx == 0 && elect_one_sync()) {
        CUTE_UNROLL
        for (int buf = 0; buf < NUM_MATH_WARPGROUPS; ++buf) {
            CUTE_UNROLL
            for (int half = 0; half < 2; ++half) {
                plan.bar_k_ready[buf][half].init(128);
                plan.bar_k_free[buf][half].init(128);
            }
            plan.bar_is_kv_valid_ready[buf].init(16);
        }
        plan.bar_q_ready.init(128);
        plan.bar_q_free.init(128*NUM_MATH_WARPGROUPS);
        plan.bar_epilogue.init(128*NUM_MATH_WARPGROUPS);
        fence_barrier_init();
    }
    __syncthreads();

    if (warpgroup_idx == 0 || (NUM_MATH_WARPGROUPS == 2 && warpgroup_idx == 1)) {
        if constexpr (NUM_MATH_WARPGROUPS == 2) {
            // Budget all three warpgroups together: 2 * math_regs + producer_regs
            // is 504 registers per lane, below the SM's 512-register aggregate.
            if constexpr (H == 32) cutlass::arch::warpgroup_reg_alloc<200>();
            else if constexpr (H == 8) cutlass::arch::warpgroup_reg_alloc<192>();
            else cutlass::arch::warpgroup_reg_dealloc<160>();
        }
        const int lane_idx = threadIdx.x % 32;
        const int warp_in_wg = idx_in_warpgroup / 32;
        const int row0 = get_AorC_row_idx(0, idx_in_warpgroup);
        const int row1 = get_AorC_row_idx(1, idx_in_warpgroup);
        const uint32_t wg_sync = warpgroup_idx ? NamedBarriers::wg1_sync : NamedBarriers::wg0_sync;
        Tensor sQ = make_tensor(make_smem_ptr(plan.q.data()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(plan.k[warpgroup_idx].data()), SmemLayoutK{});
        Tensor sP = make_tensor(make_smem_ptr(plan.p[warpgroup_idx].data()), SmemLayoutP{});
        Tensor sPt = make_tensor(make_smem_ptr(plan.p[warpgroup_idx].data()), SmemLayoutPTransposed{});
        Tensor rO = partition_fragment_C(TiledMMA_PV{}, Shape<Int<D_V>, Int<H>>{});
        Tensor rS = partition_fragment_C(TiledMMA_QK{}, Shape<Int<B_TOPK>, Int<H>>{});
        Tensor rP = make_fragment_like<bf16>(rS);

        int k_phase = 0, q_phase = 0, epilogue_phase = 0;
        CUTE_NO_UNROLL
        for (int s_q_idx = blockIdx.x; s_q_idx < params.b * params.s_q; s_q_idx += gridDim.x) {
            const int num_blocks = num_tiles(params, s_q_idx, num_splits);
            const int batch = s_q_idx / params.s_q, seq = s_q_idx % params.s_q;
            const int split = batch * num_splits + blockIdx.y;
            if constexpr (SPLIT) {
                if (threadIdx.x == 0 && seq == 0 && blockIdx.y == 0) {
                    params.num_splits_ptr[batch] = batch * num_splits;
                    if (batch == params.b - 1) params.num_splits_ptr[batch + 1] = params.b * num_splits;
                }
            }
            float rM[NUM_COLS], rL[NUM_COLS];
            CUTE_UNROLL
            for (int s = 0; s < NUM_COLS; ++s) {
                rM[s] = MAX_INIT_VAL;
                rL[s] = 0.0f;
            }
            cute::fill(rO, 0.0f);

            plan.bar_q_ready.wait(q_phase);
            q_phase ^= 1;
            if (warpgroup_idx >= num_blocks)
                plan.bar_q_free.arrive();

            CUTE_NO_UNROLL
            for (int block_idx = warpgroup_idx; block_idx < num_blocks; block_idx += NUM_MATH_WARPGROUPS) {
                // S^T = K Q^T
                CUTE_UNROLL
                for (int half = 0; half < 2; ++half) {
                    plan.bar_k_ready[warpgroup_idx][half].wait(k_phase);
                    CUTE_UNROLL
                    for (int tile_idx = k_half_begin(half); tile_idx < k_half_end(half); ++tile_idx) {
                        Tensor sK_tile = flat_divide(sK, Tile<Int<B_TOPK>, _64>{})(_, _, _0{}, tile_idx);
                        Tensor sQ_tile = flat_divide(sQ, Tile<Int<H>, _64>{})(_, _, _0{}, tile_idx);
                        gemm_ss(tile_idx == 0, TiledMMA_QK{}, sK_tile, sQ_tile, rS, idx_in_warpgroup);
                    }
                }
                warpgroup_commit_batch();
                warpgroup_wait<0>();
                if (block_idx + NUM_MATH_WARPGROUPS >= num_blocks)
                    plan.bar_q_free.arrive();

                // Mask invalid keys (rows), scale, and reduce the column max over the 4 warps
                plan.bar_is_kv_valid_ready[warpgroup_idx].wait(k_phase);
                const bool is_valid0 = plan.is_kv_valid[warpgroup_idx][row0];
                const bool is_valid1 = plan.is_kv_valid[warpgroup_idx][row1];
                const float scale = params.sm_scale_div_log2;
                CUTE_UNROLL
                for (int s = 0; s < NUM_COLS; ++s) {
                    int i = (s/2)*4 + (s&1);
                    rS(i) = is_valid0 ? rS(i)*scale : -INFINITY;
                    rS(i+2) = is_valid1 ? rS(i+2)*scale : -INFINITY;
                    float cur_max = max(rS(i), rS(i+2));
                    cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 4));
                    cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 8));
                    cur_max = max(cur_max, __shfl_xor_sync(0xffffffff, cur_max, 16));
                    if (lane_idx < 4)
                        plan.col_max[warpgroup_idx][warp_in_wg][get_col(s, idx_in_warpgroup)] = cur_max;
                }
                NamedBarrier(128, wg_sync).arrive_and_wait_unaligned();

                float scale_for_o[NUM_COLS];
                CUTE_UNROLL
                for (int s = 0; s < NUM_COLS; ++s) {
                    const int col = get_col(s, idx_in_warpgroup);
                    float new_max = rM[s];
                    CUTE_UNROLL
                    for (int w = 0; w < 4; ++w)
                        new_max = max(new_max, plan.col_max[warpgroup_idx][w][col]);
                    scale_for_o[s] = exp2f(rM[s] - new_max);
                    rM[s] = new_max;

                    int i = (s/2)*4 + (s&1);
                    float p0 = exp2f(rS(i) - new_max), p1 = exp2f(rS(i+2) - new_max);
                    rL[s] = rL[s]*scale_for_o[s] + (p0 + p1);
                    rP(i) = (bf16)p0;
                    rP(i+2) = (bf16)p1;
                }

                // Save P^T (the previous PV has finished reading it), rescale O^T
                {
                    auto r2s_copy = make_tiled_copy_C(Copy_Atom<STSM_T, bf16>{}, TiledMMA_QK{});
                    ThrCopy thr_copy = r2s_copy.get_slice(idx_in_warpgroup);
                    cute::copy(r2s_copy, thr_copy.retile_S(rP), thr_copy.partition_D(sPt));
                }
                fence_view_async_shared();
                CUTE_UNROLL
                for (int i = 0; i < size(rO); ++i)
                    rO(i) *= scale_for_o[get_col_slot(i)];
                // Also guarantees that all warps have read col_max before it is rewritten
                NamedBarrier(128, wg_sync).arrive_and_wait_unaligned();

                // O^T += V^T P^T, one half of the value dims at a time so that the
                // first half of the buffer is released early
                CUTE_UNROLL
                for (int half = 0; half < 2; ++half) {
                    Tensor sVt = make_tensor(make_smem_ptr(plan.k[warpgroup_idx].data() + half*(B_TOPK*D_V/2)), SmemLayoutHalfVt{});
                    Tensor rO_half = make_tensor(rO.data() + half*HALF_O, partition_fragment_C(TiledMMA_PV{}, Shape<Int<D_V/2>, Int<H>>{}).layout());
                    gemm_ss(false, TiledMMA_PV{}, sVt, sP, rO_half, idx_in_warpgroup);
                    warpgroup_commit_batch();
                }
                warpgroup_wait<1>();
                plan.bar_k_free[warpgroup_idx][0].arrive();
                warpgroup_wait<0>();
                plan.bar_k_free[warpgroup_idx][1].arrive();

                k_phase ^= 1;
            }

            // Reduce L over the threads of this warpgroup holding the same head column
            CUTE_UNROLL
            for (int s = 0; s < NUM_COLS; ++s) {
                rL[s] += __shfl_xor_sync(0xffffffff, rL[s], 4);
                rL[s] += __shfl_xor_sync(0xffffffff, rL[s], 8);
                rL[s] += __shfl_xor_sync(0xffffffff, rL[s], 16);
                if (lane_idx < 4) {
                    plan.col_sum[warpgroup_idx][warp_in_wg][get_col(s, idx_in_warpgroup)] = rL[s];
                    if (warp_in_wg == 0)
                        plan.final_max[warpgroup_idx][get_col(s, idx_in_warpgroup)] = rM[s];
                }
            }
            sync_epilogue(plan, epilogue_phase);

            // Merge the two partial softmax states; own_factors scales this warpgroup's O^T.
            // rO is only indexed with compile-time offsets below, otherwise it would be
            // demoted to local memory.
            float own_factors[NUM_COLS];
            CUTE_UNROLL
            for (int s = 0; s < NUM_COLS; ++s) {
                const int head = get_col(s, idx_in_warpgroup);
                const float m0 = plan.final_max[0][head];
                const float m1 = NUM_MATH_WARPGROUPS == 2 ? plan.final_max[1][head] : m0;
                const float m = max(m0, m1);
                float l0 = 0.0f, l1 = 0.0f;
                CUTE_UNROLL
                for (int w = 0; w < 4; ++w) {
                    l0 += plan.col_sum[0][w][head];
                    if constexpr (NUM_MATH_WARPGROUPS == 2) l1 += plan.col_sum[1][w][head];
                }
                const float scale0 = NUM_MATH_WARPGROUPS == 2 ? exp2f(m0 - m) : 1.f;
                const float scale1 = NUM_MATH_WARPGROUPS == 2 ? exp2f(m1 - m) : 0.f;
                const float l = l0*scale0 + l1*scale1;
                float attn_sink = SPLIT || params.attn_sink == nullptr ? -CUDART_INF_F : params.attn_sink[head]*CUDART_L2E_F;
                float scale_factor = l == 0.0f ? 0.0f : 1.0f / (l + exp2f(attn_sink - m));    // The output should be 0 whatever attn_sink is
                own_factors[s] = (warpgroup_idx == 0 ? scale0 : scale1)*scale_factor;
                if (threadIdx.x < 4) {
                    if constexpr (SPLIT) {
                        params.lse_accum[int64_t(split)*params.stride_lse_accum_split + seq*params.stride_lse_accum_s_q + head]
                            = l == 0.0f ? -CUDART_INF_F : log2f(l) + m;
                    } else {
                        params.lse[int64_t(batch)*params.stride_lse_b + seq*params.stride_lse_s_q + head]
                            = l == 0.0f ? CUDART_INF_F : logf(l) + m*CUDART_LN2_F;
                    }
                }
            }

            using OutputType = std::conditional_t<SPLIT, float, bf16>;
            auto rOb = make_fragment_like<OutputType>(partition_fragment_C(TiledMMA_PV{}, Shape<Int<OUTPUT_DIMS>, Int<H>>{}));
            if constexpr (NUM_MATH_WARPGROUPS == 1) {
                CUTE_UNROLL
                for (int i = 0; i < size(rOb); ++i)
                    rOb(i) = (OutputType)(rO(i)*own_factors[get_col_slot(i)]);
            } else {
                // Each warpgroup keeps half the output and exchanges its peer's half.
                float* exchange = plan.epilogue.exchange;
                auto put_peer_half = [&](auto wg) {
                    constexpr int WG = decltype(wg)::value;
                    CUTE_UNROLL
                    for (int i = 0; i < HALF_O; i += 2) {
                        *reinterpret_cast<float2*>(&exchange[(i/2*128 + idx_in_warpgroup)*2]) =
                            make_float2(rO((WG^1)*HALF_O + i)*own_factors[get_col_slot(i)], rO((WG^1)*HALF_O + i + 1)*own_factors[get_col_slot(i+1)]);
                    }
                };
                auto merge_own_half = [&](auto wg) {
                    constexpr int WG = decltype(wg)::value;
                    CUTE_UNROLL
                    for (int i = 0; i < HALF_O; i += 2) {
                        float2 peer = *reinterpret_cast<const float2*>(&exchange[(i/2*128 + idx_in_warpgroup)*2]);
                        rOb(i) = (OutputType)(rO(WG*HALF_O + i)*own_factors[get_col_slot(i)] + peer.x);
                        rOb(i+1) = (OutputType)(rO(WG*HALF_O + i + 1)*own_factors[get_col_slot(i+1)] + peer.y);
                    }
                };
                if (warpgroup_idx == 1)
                    put_peer_half(Int<1>{});
                sync_epilogue(plan, epilogue_phase);
                if (warpgroup_idx == 0) {
                    merge_own_half(Int<0>{});
                    put_peer_half(Int<0>{});
                }
                sync_epilogue(plan, epilogue_phase);
                if (warpgroup_idx == 1)
                    merge_own_half(Int<1>{});
                sync_epilogue(plan, epilogue_phase);
            }

            if constexpr (SPLIT) {
                // Keep partial outputs in FP32. A BF16 staging conversion here would
                // add another rounding before SplitKV combines the partial results.
                auto coords = TiledMMA_PV{}.get_slice(idx_in_warpgroup).partition_C(
                    make_identity_tensor(Shape<Int<OUTPUT_DIMS>, Int<H>>{}));
                CUTE_UNROLL
                for (int i = 0; i < size(rOb); ++i) {
                    const int dim = warpgroup_idx*OUTPUT_DIMS + get<0>(coords(i));
                    const int head = get<1>(coords(i));
                    params.o_accum[int64_t(split)*params.stride_o_accum_split + seq*params.stride_o_accum_s_q
                        + head*params.stride_o_accum_h_q + dim] = rOb(i);
                }
            } else {
                // O^T -> sO [head][dim], reusing the exchange buffer
                {
                    Tensor sOt = make_tensor(make_smem_ptr(plan.epilogue.o + warpgroup_idx*OUTPUT_DIMS), SmemLayoutOTransposed{});
                    auto r2s_copy = make_tiled_copy_C(Copy_Atom<STSM_T, bf16>{}, TiledMMA_PV{});
                    ThrCopy thr_copy = r2s_copy.get_slice(idx_in_warpgroup);
                    cute::copy(r2s_copy, thr_copy.retile_S(rOb), thr_copy.partition_D(sOt));
                }
                sync_epilogue(plan, epilogue_phase);

                // `out` may be a head slice of a padded buffer, so index through the
                // output strides; the vector path additionally needs 16B-aligned rows.
                // The next query's epilogue only rewrites the buffer after its first
                // epilogue barrier, which both warpgroups reach after this store.
                const bf16* sO = plan.epilogue.o;
                const int64_t out_row = int64_t(batch)*params.stride_o_b + int64_t(seq)*params.stride_o_s_q;
                if ((reinterpret_cast<uintptr_t>(params.out) & 15) == 0 && params.stride_o_b % 8 == 0 && params.stride_o_s_q % 8 == 0 && params.stride_o_h_q % 8 == 0) {
                    for (int i = threadIdx.x; i < H*(D_V/8); i += 128*NUM_MATH_WARPGROUPS) {
                        int head = i / (D_V/8), col = (i % (D_V/8))*8;
                        *reinterpret_cast<uint4*>(params.out + out_row + (int64_t)head*params.stride_o_h_q + col) =
                            *reinterpret_cast<const uint4*>(sO + head*O_LD + col);
                    }
                } else {
                    for (int i = threadIdx.x; i < H*D_V; i += 128*NUM_MATH_WARPGROUPS) {
                        int head = i / D_V, col = i % D_V;
                        params.out[out_row + (int64_t)head*params.stride_o_h_q + col] = sO[head*O_LD + col];
                    }
                }
            }
        }
    } else {
        // Producer warpgroup
        if constexpr (NUM_MATH_WARPGROUPS == 2) {
            if constexpr (H == 32) cutlass::arch::warpgroup_reg_dealloc<104>();
            else if constexpr (H == 8) cutlass::arch::warpgroup_reg_dealloc<120>();
            else cutlass::arch::warpgroup_reg_alloc<184>();
        }

        int free_phases = (1 << NUM_MATH_WARPGROUPS) - 1;    // Bit b: the phase to wait on bar_k_free[b][*]
        int q_free_phase = 0;
        bool is_first_query = true;

        CUTE_NO_UNROLL
        for (int s_q_idx = blockIdx.x; s_q_idx < params.b * params.s_q; s_q_idx += gridDim.x) {
            const int main_tiles = ku::ceil_div(key_length(params, s_q_idx, false), int(B_TOPK));
            const int first_tile = tile_begin(params, s_q_idx, num_splits);
            const int num_blocks = num_tiles(params, s_q_idx, num_splits);

            // Q is free once all math warpgroups have issued their last QK of the previous query
            if (!is_first_query) {
                plan.bar_q_free.wait(q_free_phase);
                q_free_phase ^= 1;
            }
            is_first_query = false;
            load_q(params, plan.q.data(), s_q_idx, idx_in_warpgroup, plan.bar_q_ready);

            CUTE_NO_UNROLL
            for (int block_idx = 0; block_idx < num_blocks; ++block_idx) {
                const int buf = block_idx % NUM_MATH_WARPGROUPS;
                const int tile = first_tile + block_idx;
                const bool extra = tile >= main_tiles;
                const int rel_tile = tile - (extra ? main_tiles : 0);
                const int phase = (free_phases >> buf) & 1;
                if constexpr (MODEL_TYPE == EXTRA_MODEL_TYPE) {
                    load_kv_block<Format>(params, plan, s_q_idx, rel_tile, extra, buf, phase, idx_in_warpgroup);
                } else if (extra) {
                    load_kv_block<ExtraFormat>(params, plan, s_q_idx, rel_tile, true, buf, phase, idx_in_warpgroup);
                } else {
                    load_kv_block<Format>(params, plan, s_q_idx, rel_tile, false, buf, phase, idx_in_warpgroup);
                }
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

template<ModelType MODEL_TYPE, ModelType EXTRA_MODEL_TYPE, int H, bool SPLIT, bool ALIGNED_KV = true>
void launch_etap_decode(const SparseAttnDecodeParams& params, int num_splits) {
    using Kernel = EtapDecodeKernel<MODEL_TYPE, EXTRA_MODEL_TYPE, H, SPLIT, ALIGNED_KV>;
    auto kernel = &sparse_attn_decode_etap_kernel<Kernel>;
    constexpr size_t smem_size = sizeof(typename Kernel::SharedMemoryPlan);
    KU_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    const int query_ctas = std::min(params.b * params.s_q, (params.num_sm*Kernel::CTAS_PER_SM + num_splits - 1) / num_splits);
    kernel<<<dim3(query_ctas, num_splits), Kernel::NUM_THREADS, smem_size, params.stream>>>(params, num_splits);
    KU_CHECK_KERNEL_LAUNCH();
}

void run_etap_decode(const SparseAttnDecodeParams& params, int num_splits) {
    auto launch = [&]<ModelType MODEL_TYPE, ModelType EXTRA_MODEL_TYPE, int H>() {
        if constexpr (etap_decode_ctas_per_sm(MODEL_TYPE, H) == 2) {
            const bool aligned = reinterpret_cast<uintptr_t>(params.kv) % 16 == 0
                && params.stride_kv_block % 16 == 0
                && (params.extra_kv == nullptr || (reinterpret_cast<uintptr_t>(params.extra_kv) % 16 == 0
                    && params.stride_extra_kv_block % 16 == 0));
            if (!aligned) {
                if (num_splits > 1) launch_etap_decode<MODEL_TYPE, EXTRA_MODEL_TYPE, H, true, false>(params, num_splits);
                else launch_etap_decode<MODEL_TYPE, EXTRA_MODEL_TYPE, H, false, false>(params, 1);
                return;
            }
        }
        if (num_splits > 1) launch_etap_decode<MODEL_TYPE, EXTRA_MODEL_TYPE, H, true>(params, num_splits);
        else launch_etap_decode<MODEL_TYPE, EXTRA_MODEL_TYPE, H, false>(params, 1);
    };
    auto dispatch_heads = [&]<ModelType MODEL_TYPE, ModelType EXTRA_MODEL_TYPE = MODEL_TYPE>() {
        if (params.h_q == 8) launch.template operator()<MODEL_TYPE, EXTRA_MODEL_TYPE, 8>();
        else if (params.h_q == 16) launch.template operator()<MODEL_TYPE, EXTRA_MODEL_TYPE, 16>();
        else {
            KU_ASSERT(params.h_q == 32);
            launch.template operator()<MODEL_TYPE, EXTRA_MODEL_TYPE, 32>();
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
        dispatch_heads.template operator()<ModelType::V32>();
    }
}

}  // namespace legacy::sm90::decode::sparse
