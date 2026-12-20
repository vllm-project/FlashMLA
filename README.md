# FlashMLA

## Introduction

FlashMLA is DeepSeek's library of optimized attention kernels, powering the [DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3), [DeepSeek-V3.2-Exp](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp) and [DeepSeek-V4.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) models. This repository contains the following implementations:

**Sparse Attention Kernels**

*These kernels power DeepSeek Sparse Attention (DSA), as introduced in [this paper](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp).*

- Token-level sparse attention for the prefill stage
- Token-level sparse attention for the decoding stage, with FP8 KV cache

**Dense Attention Kernels**

- Dense attention for the prefill stage
- Dense attention for the decoding stage

## Changes in the vLLM fork

This repository is [vLLM](https://github.com/vllm-project/vllm)'s fork of [deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA). It tracks upstream (currently synced through [deepseek-ai/FlashMLA@fd9badd](https://github.com/deepseek-ai/FlashMLA/commit/fd9baddd09827bf67344647b6d7645ed2ea60a26), the 2026.11.26 Ascend update) and adds the following on top of it. vLLM compiles these sources directly through its `cmake/external_projects/flashmla.cmake`; set `FLASH_MLA_SRC_DIR` to build vLLM against a local checkout.

- **The models upstream dropped are still supported.** The 2026.09.30 release removed the Hopper kernels and DeepSeek V3 / V3.2 / V4.0, keeping only V4.1 on SM100. This fork keeps all of them. The kernels that upstream deleted live under `csrc/cuda_kernels/legacy/` in the `legacy::` namespace, next to upstream's current ones, and the API picks between the two per request from the architecture, the head dimension and the KV cache format. See [Kernel layout](#kernel-layout).
- **V4.1 is upstream's current implementation, including its KV cache layout.** This is a breaking change for V4.1 callers: a token now stores its own scales directly after its own data, where a page block used to hold all of its data rows ahead of all of its scale rows. The bytes per token are unchanged (528 fp8, 288 fp4), so a cache written in the old layout is **not rejected, it is misread**. V3.2 and V4.0 keep the layout they always had.
- **PyTorch stable ABI.** The API layer in `csrc/api/` uses the libtorch stable ABI (`torch/csrc/stable`, `STABLE_TORCH_LIBRARY`), as upstream does since its #230. Operators are registered under `torch.ops._flashmla_C` rather than upstream's `torch.ops.flash_mla`, and the module defines `PyInit__flashmla_C` so that vLLM can import it as `vllm._flashmla_C`. The extension is built against CPython's limited API, so a single `abi3` wheel works for every CPython >= 3.10; it requires PyTorch >= 2.10 at runtime. `flash_mla/flash_mla_interface.py` calls the operators through `torch.ops._flashmla_C` and is vendored into vLLM as `vllm/third_party/flashmla/flash_mla_interface.py`.
- **Registered operators.** `sparse_decode_fwd`, `dense_decode_fwd`, `sparse_prefill_fwd`, `dense_prefill_fwd`, `fused_norm_rope_attn_rope_cast_fwd`, `fused_norm_rope_attn_rope_cast_decode`, `permute_q_b_proj` and `permute_wv_proj`. `dense_prefill_bwd` is registered only when the extension is compiled with `FLASH_MLA_ENABLE_DENSE_BWD` (set by the standalone `setup.py`; vLLM's inference-only build leaves it out).
- **Optional output buffers.** `flash_mla_with_kvcache(..., out=...)` (sparse and dense decoding) and `flash_mla_sparse_fwd(..., out=...)` write into a caller-provided tensor instead of allocating a new one.
- **Dense FP8 KV-cache decoding on SM90.** `csrc/extension/sm90/dense_fp8/` contains vLLM's Hopper MLA decoding kernel for FP8 KV caches. vLLM builds it as a separate `_flashmla_extension_C` module (`fwd_kvcache_mla_fp8`, `get_mla_decoding_metadata_dense_fp8`); it is not part of the standalone `setup.py` build.
- **NVFP4 KV cache for sparse decoding on SM100.** Besides the 656-byte FP8 layout, sparse decoding with `head_dim == 576` accepts a 352-byte-per-token layout: 256 bytes of e2m1 NoPE values, 64 bytes of unscaled e4m3 RoPE values and 32 e4m3 scale factors (one per 16 NoPE values). The layout is detected from `k_cache.shape[-1]`. See `KVCacheLayout.V32_NVFP4_FP8ROPE` in `tests/quant.py` for the exact wire format and `csrc/cuda_kernels/legacy/sm100/decode/sparse/nvfp4_head64/` for the kernel; 64 and 128 query heads are supported.
- **Robustness fixes.** Thread-safe cached device properties and a stable-ABI stream helper in `csrc/3rdparty/kerutils/include/kerutils/supplemental/` (shared with `csrc/extension/`), plus fixes to the dense FP8 decoding metadata (for example `num_sm_parts` is clamped to at least 1). The split-KV combine kernel keeps the 192 / 224 / 256 bucket ladder from upstream's #199, which the 2026.09.30 release dropped.
- **Tests.** `tests/test_api_registration.py`, `tests/test_output_buffer_api.py`, `tests/test_nvfp4_quant.py` and `tests/test_fused_optional_out.py`, plus NVFP4 cases in `tests/test_flash_mla_sparse_decoding.py`. The upstream test files that were renamed in the 2026.09.30 release keep their previous names here.

### Kernel layout

| Directory | Namespace | Contents |
| :--- | :--- | :--- |
| `csrc/cuda_kernels/` | `sm100::`, `smxx::` | Upstream's current kernels, byte-identical to upstream apart from the files listed in the table below: sparse prefill and decode for DeepSeek V4.1 (fp8 and fp4), and the fused norm + RoPE + attn + RoPE + cast kernel. |
| `csrc/cuda_kernels/legacy/` | `legacy::` | The kernels upstream dropped and this fork keeps: everything on SM90 (dense decode, sparse decode, sparse prefill), SM100 sparse decode and prefill for DeepSeek V3.2 (`d_qk` 576) and V4.0, the V4.0 fused decode kernel, the NVFP4 decode kernel, and the dense decoding scheduler and combine kernels that only dense MLA uses. |

Both trees are compiled into one extension, so a single build serves V3.2, V4.0 and V4.1. They share `csrc/params.h` and `csrc/cuda_kernels/kv_cache_format.h`; `KVCacheFormat::IS_INTERLEAVED` is what separates the two KV cache layouts, and `KVCachePart`, which the current kernels use for addressing, static-asserts on it.

### Detailed diff against upstream

Everything below is the complete set of files that differ from upstream; regenerate it with `git diff --stat fd9baddd09827bf67344647b6d7645ed2ea60a26 HEAD -- . ':!README.md'`. Files that are not listed are identical to upstream. Note that `csrc/cuda_kernels/legacy/**` is a whole directory that upstream does not have, so it shows up as added rather than modified, and that upstream's Ascend tree shows up as removed.

| Area | Files | Difference from upstream |
| :--- | :--- | :--- |
| Operator registration | `csrc/api/api.cpp`, `csrc/api/interfaces.h` (new), `csrc/api/dense_fwd.cpp` and `csrc/api/dense_bwd.cpp` (removed) | Upstream defines its schemas in `api.cpp` under the `flash_mla` namespace and registers the implementations with one `STABLE_TORCH_LIBRARY_IMPL` block per file. Here the library is `_flashmla_C`, both the schemas and every implementation are registered in `api.cpp`, and all interface functions are declared once in `interfaces.h`. The schemas add `dense_decode_fwd` and the optional `out_` / `out_fp8` / `out_sf` buffers; like upstream's, they mark the caller-provided `tile_scheduler_metadata` / `num_splits` as mutable (`Tensor(a!)?`). `dense_prefill_bwd` is only registered under `FLASH_MLA_ENABLE_DENSE_BWD`, and `PyInit__flashmla_C` lets vLLM import the library as a Python module. |
| API implementations | `csrc/api/sparse_decode.cpp`, `csrc/api/dense_decode.cpp`, `csrc/api/sparse_prefill.cpp`, `csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp`, `csrc/api/common.h` | Each entry point dispatches between upstream's current kernels and the `legacy/` ones (SM90, `d_qk` 576, the V4.0 cache) and has no Ascend branch. The stream comes from kerutils' `get_current_cuda_stream(tensor)` and `Arch` from kerutils' cached device properties, where upstream has `get_current_stream()` in `csrc/device_stream.h` and `get_cached_device_prop()` in `common.h`. Sparse decode, dense decode and sparse prefill take an optional `out_` buffer, and the fused kernels optional `out_fp8` / `out_sf` buffers. Sparse prefill applies upstream's `topk % 64 == 0` check to the SM100 `d_qk` 512 kernels only, the ones it was added for, and sends every SM100 head-128 `d_qk` 512 prefill to the small-topk kernel, the only one upstream keeps for that case. Sparse decode detects the NVFP4 layout from bytes per token (`detect_kv_cache_format_for_headdim_576`), advertises `NVFP4_FP8ROPE_KVCACHE_FORMAT` on the SM100 head-64 and head-64x2 implementations, and always uses split-KV scheduling for it. |
| Stable-ABI helpers | `csrc/3rdparty/kerutils/include/kerutils/supplemental/cuda_stream.h`, `device_prop.h` | `get_current_cuda_stream(tensor)` through the AOTI shim, and a thread-safe per-device `cudaDeviceProp` cache (`std::once_flag`). Both predate upstream's equivalents and are also used by `csrc/extension/`. |
| NVFP4 KV cache (SM100 sparse decode) | `csrc/params.h`, `csrc/cuda_kernels/kv_cache_format.h`, `csrc/cuda_kernels/legacy/sm100/decode/sparse/nvfp4_head64/config.h`, `kernel.cuh`, `kernel.h`, `instantiations/v32_nvfp4_fp8rope.cu`, `csrc/cuda_kernels/legacy/sm100/helpers.h` | New `ModelType::V32_NVFP4_FP8ROPE`; `KVCacheFormat` describes the 352-byte record (256 B e2m1 NoPE, 64 B e4m3 RoPE, 32 B e4m3 scales) and `kv_cache_bytes_per_token` returns it. The kernel is a dedicated head-64 decode kernel, derived from the pre-V4.1 SM100 head-64 kernel and extended with e2m1 dequantization; `helpers.h` gains a bf16-scale overload of `fp8x2_to_bf16x2_with_scale` that it uses. |
| Kernels kept from before 2026.09.30 | `csrc/cuda_kernels/legacy/**` | The SM90 kernels and the SM100 V3.2 / V4.0 kernels, moved from `csrc/kernels/` with their namespaces prefixed by `legacy::` so they link alongside upstream's current ones, which reuse the same names. The kernel bodies are unchanged apart from upstream's bug fixes to the current copies of the same kernels, which are applied here too: the `rowwise_max_buf` race before the `li` exchange in the head-64 decode kernels (#241), and the out-of-bounds `extra_indices` read in the last extra block of the head-128 small-topk kernel (#255). Otherwise only includes, namespaces and the `block_size_n` -> `block_size_topk` field rename differ. `defines.h` and `utils.h` became thin headers that add the few macros and vector types the current shared headers no longer define. |
| Shared headers | `csrc/params.h`, `csrc/cuda_kernels/kv_cache_format.h` | `ModelType` keeps `V32`, `V4` and `V32_NVFP4_FP8ROPE`; `KVCacheFormat` describes both the interleaved V4.1 layout and the separated V3.2 / V4.0 one and exposes `IS_INTERLEAVED`, which `KVCachePart` static-asserts on. `GetDecodeSchedMetaParams` keeps `seqlens_k_ptr`, and `DenseAttnDecodeParams` and `CombineParams` are kept, all three for dense MLA decoding. |
| Split-KV combine | `csrc/cuda_kernels/smxx/decode/combine/combine.cu` | Restores the 192 / 224 / 256 `MLA_NUM_SPLITS_SWITCH` buckets from upstream's #199, which the 2026.09.30 release dropped in favour of a `KU_ASSERT` above 160. Every `num_sm_parts` is `arch.num_sms / something`, so this is insurance for a part with more than 160 SMs rather than a fix for today's hardware (GB300 reports 152). |
| Fused kernel token positions | `csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.h`, `kernel.cuh` | `token_positions` is `int64`, the dtype vLLM's positions already have, where upstream's is `uint32`; the API checks for it. The kernel also indexes `cos_sin_cache` with the 64-bit position, which takes fewer instructions than a 32-bit one. |
| Ascend (removed) | `csrc/ascend_kernels/**`, `csrc/api_ascend/**`, `csrc/api/ascend_stream.cpp` / `.h`, `scripts/generate_instantiations.py`, `docs/20260930-ascend-prefill-deep-dive*.md` | Upstream's Huawei Ascend 950 kernels, their API (including the fused kernel's Ascend path and its NPU stream bridge), their instantiation generator and their design notes are not carried here: this fork targets CUDA only and has no NPU to test them on. `setup.py` builds the one CUDA target with no platform probe. Upstream code that merely mentions Ascend but is inert on CUDA is kept as-is to keep the sync diff small — the `__NPU_DEVICE__` guards and the Ascend-only `ParamsTemplateForFusedNormRoPEAttnRoPECast` in `csrc/params.h`, the Ascend branches of `csrc/device_stream.h` and of kerutils' `KU_CHECK_DEVICE`, the vendored `kerutils` Ascend headers, and `kk.is_on_ascend_platform()` in `tests/`. |
| SM90 dense FP8 decoding extension | `csrc/extension/torch_api.cpp`, `csrc/extension/sm90/dense_fp8/*` | vLLM-only sources for the `_flashmla_extension_C` module (`fwd_kvcache_mla_fp8`, `get_mla_decoding_metadata_dense_fp8`), already ported to the stable ABI. Not compiled by `setup.py`; vLLM's CMake builds them. |
| Python package | `flash_mla/__init__.py`, `flash_mla/flash_mla_interface.py`, `flash_mla/fused_norm_rope_attn_rope_cast.py` | `__init__` loads `_flashmla_C*.so` with `torch.ops.load_library`, where upstream loads the file named by a `flash_mla/_build_info.py` that its `setup.py` generates; call sites use `torch.ops._flashmla_C` instead of `torch.ops.flash_mla`; `flash_mla_with_kvcache` and `flash_mla_sparse_fwd` accept `out=` and document the NVFP4 layout. |
| Build | `setup.py`, `.gitignore` | The CUDA extension is named `flash_mla._flashmla_C` and no `_build_info.py` is generated; it is compiled with `-DTORCH_TARGET_VERSION=0x020a000000000000 -DUSE_CUDA -DFLASH_MLA_ENABLE_DENSE_BWD -DFLASH_MLA_IS_BUILD_ON_CUDA`, `py_limited_api=True` and `bdist_wheel.py_limited_api = cp310`, and links `-lcuda` (through the toolkit stubs) for the driver calls the kernels make. Its source list adds the `legacy/` tree and the NVFP4 instantiation. The SM100 / SM90 gencode flags stay behind `FLASH_MLA_DISABLE_SM100` / `FLASH_MLA_DISABLE_SM90` and keep the CUDA 12.9 floor for SM100 rather than upstream's 13.1, since nothing in the kernels needs 13.1 (the one version-gated conversion has a 13.1 fallback). `.venv/` is ignored. |
| Tests | `tests/lib.py`, `tests/quant.py`, `tests/kernelkit/**`, `tests/test_flash_mla_sparse_decoding.py`, `tests/test_api_registration.py`, `tests/test_output_buffer_api.py`, `tests/test_nvfp4_quant.py`, `tests/test_fused_optional_out.py`, `benchmark/**` | `quant.py` keeps the V3.2 / V4.0 layouts next to the interleaved V4.1 ones and adds `KVCacheLayout.V32_NVFP4_FP8ROPE`; NVFP4 correctness, corner and performance cases; `lib.py` keeps its pre-2026.09.30 structure, with upstream's `enable_q_norm` test parameter and `--perf-only` flag added for the fused kernel's test, which runs on CUDA only and keeps its V4.0 cases; tests for operator registration, `out=` forwarding, the NVFP4 wire format and the fused kernel's optional FP8 output buffers. The benchmark scripts upstream deleted are kept. |

<details>
<summary>File-level diffstat against deepseek-ai/FlashMLA@fd9badd</summary>

```text
 .gitignore                                         |    3 +-
 benchmark/bench_flash_mla.py                       |  520 ++++
 benchmark/visualize.py                             |   29 +
 .../include/kerutils/supplemental/cuda_stream.h    |   19 +
 .../include/kerutils/supplemental/device_prop.h    |   56 +
 csrc/api/api.cpp                                   |   45 +-
 csrc/api/ascend_stream.cpp                         |   12 -
 csrc/api/ascend_stream.h                           |    9 -
 csrc/api/common.h                                  |  151 +-
 csrc/api/dense_bwd.cpp                             |   11 -
 csrc/api/dense_decode.cpp                          |  248 ++
 csrc/api/dense_fwd.cpp                             |   11 -
 csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp    |  437 ++--
 csrc/api/interfaces.h                              |  107 +
 csrc/api/sparse_decode.cpp                         |  487 +++-
 csrc/api/sparse_prefill.cpp                        |  246 +-
 csrc/ascend_kernels/prefill/sparse/config.h        |  292 ---
 csrc/ascend_kernels/prefill/sparse/fast_div_mod.h  |   37 -
 .../instantiations/v41_h128_decode_nosink.asc      |    9 -
 .../v41_h128_decode_nosink_nonorm.asc              |    9 -
 .../instantiations/v41_h128_decode_nosink_norm.asc |    9 -
 .../sparse/instantiations/v41_h128_decode_sink.asc |    9 -
 .../instantiations/v41_h128_decode_sink_nonorm.asc |    9 -
 .../instantiations/v41_h128_decode_sink_norm.asc   |    9 -
 .../instantiations/v41_h128_prefill_nosink.asc     |    9 -
 .../v41_h128_prefill_nosink_nonorm.asc             |    9 -
 .../v41_h128_prefill_nosink_norm.asc               |    9 -
 .../instantiations/v41_h128_prefill_sink.asc       |    9 -
 .../v41_h128_prefill_sink_nonorm.asc               |    9 -
 .../instantiations/v41_h128_prefill_sink_norm.asc  |    9 -
 .../instantiations/v41_h64_decode_nosink.asc       |    9 -
 .../v41_h64_decode_nosink_nonorm.asc               |    9 -
 .../instantiations/v41_h64_decode_nosink_norm.asc  |    9 -
 .../sparse/instantiations/v41_h64_decode_sink.asc  |    9 -
 .../instantiations/v41_h64_decode_sink_nonorm.asc  |    9 -
 .../instantiations/v41_h64_decode_sink_norm.asc    |    9 -
 .../instantiations/v41_h64_prefill_nosink.asc      |    9 -
 .../v41_h64_prefill_nosink_nonorm.asc              |    9 -
 .../instantiations/v41_h64_prefill_nosink_norm.asc |    9 -
 .../sparse/instantiations/v41_h64_prefill_sink.asc |    9 -
 .../instantiations/v41_h64_prefill_sink_nonorm.asc |    9 -
 .../instantiations/v41_h64_prefill_sink_norm.asc   |    9 -
 .../instantiations/v41fp4_h128_decode_nosink.asc   |    9 -
 .../v41fp4_h128_decode_nosink_nonorm.asc           |    9 -
 .../v41fp4_h128_decode_nosink_norm.asc             |    9 -
 .../instantiations/v41fp4_h128_decode_sink.asc     |    9 -
 .../v41fp4_h128_decode_sink_nonorm.asc             |    9 -
 .../v41fp4_h128_decode_sink_norm.asc               |    9 -
 .../instantiations/v41fp4_h64_decode_nosink.asc    |    9 -
 .../v41fp4_h64_decode_nosink_nonorm.asc            |    9 -
 .../v41fp4_h64_decode_nosink_norm.asc              |    9 -
 .../instantiations/v41fp4_h64_decode_sink.asc      |    9 -
 .../v41fp4_h64_decode_sink_nonorm.asc              |    9 -
 .../instantiations/v41fp4_h64_decode_sink_norm.asc |    9 -
 csrc/ascend_kernels/prefill/sparse/kernel.h        |   36 -
 csrc/ascend_kernels/prefill/sparse/kernel_body.h   | 2483 --------------------
 csrc/cuda_kernels/kv_cache_format.h                |   45 +-
 csrc/cuda_kernels/legacy/defines.h                 |   25 +
 csrc/cuda_kernels/legacy/sm100/common_subroutine.h |  242 ++
 .../legacy/sm100/decode/sparse/head64/config.h     |  237 ++
 .../decode/sparse/head64/instantiations/v32_h64.cu |    8 +
 .../head64/instantiations/v32_h64_no_split.cu      |    8 +
 .../decode/sparse/head64/instantiations/v4_h64.cu  |    8 +
 .../head64/instantiations/v4_h64_no_split.cu       |    8 +
 .../legacy/sm100/decode/sparse/head64/kernel.cuh   |  909 +++++++
 .../legacy/sm100/decode/sparse/head64/kernel.h     |   16 +
 .../sm100/decode/sparse/nvfp4_head64/config.h      |  270 +++
 .../instantiations/v32_nvfp4_fp8rope.cu            |    8 +
 .../sm100/decode/sparse/nvfp4_head64/kernel.cuh    | 1104 +++++++++
 .../sm100/decode/sparse/nvfp4_head64/kernel.h      |   10 +
 csrc/cuda_kernels/legacy/sm100/dequant_utils.cuh   |  201 ++
 csrc/cuda_kernels/legacy/sm100/helpers.h           |  175 ++
 .../core_attn/config.h                             |  312 +++
 .../instantiations/v4_h128_decode_nonorm.cu        |    8 +
 .../instantiations/v4_h128_decode_norm.cu          |    8 +
 .../instantiations/v4_h64_decode_nonorm.cu         |    8 +
 .../core_attn/instantiations/v4_h64_decode_norm.cu |    8 +
 .../core_attn/kernel.cuh                           | 1622 +++++++++++++
 .../core_attn/kernel.h                             |   30 +
 .../sm100/prefill/sparse/fwd/head128/config.h      |  134 ++
 .../fwd/head128/instantiations/phase1_k576.cu      |    8 +
 .../sm100/prefill/sparse/fwd/head128/phase1.cuh    |  716 ++++++
 .../sm100/prefill/sparse/fwd/head128/phase1.h      |   10 +
 .../sm100/prefill/sparse/fwd/head64/config.h       |  171 ++
 .../fwd/head64/instantiations/phase1_h64_k576.cu   |    8 +
 .../sm100/prefill/sparse/fwd/head64/phase1.cuh     |  798 +++++++
 .../sm100/prefill/sparse/fwd/head64/phase1.h       |   10 +
 .../sparse/fwd_for_small_topk/head128/config.h     |  168 ++
 .../head128/instantiations/phase1_decode_k512.cu   |    8 +
 .../instantiations/phase1_decode_k512_splitkv.cu   |    8 +
 .../sparse/fwd_for_small_topk/head128/phase1.cuh   | 1151 +++++++++
 .../sparse/fwd_for_small_topk/head128/phase1.h     |   10 +
 .../cuda_kernels/legacy/sm90/decode/dense/config.h |   16 +
 .../sm90/decode/dense/instantiations/bf16.cu       |    9 +
 .../sm90/decode/dense/instantiations/fp16.cu       |   11 +
 .../legacy/sm90/decode/dense/splitkv_mla.cuh       | 1376 +++++++++++
 .../legacy/sm90/decode/dense/splitkv_mla.h         |   10 +
 .../cuda_kernels/legacy/sm90/decode/dense/traits.h |  117 +
 .../legacy/sm90/decode/sparse/components/config.h  |   21 +
 .../legacy/sm90/decode/sparse/components/dequant.h |  127 +
 .../legacy/sm90/decode/sparse/components/helpers.h |  109 +
 .../legacy/sm90/decode/sparse/config.h             |  279 +++
 .../sparse/instantiations/v32_persistent_h128.cu   |    7 +
 .../sparse/instantiations/v32_persistent_h64.cu    |    7 +
 .../sparse/instantiations/v4_persistent_h128.cu    |    7 +
 .../sparse/instantiations/v4_persistent_h64.cu     |    8 +
 .../legacy/sm90/decode/sparse/splitkv_mla.cuh      |  787 +++++++
 .../legacy/sm90/decode/sparse/splitkv_mla.h        |   11 +
 csrc/cuda_kernels/legacy/sm90/helpers.h            |  170 ++
 .../legacy/sm90/prefill/sparse/config.h            |  147 ++
 .../legacy/sm90/prefill/sparse/etap.cuh            |  532 +++++
 .../prefill/sparse/instantiations/phase1_k512.cu   |   10 +
 .../sparse/instantiations/phase1_k512_topklen.cu   |   10 +
 .../prefill/sparse/instantiations/phase1_k576.cu   |    8 +
 .../sparse/instantiations/phase1_k576_topklen.cu   |    8 +
 .../legacy/sm90/prefill/sparse/phase1.cuh          |  667 ++++++
 .../legacy/sm90/prefill/sparse/phase1.h            |   10 +
 .../legacy/sm90/prefill/sparse/small_heads.cuh     |  280 +++
 .../legacy/smxx/decode/combine/combine.cu          |  230 ++
 .../legacy/smxx/decode/combine/combine.h           |   10 +
 .../get_decoding_sched_meta.cu                     |  116 +
 .../get_decoding_sched_meta.h                      |    9 +
 csrc/cuda_kernels/legacy/utils.h                   |   39 +
 .../core_attn/kernel.cuh                           |    4 +-
 .../core_attn/kernel.h                             |    2 +-
 csrc/cuda_kernels/smxx/decode/combine/combine.cu   |   11 +
 .../sm90/dense_fp8/flash_fwd_mla_fp8_sm90.cu       |   10 +
 .../sm90/dense_fp8/flash_fwd_mla_kernel.h          |  709 ++++++
 .../sm90/dense_fp8/flash_fwd_mla_metadata.cu       |   77 +
 csrc/extension/sm90/dense_fp8/flash_mla.h          |   85 +
 csrc/extension/sm90/dense_fp8/fp8_transpose_v.h    |   89 +
 csrc/extension/sm90/dense_fp8/named_barrier.h      |   21 +
 csrc/extension/sm90/dense_fp8/pybind.cpp           |  246 ++
 csrc/extension/sm90/dense_fp8/softmax.h            |  202 ++
 csrc/extension/sm90/dense_fp8/static_switch.h      |   70 +
 csrc/extension/sm90/dense_fp8/utils.h              |  279 +++
 csrc/extension/torch_api.cpp                       |   47 +
 csrc/params.h                                      |  104 +-
 docs/20250422-new-kernel-deep-dive.md              |    2 +-
 docs/20260930-ascend-prefill-deep-dive-zh.md       |  255 --
 docs/20260930-ascend-prefill-deep-dive.md          |  252 --
 flash_mla/__init__.py                              |   35 +-
 flash_mla/flash_mla_interface.py                   |  301 +--
 flash_mla/fused_norm_rope_attn_rope_cast.py        |  100 +-
 scripts/generate_instantiations.py                 |   80 -
 setup.py                                           |  396 ++--
 tests/__init__.py                                  |    1 -
 tests/bench_small_heads_sparse_prefill.py          |   73 +
 tests/kernelkit/__init__.py                        |    4 +-
 tests/kernelkit/bench.py                           |  156 +-
 tests/kernelkit/build.py                           |  117 -
 tests/kernelkit/compare.py                         |   41 +-
 tests/kernelkit/generate.py                        |    4 +-
 tests/kernelkit/utils.py                           |   28 +-
 tests/lib.py                                       |  280 +--
 tests/quant.py                                     |  241 +-
 tests/ref.py                                       |   20 +-
 tests/test-sparse-decode.py                        |  358 ---
 tests/test-sparse-prefill.py                       |  188 --
 tests/test_api_registration.py                     |   24 +
 tests/test_flash_mla_dense_decoding.py             |  254 ++
 tests/test_flash_mla_sparse_decoding.py            |  406 ++++
 tests/test_flash_mla_sparse_prefill.py             |  476 ++++
 ...t.py => test_fused_norm_rope_attn_rope_cast.py} |  305 +--
 tests/test_fused_optional_out.py                   |  247 ++
 tests/test_nvfp4_quant.py                          |   28 +
 tests/test_output_buffer_api.py                    |   88 +
 167 files changed, 19675 insertions(+), 6222 deletions(-)
```

</details>

## News

- **2026.09.10 Release of DeepSeek v4.1's Attention Kernels**: We've released attention kernels for [DeepSeek-V4.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), including both prefill and decoding (with FP8 or FP4 KV cache). We've also released a [fused-norm-rope-attn-rope-cast kernel](#fused-norm--rope--attn--rope--cast-kernel) which fuses Q-norm (only used in V4, not V4.1), Q-RoPE, core attention, O-RoPE (conjugate), and cast-to-fp8, while retaining the same performance.
- **2025.09.29 Release of Sparse Attention Kernels**: With the launch of [DeepSeek-V3.2](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp), we are releasing the corresponding token-level sparse attention kernels. These kernels power the model's DeepSeek Sparse Attention (DSA) and achieve up to 640 TFlops during prefilling and 410 TFlops during decoding. We also release a deep-dive blog for our new FP8 sparse decoding kernel. Check it out [here](docs/20250929-hopper-fp8-sparse-deep-dive.md).
- **2025.08.01 Kernels for MHA on SM100**: Thanks to [NVIDIA's PR](https://github.com/deepseek-ai/FlashMLA/pull/76) for MHA forward / backward kernels on SM100!
- **2025.04.22 Deep-Dive Blog**: We'd love to share the technical details behind the new FlashMLA kernel! Check out our deep-dive write-up [here](docs/20250422-new-kernel-deep-dive.md).
- **2025.04.22 Performance Update**: We're excited to announce the new release of Flash MLA, which delivers 5% ~ 15% performance improvement for compute-bound workloads, achieving up to 660 TFlops on NVIDIA H800 SXM5 GPUs. The interface of the new version is fully compatible with the old one. Simply upgrade to the new version for an immediate performance boost! 🚀🚀🚀

## Performance

#### Test & benchmark MLA decoding (Sparse & Dense):

```bash
python tests/test_flash_mla_dense_decoding.py
python tests/test_flash_mla_sparse_decoding.py
```

The dense MLA decoding kernel achieves up to 3000 GB/s in memory-bound configuration and 660 TFLOPS in computation-bound configuration on H800 SXM5 with CUDA 12.8. The token-level sparse MLA decoding kernel (which uses an FP8 KV cache while performing the matrix multiplication in bfloat16) achieves 410 TFLOPS in compute-bound configuration on H800 SXM5 with CUDA 12.8, and achieves up to 700 TFlops on B200.

#### Test & benchmark MHA prefill (Dense):

```bash
python tests/test_fmha_sm100.py
```

It achieves up to 1460 TFlops in forward and 1000 TFlops in backward computation on B200, as reported by NVIDIA.

#### Test & benchmark MLA prefill (Sparse):

```bash
python tests/test_flash_mla_sparse_prefill.py
```

It achieves up to 640 TFlops in forward computation on H800 SXM5 with CUDA 12.8, and achieves up to 1450 TFlops on B200, CUDA 12.9.

#### Test & benchmark the fused norm RoPE attn RoPE cast kernel (Sparse):

```bash
python tests/test_fused_norm_rope_attn_rope_cast.py
```

[TileLang](https://github.com/tile-ai/tilelang), [Tile-Kernels](https://github.com/deepseek-ai/TileKernels/), and [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) are required for running this test script.

This kernel fuses Q-norm (only used in V4, not V4.1), Q-RoPE, core attention, O-RoPE (conjugate) and cast-to-FP8 into a single kernel, saving times for those small kernels. Although it fuses many small operations, this kernel still keeps the same or even slightly higher TFlops (at the cost of having to permute the Q_b and Wv weights in advance). It achieves up to 1430 TFlops during prefill and 670 TFlops during decoding on B200.


## Requirements

- SM90 / SM100 (See the support matrix below)
- CUDA 12.8 and above (CUDA 12.9+ is required for SM100 kernels)
- PyTorch 2.10 and above (the extension is built against libtorch's stable ABI)

Support matrix:

| Kernel | GPU Architecture | MLA Mode [1] | Supported Models |
| :---: | :---: | :---: | :---: |
| Dense Decoding | SM90 | MQA | DeepSeek V3 / V3.1 |
| Sparse Decoding | SM90 & SM100 | MQA | DeepSeek V3.2 / V4 / V4.1 [2] |
| Dense Prefill | SM100 | MHA | DeepSeek V3 / V3.1 / V3.2 |
| Sparse Prefill | SM90 & SM100 | MQA | DeepSeek V3.2 / V4 / V4.1 |
| Fused Norm RoPE Attn RoPE Cast | SM100 | MQA | DeepSeek V4 / V4.1 |

[1]: Here "MLA Mode" refers to the mode used for MLA calculation. MQA stands for Multi-Query Attention mode (i.e. `head_dim_k` = 576 (for DeepSeek V3/V3.1/V3.2) or 512 (for DeepSeek V4/V4.1) with `head_dim_v` = 512), while MHA stands for Multi-Head Attention mode (i.e. `head_dim_k` = 192 / 128 with `head_dim_v` = 128). For a detailed explanation of these modes, please refer to the appendix of [DeepSeek V3.2's Paper](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp).

[2] SM90 sparse decode supports 8, 16 and 32 query heads for V3.2, V4 and V4.1, including the optional V4.1 FP4 extra cache. It also supports 64 and 128 heads for V3.2 and V4. SM100 sparse decode supports 64 and 128 heads.

## Installation

```bash
git clone https://github.com/deepseek-ai/FlashMLA.git flash-mla
cd flash-mla
git submodule update --init --recursive
pip install -v .
```

## Usage

### MLA Decoding

To use the MLA decoding kernels, call get_mla_metadata once before the decoding loop to get the tile scheduler metadata. Then, call flash_mla_with_kvcache in each decoding step. For example:

```python
from flash_mla import get_mla_metadata, flash_mla_with_kvcache

tile_scheduler_metadata, num_splits = get_mla_metadata(
    cache_seqlens,
    s_q * h_q // h_kv,
    h_kv,
    h_q,
    is_fp8,
    topk,
)

for i in range(num_layers):
    ...
    o_i, lse_i = flash_mla_with_kvcache(
        q_i, kvcache_i, block_table, cache_seqlens, dv,
        tile_scheduler_metadata, num_splits,
        causal=is_causal, is_fp8_kvcache=is_fp8_kvcache, indices=indices,
    )
    ...
```

Where

- `s_q` is the number of q tokens per q sequence. If MTP (speculative decoding) is disabled, it should be 1.
- `h_kv` is the number of key-value heads.
- `h_q` is the number of query heads.

On SM90, sparse decode with 8, 16 or 32 query heads uses transposed attention (ETAP) without padding to 64 heads. Q and output buffers may be slices of padded allocations with a contiguous last dimension. Output rows must be disjoint. Set `enable_batch_invariant=True` to disable SplitKV. With fixed tensor shapes, `topk_length` and `extra_topk_length` may change between CUDA graph replays.

**FP8 KV Cache:**
If `is_fp8_kvcache` is set to `True`, the kernel reads the KV cache in the "FP8 with scale" format (described below). It dequantizes the cache to bfloat16 and performs attention computation in bfloat16. The output is also in bfloat16. In this repository, `is_fp8_kvcache=True` is only supported together with `indices` (i.e. sparse attention); the dense decoding kernel reads bf16 / fp16 KV caches. 

In the "FP8 with scale" format for DeepSeek V3.2 (`head_dim` = 576, sparse attention), a page block is `page_block_size` token-major rows of 656 Bytes each:
-   **First 512 bytes:** The "quantized NoPE" part, containing 512 `float8_e4m3` values.
-   **Next 16 bytes:** Scale factors, containing 4 `float32` values. The first `float32` is the scale for the first 128 `float8_e4m3` values, the second for the next 128, and so on.
-   **Last 128 bytes:** The "RoPE" part, containing 64 `bfloat16` values. This part is not quantized for accuracy.

For DeepSeek V4 / V4.1 (`head_dim` = 512), the last dimension of each cache gives its bytes per token. V4 stores all data rows in a page before all scale rows. Both V4.1 formats store each token's scales immediately after its data.
-   **V4**: 584 Bytes per token. The data row is 448 Bytes of quantized NoPE (`float8_e4m3`) followed by 128 Bytes, i.e. the 64 `bfloat16` RoPE values (not quantized). The scale row is 8 Bytes, of which the first 7 are `float8_e8m0` scales and the 8th byte is padding; each scale covers 64 consecutive `float8_e4m3` values of the NoPE part.
-   **V4.1**: 528 Bytes per token. The data row is 512 Bytes of `float8_e4m3`, i.e. the 64 RoPE dimensions are quantized as well and there is no `bfloat16` part. The scale row is 16 Bytes of `float8_e8m0`, each scale covering 32 consecutive `float8_e4m3` values.
-   **V4.1 fp4**: 288 Bytes per token. The data row is 256 Bytes containing 512 `e2m1` values, 2 values per byte (the even-indexed one in the low nibble). The scale row is 32 Bytes of `float8_e4m3`, each scale covering 16 consecutive `e2m1` values. This format is only valid for `extra_k_cache`, and only when `k_cache` is in the V4.1 format; otherwise `extra_k_cache` must have the same format as `k_cache`. In pratice we expect the sliding window (SWA) kv cache to be in FP8 and the compress attention (CA) kv cache to be in FP4.

See `tests/quant.py` for quantization and dequantization details.

**Sparse Attention (`indices` tensor):**
The `indices` tensor (if provided) enables token-level sparse attention by instructing the kernel to compute attention only for specified tokens.

-   **Shape:** `indices` should be a 3D tensor of shape `(batch_size, seq_len_q, topk)`.
-   **Format:** `indices_in_kvcache[i][j][k] = (the index of the page block where token t resides) * page_block_size + (the offset of token t within the page block)`, where `t` is the k-th token for the j-th query sequence in the i-th batch. Since the index of the page block has already been encoded into `indices_in_kvcache`, the kernel does not require the `block_table` parameter.
-   **Invalid entries:** Set invalid indices to `-1`.

**Return Values:**
The kernel returns `(out, lse)`, where:
-   `out` is the attention result.
-   `lse` is the log-sum-exp value of the attention scores for each query head.

See `tests/test_flash_mla_dense_decoding.py` and `tests/test_flash_mla_sparse_decoding.py` for complete examples.

### Sparse MLA Prefill

For the sparse MLA prefill kernel, call `flash_mla_sparse_fwd` directly with the following parameters:
-   `q`: Query tensor of shape `[s_q, h_q, d_qk]`
-   `kv`: Key-Value tensor of shape `[s_kv, h_kv, d_qk]`
-   `indices`: Indices tensor of shape `[s_q, h_kv, topk]`
-   `sm_scale`: A scalar value

**Note on batching:** This kernel does not support a batch dimension. For multi-batch inference, reshape the input tensors and adjust the `indices` parameter to simulate batch processing.

**Invalid indices:** Set invalid entries in `indices` to `-1` or any number `>= s_kv`.

**Return Values and Equivalent PyTorch Code:**
The kernel returns `(out, max_logits, lse)`. This is equivalent to the following PyTorch operations:

```python
Q: [s_q, h_q, d_qk], bfloat16
kv: [s_kv, h_kv, d_qk], bfloat16
indices: [s_q, h_kv, topk], int32

kv = kv.squeeze(1)  # [s_kv, d_qk], h_kv must be 1
indices = indices.squeeze(1)    # [s_q, topk]
focused_kv = kv[indices]    # For the i-th sequence (s_q), the corresponding KV tokens are selected from the KV cache based on indices[i, :]. This operation results in a tensor of shape [s_q, topk, d_qk].

P = (Q @ focused_kv.transpose(-1, -2)) * sm_scale * math.log2(math.e)    # [s_q, h_q, topk]
max_logits = P.max(dim=-1) # [s_q, h_q]
lse = log2sumexp2(P, dim=-1, base=2)   # [s_q, h_q]，"log2sumexp2" means that the exponentiation and logarithm are base-2
S = exp2(P - lse)      # [s_q, h_q, topk]
out = S @ focused_kv  # [s_q, h_q, d_qk]

return (out, max_logits, lse)
```

See `tests/test_flash_mla_sparse_prefill.py` for a complete example.

### Dense MHA Prefill

This kernel implements the standard dense Multi-Head Attention (MHA) forward and backward operations. It can be called using:
-   `flash_attn_varlen_func`
-   `flash_attn_varlen_qkvpacked_func`
-   `flash_attn_varlen_kvpacked_func`

The usage is similar to the `flash_attn` package. See `tests/test_fmha_sm100.py` for a complete example.

### Fused norm + RoPE + attn + RoPE + cast kernel

In the DeepSeek-V4.1 release, we also provide a fused kernel that combines Q-norm (only used in V4, not in V4.1), Q-RoPE, core attention, O-RoPE (conjugate) and the cast to FP8 into a single kernel. It removes the extra time spent on these small kernels while keeping the same or even slightly higher TFlops, at the cost of having to permute the Q_b and Wv weights in advance.

In DeepSeek-V4.1 attention, Q (`[hidden_size]`) is first projected to `[q_lora_rank]` (the Q_a projection) and then to `[num_attention_heads, head_dim]` (the Q_b projection). After core attention, the output (`[num_attention_heads, head_dim]`) is reshaped to `[o_groups, num_attention_heads // o_groups * head_dim]`, and each of its rows is projected to `[o_lora_rank]` (the Wv projection), giving an `[o_groups, o_lora_rank]` matrix. That matrix is reshaped to `[o_groups * o_lora_rank]` and finally projected to `[hidden_size]` (the Wo projection). This kernel requires the Q_b and Wv weights to be permuted.

To permute the Q_b weight:

```python
import torch
import tile_kernels
from flash_mla import fused_norm_rope_attn_rope_cast

h_q, d_q = 64, 512          # Q heads and Q head dimension
q_lora_rank = 1536
scale_gran = 128

# q_b_proj: [h_q * d_q, q_lora_rank], bfloat16
q_b_proj = torch.randn((h_q * d_q, q_lora_rank), dtype=torch.bfloat16, device='cuda')

# Quantize the weight to FP8 with per-token scale factors, in DeepGEMM's layout
q_b_proj_fp8, q_b_sf = tile_kernels.quant.per_token_cast(
    q_b_proj, 'e4m3', scale_gran,
    use_tma_aligned_col_major_sf=True, round_sf=True, use_packed_ue8m0=True,
)

# Permute the weight and its scale factors into the layout required by the fused kernel
q_b_proj_fp8, q_b_sf = fused_norm_rope_attn_rope_cast.permute_q_b_proj(
    (q_b_proj_fp8, q_b_sf), h_q, d_q,
)
```

To permute the Wv weight:

```python
import deep_gemm
import torch
import tile_kernels
from flash_mla import fused_norm_rope_attn_rope_cast

n_wv_group, wv_group_size, d_o = 8, 8, 512      # n_wv_group * wv_group_size == h_q
wv_proj_out_dim = 512                           # o_lora_rank
scale_gran = 32

# wv_proj: [n_wv_group, wv_proj_out_dim, wv_group_size * d_o], bfloat16
wv_proj = torch.randn((n_wv_group * wv_proj_out_dim, wv_group_size * d_o),
                      dtype=torch.bfloat16, device='cuda')

# Quantize the weight to FP8, and put its scale factors into the layout that DeepGEMM's einsum expects
wv_proj_fp8, wv_sf = tile_kernels.quant.per_token_cast(
    wv_proj, 'e4m3', scale_gran,
    use_tma_aligned_col_major_sf=False, round_sf=True, use_packed_ue8m0=False,
)
wv_sf = deep_gemm.transform_sf_into_required_layout(
    wv_sf.view(n_wv_group, wv_proj_out_dim, wv_group_size * d_o // scale_gran),
    wv_proj_out_dim, wv_group_size * d_o,
    num_groups=n_wv_group, recipe=(1, 1, scale_gran), is_sfa=False,
)
wv_proj_fp8 = wv_proj_fp8.view(n_wv_group, wv_proj_out_dim, wv_group_size * d_o)

# Permute the weight and its scale factors into the layout required by the fused kernel
wv_proj_fp8, wv_sf = fused_norm_rope_attn_rope_cast.permute_wv_proj(
    (wv_proj_fp8, wv_sf), wv_group_size, d_o,
)
```

And finally, to use the fused kernel:

```python
# q: [s_q, h_q, d_qk], bfloat16, i.e. the Q_b projection computed with the permuted weight above
out_fp8, out_sf, max_logits, lse = fused_norm_rope_attn_rope_cast.prefill(
    enable_q_norm,              # False for DeepSeek-V4.1
    rms_norm_eps,               # e.g. 1e-4
    token_positions,            # [s_q], int64
    False, 64, cos_sin_cache,   # non-neox RoPE with rope_dim = 64
    n_wv_group,                 # h_q // wv_group_size
    32,                         # num_per_channels
    True, True, True,           # use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0
    q, kv, indices,             # bf16 Q, bf16 KV [s_kv, h_kv, d_qk], int32 indices [s_q, h_kv, topk]
    sm_scale=sm_scale,
    attn_sink=attn_sink,        # optional, [h_q], float32
    topk_length=topk_length,    # optional, [s_q], int32
)

# For decoding, call `decode` instead, passing the paged quantized KV cache:
#   q: [s_q, h_q, d_qk], bf16
#   k_cache: [num_blocks, page_block_size, h_kv, bytes_per_token], fp8_e4m3
#   indices_in_kvcache: [s_q, topk], int32
out_fp8, out_sf, lse = fused_norm_rope_attn_rope_cast.decode(
    enable_q_norm, rms_norm_eps,
    token_positions, False, 64, cos_sin_cache,
    n_wv_group, 32, True, True, True,
    q, k_cache, indices_in_kvcache,
    sm_scale=sm_scale,
    attn_sink=attn_sink,
    topk_length=topk_length,
    extra_k_cache=extra_k_cache,                        # optional, same layout as k_cache
    extra_indices_in_kvcache=extra_indices_in_kvcache,  # optional, [s_q, extra_topk], int32
    extra_topk_length=extra_topk_length,                # optional, [s_q], int32
)

# The FP8 output is consumed directly by the Wv projection, using the permuted Wv weight
wv_out = torch.empty((s_q, n_wv_group, wv_proj_out_dim), dtype=torch.bfloat16, device='cuda')
deep_gemm.fp8_einsum("bhr,hdr->bhd", (out_fp8, out_sf), (wv_proj_fp8, wv_sf), wv_out, recipe=(1, 1, 32))
```

You may refer to the fused kernel's test script ([tests/test_fused_norm_rope_attn_rope_cast.py](tests/test_fused_norm_rope_attn_rope_cast.py)) for a complete example.

#### Head-major sparse decode on Hopper

On SM90, `fused_norm_rope_attn_rope_cast.decode_head_major` accepts unrotated,
head-major BF16 queries of shape `[tokens, 64, 512]`. Each CTA processes all
selected KV entries of one query at a time. The same launch applies Q RoPE,
sparse attention, inverse output RoPE and per-128-channel FP8 quantization.
Both the primary cache and the optional second cache use the 584-byte paged
format. Each index row is padded to a multiple of 64. This entry point is
explicit so callers can select split-KV for workloads with few queries.

```python
x, scales, lse = fused_norm_rope_attn_rope_cast.decode_head_major(
    q, k_cache, indices, token_positions, cos_sin_cache, sm_scale,
    attn_sink=attn_sink, topk_length=topk_length,
    extra_k_cache=extra_k_cache, extra_indices_in_kvcache=extra_indices,
    extra_topk_length=extra_topk_length,
)
```

The E4M3 output has shape `[tokens, 8, 4096]` with the eight heads of each
group in their original order. Each 128 consecutive channels share
one FP32 power-of-two dequantization scale. Scales have shape `[tokens, 8, 32]`
and unit token stride, ready for a Hopper block-scaled FP8 grouped projection.
LSE is FP32 with shape `[tokens, 64]`.

To reproduce the Hopper comparison with vLLM split-KV from a clean checkout,
follow the [SM90 benchmark instructions](benchmark/sm90_fused_attention.md#decode).

### Hopper head-major sparse prefill

For DSV4.1 with 64 local query heads, `prefill_head_major` accepts unrotated
BF16 Q, gathered BF16 KV of shape `[s_kv, 1, 512]` with RoPE already applied,
and int32 indices of shape `[tokens, 1, topk]`. Each CTA computes all selected
KV entries for one query, applies inverse RoPE and emits K128 E4M3 activations
and FP32 scales in the same layout as `decode_head_major`.

```python
x, scales, max_logits, lse = fused_norm_rope_attn_rope_cast.prefill_head_major(
    q, kv, indices, token_positions, cos_sin_cache, sm_scale,
    attn_sink=attn_sink, topk_length=topk_length,
)
```

For mixed steps, allocate one activation and scale buffer pair for all token
rows. Pass `out=(x[D:], scales[D:])` to prefill and `out=(x[:D], scales[:D])`
to decode, where `D` is the number of decode query rows. A single grouped
output projection can then consume the full pair. For full-width and causal
prefill measurements, see the [Hopper benchmark](benchmark/sm90_fused_attention.md#prefill).

## Acknowledgement

FlashMLA is inspired by [FlashAttention 2&3](https://github.com/dao-AILab/flash-attention/) and [cutlass](https://github.com/nvidia/cutlass) projects.

## Community Support

### MetaX
For MetaX GPUs, visit the official website: [MetaX](https://www.metax-tech.com).

The corresponding FlashMLA version can be found at: [MetaX-MACA/FlashMLA](https://github.com/MetaX-MACA/FlashMLA)


### Moore Threads
For the Moore Threads GPU, visit the official website: [Moore Threads](https://www.mthreads.com/).

The corresponding FlashMLA version is available on GitHub: [MooreThreads/MT-flashMLA](https://github.com/MooreThreads/MT-flashMLA).


### Hygon DCU
For the Hygon DCU, visit the official website: [Hygon Developer](https://developer.sourcefind.cn/).

The corresponding FlashMLA version is available here: [OpenDAS/MLAttention](https://developer.sourcefind.cn/codes/OpenDAS/MLAttention).


### Intellifusion
For the Intellifusion NNP, visit the official website: [Intellifusion](https://www.intellif.com).

The corresponding FlashMLA version is available on Gitee: [Intellifusion/tyllm](https://gitee.com/Intellifusion_2025/tyllm/blob/master/python/tylang/flash_mla.py).


### Iluvatar Corex
For Iluvatar Corex GPUs, visit the official website: [Iluvatar Corex](https://www.iluvatar.com).

The corresponding FlashMLA version is available on GitHub: [Deep-Spark/FlashMLA](https://github.com/Deep-Spark/FlashMLA/tree/iluvatar_flashmla)


### AMD Instinct
For AMD Instinct GPUs, visit the official website: [AMD Instinct](https://www.amd.com/en/products/accelerators/instinct.html).

The corresponding FlashMLA version can be found at: [AITER/MLA](https://github.com/ROCm/aiter/blob/main/aiter/mla.py)

## Citation

```bibtex
@misc{flashmla2025,
      title={FlashMLA: Efficient Multi-head Latent Attention Kernels},
      author={Jiashi Li, Shengyu Liu},
      year={2025},
      publisher = {GitHub},
      howpublished = {\url{https://github.com/deepseek-ai/FlashMLA}},
}
```
