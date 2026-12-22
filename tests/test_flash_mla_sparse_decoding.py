import time
import dataclasses
from typing import Tuple, List, Dict, Optional
import copy

import pytest

import rich.console
import rich.table

import torch
import kernelkit as kk

import flash_mla

import lib
import quant
from lib import TestParam
from lib import RawTestParamForDecode as RawTestParam
import ref

"""
Generate testcase for unit test
"""

def gen_testcase() -> List[RawTestParam]:
    # The 64/128-head kernels support the V4.1 KV cache formats only on SM100f.
    supports_v41 = torch.cuda.get_device_capability()[0] == 10
    # SM110a has no h_q 128 kernel for d_qk 512
    is_sm110 = torch.cuda.get_device_capability()[0] == 11
    correctness_cases = []
    corner_cases = []
    for d_qk in [576, 512]:
        for have_extra_k in ([False, True] if d_qk == 512 else [False]):
            for have_extra_topk_len in ([False, True] if have_extra_k else [False]):
                for have_topk_len in ([False, True] if d_qk == 512 else [False]):
                    for h_q in ([64] if is_sm110 and d_qk == 512 else [64, 128]):
                        cur_correctness_cases = [
                            RawTestParam(b, h_q, s_q, 1, s_k, is_varlen, topk,
                                        have_topk_length=have_topk_len,
                                        enable_attn_sink=True,
                                        extra_s_k=extra_s_k,
                                        extra_topk=extra_topk,
                                        block_size=block_size,
                                        extra_block_size=extra_block_size,
                                        have_extra_topk_length=have_extra_topk_len,
                                        d_qk=d_qk,
                                        check_correctness=True,
                                        num_runs=0)
                            for (s_k, topk, block_size) in [
                                (512, 64, 2),
                                (512, 64, 64),
                                (512, 64, 69),
                                (1024, 576, 2),
                                (1024, 576, 61),
                                (2046, 2048, 2),
                                (2046, 2048, 64),
                                (2046, 2048, 576)
                            ]
                            for (extra_s_k, extra_topk, extra_block_size) in ([
                                (512, 64, 2),
                                (512, 64, 64),
                                (512, 64, 69),
                                (1024, 576, 2),
                                (1024, 576, 61),
                                (2046, 2048, 2),
                                (2046, 2048, 64),
                                (2046, 2048, 576)
                            ] if have_extra_k else [(None, None, None)])
                            for b in [4, 74, 321]
                            for s_q in [1, 3]
                            for is_varlen in ([True, False] if (b == 74 and not have_topk_len and not have_extra_topk_len) else [True])
                        ]
                        correctness_cases.extend(cur_correctness_cases)

                        cur_corner_cases = [
                            RawTestParam(b, h_q, s_q, 1, s_k, is_varlen, topk,
                                        is_all_indices_invalid=is_all_indices_invalid,
                                        have_zero_seqlen_k=have_zero_seqlen_k,
                                        have_topk_length=have_topk_len,
                                        enable_attn_sink=enable_attn_sink,
                                        extra_s_k=extra_s_k,
                                        extra_topk=extra_topk,
                                        block_size=block_size,
                                        extra_block_size=extra_block_size,
                                        have_extra_topk_length=have_extra_topk_len,
                                        d_qk=d_qk,
                                        check_correctness=True,
                                        num_runs=0,
                            )
                            for (s_k, topk, block_size) in [
                                (512, 64, 61),
                                (650, 576, 53),
                            ]
                            for (extra_s_k, extra_topk, extra_block_size) in ([
                                (512, 64, 61),
                                (650, 576, 53),
                            ] if have_extra_k else [(None, None, None)])
                            for b in [4, 74, 321]
                            for s_q in [3]
                            for is_varlen in ([True, False] if (b == 74 and not have_topk_len and not have_extra_topk_len) else [True])
                            for is_all_indices_invalid in [True, False]
                            for have_zero_seqlen_k in [True, False]
                            for enable_attn_sink in [True, False]
                            if (is_all_indices_invalid or have_zero_seqlen_k or enable_attn_sink)
                        ]
                        corner_cases.extend(cur_corner_cases)

    # DeepSeek-V4.1: fp8 (V41) KV cache, optionally with an fp4 (V41_FP4) extra KV cache
    if supports_v41:
        for extra_fp4 in [False, True]:
            correctness_cases.extend([
                RawTestParam(b, h_q, s_q, 1, s_k, is_varlen, topk,
                             have_topk_length=have_topk_len,
                             enable_attn_sink=True,
                             extra_s_k=extra_s_k,
                             extra_topk=extra_topk,
                             block_size=block_size,
                             extra_block_size=extra_block_size,
                             have_extra_topk_length=have_extra_topk_len,
                             d_qk=512,
                             kvcache_layout=quant.KVCacheLayout.V41_FP8Sparse,
                             extra_kvcache_layout=quant.KVCacheLayout.V41_FP4 if extra_fp4 else None,
                             check_correctness=True,
                             num_runs=0)
                for h_q in [64, 128]
                for have_extra_topk_len in [False, True]
                for have_topk_len in [False]
                for (s_k, topk, block_size) in [(512, 64, 64), (1024, 576, 61)]
                for (extra_s_k, extra_topk, extra_block_size) in [(512, 64, 64), (650, 576, 53)]
                for b in [4]
                for s_q in [1, 3]
                for is_varlen in [True]
            ])

        # V3.2 geometry with a 352-byte NVFP4-NoPE/fp8-RoPE KV record.
        for h_q in [64, 128]:
            for have_topk_len in [False, True]:
                correctness_cases.extend([
                    RawTestParam(b, h_q, s_q, 1, s_k, is_varlen, topk,
                                 have_topk_length=have_topk_len,
                                 enable_attn_sink=True,
                                 block_size=block_size,
                                 d_qk=576,
                                 kvcache_layout=quant.KVCacheLayout.V32_NVFP4_FP8ROPE,
                                 check_correctness=True,
                                 num_runs=0)
                    for (s_k, topk, block_size) in [
                        (512, 64, 2),
                        (512, 64, 64),
                        (512, 64, 69),
                        (1024, 576, 61),
                        (2046, 2048, 64),
                    ]
                    for b in [4, 74]
                    for s_q in [1, 3]
                    for is_varlen in ([True, False] if (b == 74 and not have_topk_len) else [True])
                ])
            corner_cases.extend([
                RawTestParam(b, h_q, 3, 1, s_k, True, topk,
                             is_all_indices_invalid=is_all_indices_invalid,
                             have_zero_seqlen_k=have_zero_seqlen_k,
                             enable_attn_sink=enable_attn_sink,
                             block_size=block_size,
                             d_qk=576,
                             kvcache_layout=quant.KVCacheLayout.V32_NVFP4_FP8ROPE,
                             check_correctness=True,
                             num_runs=0)
                for (s_k, topk, block_size) in [(512, 64, 61), (650, 576, 53)]
                for b in [4, 74]
                for is_all_indices_invalid in [True, False]
                for have_zero_seqlen_k in [True, False]
                for enable_attn_sink in [True, False]
                if (is_all_indices_invalid or have_zero_seqlen_k or enable_attn_sink)
            ])

    base_and_bszs = [
        # V3.2
        (RawTestParam(0, 128, 2, 1, 32768, True, topk=2048, d_qk=576), [2, 64, 74, 128]),
        # V3.2 geometry with NVFP4 KV cache
        (RawTestParam(0, 128, 2, 1, 32768, True, topk=2048, d_qk=576,
                      kvcache_layout=quant.KVCacheLayout.V32_NVFP4_FP8ROPE), [64, 128]),
        # DeepSeek-V4 CONFIG1
        (RawTestParam(0, 64, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=512, block_size=256, extra_block_size=64), [2, 64, 74, 128, 74*2, 256]),
        # DeepSeek-V4 CONFIG2
        (RawTestParam(0, 128, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=1024, block_size=256, extra_block_size=64), [2, 64, 74, 128, 74*2, 256]),
        # DeepSeek-V4 CONFIG3
        (RawTestParam(0, 64, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=1024, block_size=256, extra_block_size=2, have_extra_topk_length=True), [2, 64, 74, 128, 74*2, 256]),
        # DeepSeek-V4 CONFIG4
        (RawTestParam(0, 128, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=1024, block_size=256, extra_block_size=2, have_extra_topk_length=True), [2, 64, 74, 128, 74*2, 256]),
    ]
    if supports_v41:
        base_and_bszs += [
            # DeepSeek-V4.1 CONFIG1 (fp8 V41 KV cache + fp4 V41_FP4 extra KV cache)
            (RawTestParam(0, 64, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=512, block_size=256, extra_block_size=64,
                          kvcache_layout=quant.KVCacheLayout.V41_FP8Sparse, extra_kvcache_layout=quant.KVCacheLayout.V41_FP4), [2, 64, 74, 128, 74*2, 256]),
            (RawTestParam(0, 128, 2, 1, 16384, True, topk=128, d_qk=512, extra_s_k=16384, extra_topk=512, block_size=256, extra_block_size=64,
                          kvcache_layout=quant.KVCacheLayout.V41_FP8Sparse, extra_kvcache_layout=quant.KVCacheLayout.V41_FP4), [2, 64, 74, 128, 74*2, 256])
        ]
    performance_cases = [
        # Production cases
        dataclasses.replace(base, b=b)
        for base, bszs in base_and_bszs
        for b in bszs
    ] + [
        # Peak perf cases
        RawTestParam(74*2, h_q, 2, 1, 32768, True, topk=16384, d_qk=d_qk)
        for h_q in [64, 128]
        for d_qk in [512, 576]
    ] + [
        # Peak perf cases, NVFP4 KV cache
        RawTestParam(74*2, h_q, 2, 1, 32768, True, topk=16384, d_qk=576,
                     kvcache_layout=quant.KVCacheLayout.V32_NVFP4_FP8ROPE)
        for h_q in [64, 128]
    ]
    if is_sm110:
        # SM110a dispatches neither h_q 128 at d_qk 512 nor the NVFP4 KV cache
        performance_cases = [
            p for p in performance_cases
            if not (p.h_q == 128 and p.d_qk == 512)
            and p.kvcache_layout != quant.KVCacheLayout.V32_NVFP4_FP8ROPE
        ]
    if torch.cuda.get_device_capability()[0] == 9:
        # The NVFP4 kernel only runs on SM100. Compare native V3.2 head counts
        # with the 64-head path at both low and high query concurrency.
        performance_cases = [
            p for p in performance_cases if p.kvcache_layout != quant.KVCacheLayout.V32_NVFP4_FP8ROPE
        ] + [
            RawTestParam(b, h_q, 1, 1, 8192, False, topk=2048, d_qk=576, seed=42)
            for b in (1, 8, 64, 256)
            for h_q in (8, 16, 32, 64)
        ]

    return correctness_cases + corner_cases + performance_cases


@dataclasses.dataclass
class Result:
    is_correct: bool
    compute_memory_ratio: float
    time_usage_per_us: float
    splitkv_time_usage_us: float
    combine_time_usage_us: float
    achieved_tflops: float
    achieved_gBps: float

_counter = kk.Counter()


def _small_heads_decode_cases():
    layouts = [
        ("v4", quant.KVCacheLayout.V4_FP8Sparse, None),
        ("v32", quant.KVCacheLayout.V32_FP8Sparse, None),
        ("v41", quant.KVCacheLayout.V41_FP8Sparse, None),
        ("v41_fp4", quant.KVCacheLayout.V41_FP8Sparse, quant.KVCacheLayout.V41_FP4),
    ]
    for name, layout, extra_layout in layouts:
        for heads in (8, 16, 32):
            # Exercise split and persistent execution for each format and head count.
            cases = ["plain", "persistent"]
            if name == "v4" and heads in (8, 32):
                # Cover the remaining features once per math warpgroup configuration.
                cases += ["extra", "empty", "invariant", "unaligned", "unaligned_output"]
            if (name, heads) in (("v32", 32), ("v41_fp4", 16)):
                cases.append("unaligned")
            for case in cases:
                yield pytest.param(heads, layout, extra_layout, case, id=f"{name}-h{heads}-{case}")


def _small_heads_decode_params(heads, layout, extra_layout, case):
    persistent = case == "persistent"
    s_q = 3
    # More queries than even two CTAs per SM can cover in one iteration.
    b = 2 * torch.cuda.get_device_properties("cuda").multi_processor_count // s_q + 1 if persistent else 2
    extra = extra_layout is not None or case in ("extra", "persistent")
    lengths = case in ("extra", "invariant", "persistent")
    return RawTestParam(
        b=b, h_q=heads, s_q=s_q, h_kv=1, s_kv=257, is_varlen=True,
        topk=127 if case == "extra" else 128,
        d_qk=layout.get_meta()[0],
        block_size=64 if persistent else 69,
        have_topk_length=lengths,
        enable_attn_sink=case != "plain",
        extra_s_k=257 if extra else None,
        extra_topk=509 if extra else None,
        extra_block_size=61 if extra else None,
        have_extra_topk_length=extra and lengths,
        kvcache_layout=layout,
        extra_kvcache_layout=extra_layout,
        seed=42, num_runs=0,
    ).to_test_param()


def _assert_small_heads_decode_close(actual, expected, label="out"):
    assert kk.check_is_allclose(
        label, actual[0], expected[0],
        abs_tol=1e-3, rel_tol=2.01 / 128, cos_diff_tol=5e-6,
    )
    torch.testing.assert_close(actual[1], expected[1], atol=1e-5, rtol=8.01 / 65536)


sm90_small_heads = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="SM90 small-head decode",
)


@sm90_small_heads
@pytest.mark.parametrize("heads,layout,extra_layout,case", _small_heads_decode_cases())
@torch.inference_mode()
def test_small_heads_decode_preserves_sparse_attention(heads, layout, extra_layout, case):
    """ETAP preserves quantized attention, sink, empty-row and strided-output semantics."""
    p = _small_heads_decode_params(heads, layout, extra_layout, case)
    dim = p.d_qk
    with torch.device("cuda"):
        # generate_testcase_for_decode uses the caller's default floating dtype.
        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            t = lib.generate_testcase_for_decode(p)
        finally:
            torch.set_default_dtype(previous_dtype)
        extra = t.extra_kv_scope
        scopes = [t.kv_scope] if extra is None else [t.kv_scope, extra]
        if case == "persistent":
            # A reused CTA must handle an empty query after processing KV tiles.
            for scope in scopes:
                scope.topk_length[-1] = 0
        if case == "empty":
            indices = t.kv_scope.indices_in_kvcache
            indices[..., ::2] = 2**31 - 1
            indices[..., 1::2] = -17
        if case == "unaligned":
            for scope in scopes:
                cache = scope.get_kvcache_for_flash_mla()
                pages = cache.shape[0]
                raw = cache.view(torch.uint8).reshape(pages, -1)
                backing = torch.empty((pages, raw.shape[1] + 1), dtype=torch.uint8)
                backing[:, 1:].copy_(raw)
                scope.blocked_k_quantized = backing[:, 1:].view(cache.shape)
            q_storage = torch.empty((*t.q.shape[:-1], dim + 1), dtype=torch.bfloat16)
            t.q = q_storage[..., 1:].copy_(t.q)
        else:
            q_storage = torch.empty((*t.q.shape[:2], 64, dim), dtype=torch.bfloat16)
            t.q = q_storage[:, :, 8 : 8 + heads].copy_(t.q)
        # Match slices of vLLM's padded Q/output buffers; guards catch over-writes.
        offset = int(case == "unaligned_output")
        storage = torch.full((*t.q.shape[:2], 64, 512 + offset), float("nan"), dtype=torch.bfloat16)
        out = storage[:, :, 8 : 8 + heads, offset:]
        meta, _ = flash_mla.get_mla_metadata()

        def run(batch=slice(None), metadata=meta, output=out):
            return flash_mla.flash_mla_with_kvcache(
                t.q[batch], t.kv_scope.get_kvcache_for_flash_mla(), None, None, 512, metadata,
                softmax_scale=t.sm_scale,
                is_fp8_kvcache=True,
                indices=t.kv_scope.indices_in_kvcache[batch],
                attn_sink=t.attn_sink,
                topk_length=t.kv_scope.topk_length[batch] if p.have_topk_length else None,
                extra_k_cache=extra.get_kvcache_for_flash_mla() if extra else None,
                extra_indices_in_kvcache=extra.indices_in_kvcache[batch] if extra else None,
                extra_topk_length=extra.topk_length[batch] if extra and extra.topk_length is not None else None,
                out=output,
                enable_batch_invariant=case == "invariant",
            )

        actual = run()
        expected = (
            (torch.zeros_like(actual[0]), torch.full_like(actual[1], float("inf")))
            if case == "empty"
            else ref.ref_sparse_attn_decode(p, t)
        )
        assert actual[0].data_ptr() == out.data_ptr()
        _assert_small_heads_decode_close(actual, expected)
        assert torch.isnan(storage[:, :, :8]).all()
        assert torch.isnan(storage[:, :, 8 + heads :]).all()
        if offset:
            assert torch.isnan(storage[..., 0]).all()
        if case == "invariant":
            single_meta, _ = flash_mla.get_mla_metadata()
            single = run(slice(1), single_meta, None)
            torch.testing.assert_close(single[0], actual[0][:1], atol=0, rtol=0)
            torch.testing.assert_close(single[1], actual[1][:1], atol=0, rtol=0)

        if case in ("extra", "invariant"):
            # Replay split and unsplit decode across tile boundaries. Never expose
            # KV rows the fixture poisoned beyond each request's original length.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = run()
            original_lengths = [scope.topk_length.clone() for scope in scopes]
            for limit in (-7, 0, 1, 65, None):
                for scope, original in zip(scopes, original_lengths):
                    scope.topk_length.copy_(original if limit is None else original.clamp_max(limit))
                graph.replay()
                _assert_small_heads_decode_close(captured, ref.ref_sparse_attn_decode(p, t), "replayed out")


@sm90_small_heads
@pytest.mark.parametrize("axis", [0, 1, 2], ids=["batch", "sequence", "head"])
@pytest.mark.parametrize("partial", [False, True], ids=["broadcast", "partial"])
def test_small_heads_decode_rejects_overlapping_output(axis, partial):
    with torch.device("cuda"):
        q = torch.zeros((2, 3, 8, 512), dtype=torch.bfloat16)
        kv = torch.zeros((1, 1, 1, 528), dtype=torch.uint8)
        indices = torch.zeros((2, 3, 128), dtype=torch.int32)
        stride = list(q.stride())
        stride[axis] = stride[axis] - 1 if partial else 0
        out = torch.empty_like(q).as_strided(q.shape, stride)
        with pytest.raises(RuntimeError, match="overlapping rows"):
            flash_mla.flash_mla_with_kvcache(
                q, kv, None, None, 512, flash_mla.get_mla_metadata()[0],
                is_fp8_kvcache=True, indices=indices, out=out,
            )


@sm90_small_heads
@torch.inference_mode()
def test_small_heads_decode_large_strides():
    """Q and output strides fit int32, but the offset of head 4 does not."""
    if torch.cuda.mem_get_info()[0] < 14 * 2**30:
        pytest.skip("Needs room for a 12 GiB strided allocation")
    with torch.device("cuda"):
        # Keep four guard rows before the view so even a wrapped offset lands
        # in this allocation. Only touch the beginning of each 1 GiB row.
        step = 1 << 29
        rows = torch.empty((12, step), dtype=torch.bfloat16)[:, :1032]
        shape, strides = (1, 1, 8, 512), (4096, 4096, step, 1)
        # A single valid token with K = V = [1, 0, ...] makes LSE equal Q[..., 0].
        kv = torch.zeros((1, 1, 1, 528), dtype=torch.uint8)
        kv[..., 0] = 0x38
        kv[..., 512:] = 127
        indices = torch.full((1, 1, 128), -1, dtype=torch.int32)
        indices[..., 0] = 0
        expected = torch.arange(1, 9, dtype=torch.float32)
        for offset in (0, 1):  # Vector and scalar Q loads.
            rows.fill_(-2)
            q = rows[4:, offset:].as_strided(shape, strides)
            q.zero_()
            q[0, 0, :, 0] = expected
            out = rows[4:, 520:].as_strided(shape, strides)
            _, lse = flash_mla.flash_mla_with_kvcache(
                q, kv, None, None, 512, flash_mla.get_mla_metadata()[0],
                is_fp8_kvcache=True, indices=indices, softmax_scale=1.0, out=out,
            )
            torch.testing.assert_close(lse.flatten(), expected)
            assert (rows[:4] == -2).all()
            assert (out[..., 0] == 1).all() and (out[..., 1:] == 0).all()


@sm90_small_heads
@pytest.mark.parametrize("unaligned_extra", [False, True])
@pytest.mark.parametrize("batch_invariant", [False, True])
@torch.inference_mode()
def test_small_heads_v32_fp32_scales(unaligned_extra, batch_invariant):
    """Multiply by each FP32 scale before rounding the dequantized row to BF16."""
    with torch.device("cuda"):
        kv = torch.zeros((1, 1, 1, 656), dtype=torch.uint8)
        kv[..., :512].view(torch.float8_e4m3fn).copy_(torch.full((512,), 192.0))
        scales = torch.tensor([0.003, 0.002, 0.001, 0.004], dtype=torch.float32)
        kv[..., 512:528].view(torch.float32).copy_(scales)
        row = quant.dequantize_k_cache(kv, quant.KVCacheLayout.V32_FP8Sparse)[0, 0, 0]
        extra = kv
        if unaligned_extra:
            extra = torch.empty(657, dtype=torch.uint8)[1:].view_as(kv).copy_(kv)

        q = torch.zeros((2, 3, 32, 576), dtype=torch.bfloat16)
        q[..., :128] = 1
        out = torch.empty((3, 2, 32, 512), dtype=q.dtype).transpose(0, 1)
        indices = torch.full((2, 3, 1), -1, dtype=torch.int32)
        _, lse = flash_mla.flash_mla_with_kvcache(
            q, kv, None, None, 512, flash_mla.get_mla_metadata()[0],
            is_fp8_kvcache=True, indices=indices, out=out,
            extra_k_cache=extra, extra_indices_in_kvcache=torch.zeros_like(indices),
            enable_batch_invariant=batch_invariant,
        )
        torch.testing.assert_close(out, row[:512].expand_as(out), atol=0, rtol=0)
        expected_lse = row[:128].float().sum() * q.size(-1) ** -0.5
        torch.testing.assert_close(lse, expected_lse.expand_as(lse), atol=1e-5, rtol=0)


@sm90_small_heads
@pytest.mark.parametrize(
    "heads,extra_layout,batch_invariant",
    [(16, quant.KVCacheLayout.V41_FP4, False), (32, quant.KVCacheLayout.V41_FP8Sparse, True)],
)
@torch.inference_mode()
def test_small_heads_v41_raw_cache_layout(heads, extra_layout, batch_invariant):
    """Check token strides, per-group scales, and every FP4 code against dequantized values."""
    with torch.device("cuda"):
        main = torch.full((2, 3, 1, 528), 255, dtype=torch.uint8)
        for row in (1, 4):
            main.view(-1, 528)[row, :512] = 0
            main.view(-1, 528)[row, 512:] = 127
        extra = torch.full((2, 5, 1, extra_layout.get_bytes_per_token()), 255, dtype=torch.uint8)
        elements = torch.arange(512, dtype=torch.int32)
        for row in (3, 6):
            token = extra.view(-1, extra.shape[-1])[row]
            if extra_layout == quant.KVCacheLayout.V41_FP4:
                codes = ((elements + row) % 16).to(torch.uint8)
                token[:256] = codes[::2] | (codes[1::2] << 4)
                scales = torch.tensor(
                    [0, 1, 2, 7, 8, 15, 16, 31, 32, 47, 48, 55, 56, 63, 64, 71,
                     72, 79, 80, 87, 88, 95, 96, 103, 104, 111, 112, 119, 120, 121, 125, 126],
                    dtype=torch.uint8,
                )
                token[256:] = scales if row == 3 else scales.flip(0)
            else:
                token[:512] = ((elements + row) % 127).to(torch.uint8) | (((elements // 127) % 2).to(torch.uint8) << 7)
                token[512:] = torch.arange(116, 132, dtype=torch.uint8) + row % 2
        q = torch.zeros((1, 1, heads, 512), dtype=torch.bfloat16)
        meta, _ = flash_mla.get_mla_metadata()
        out, lse = flash_mla.flash_mla_with_kvcache(
            q, main, None, None, 512, meta,
            is_fp8_kvcache=True, indices=torch.tensor([[[1, 4]]], dtype=torch.int32),
            extra_k_cache=extra, extra_indices_in_kvcache=torch.tensor([[[3, 6]]], dtype=torch.int32),
            enable_batch_invariant=batch_invariant,
        )
        decoded = quant.dequantize_k_cache(extra.view(torch.float8_e4m3fn), extra_layout).view(-1, 512)
        expected = (decoded[[3, 6]].float().sum(0) / 4).to(torch.bfloat16).expand_as(out)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        torch.testing.assert_close(lse, torch.full_like(lse, 4.0).log(), atol=1e-6, rtol=0)


@torch.inference_mode()
def run_test(p: TestParam) -> Result:
    if p.seed == -1:
        global _counter
        p.seed = _counter.next()
    assert p.decode

    print("================")
    print(f"Running on {p}")
    torch.cuda.empty_cache()

    t = lib.generate_testcase_for_decode(p)

    tile_scheduler_metadata, _ = flash_mla.get_mla_metadata()
    def run_decode():
        return lib.run_flash_mla_decode(p, t, tile_scheduler_metadata, None)
    
    # We first run the kernel once to generate output data for the correctness test
    # We must do this first, otherwise when allocating tensors for storing answers,
    # it may re-use memory that contains the correct answer, leading to false positives
    if p.check_correctness:
        torch.cuda.synchronize()
        out_ans, lse_ans = run_decode()
        torch.cuda.synchronize()
        # torch.set_printoptions(profile='full')
        # print(tile_scheduler_metadata.tile_scheduler_metadata[:, :7])
    
    # We run the performance test before generating the answer for the correctness test to avoid interference
    performance_result = Result(True, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if p.num_runs == 0:
        performance_result = Result(True, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    else:
        result = kk.bench_kineto(run_decode, p.num_runs)

        splitkv_kernel_name = (
            "sparse_attn_decode_etap_kernel"
            if torch.cuda.get_device_capability()[0] == 9 and p.h_q in (8, 16, 32)
            else "flash_fwd_splitkv_mla_fp8_sparse_kernel"
        )
        combine_kernel_name = "flash_fwd_mla_combine_kernel"
        
        # Get individual kernel time usages
        kernel_time_usages_us: Dict[str, Optional[float]] = {}
        def pick_kernel_time_usage(kernel_name: str):
            t = [kernel_name in s for s in result.get_kernel_names()]
            if any(t):
                assert sum(t) == 1
                kernel_time_usages_us[kernel_name] = result.get_kernel_time(kernel_name) * 1e6
            else:
                kernel_time_usages_us[kernel_name] = None
        pick_kernel_time_usage(splitkv_kernel_name)
        pick_kernel_time_usage(combine_kernel_name)

        # Get E2E time usages
        def have_kernel(name: str):
            return kernel_time_usages_us[name] is not None
        
        if kk.is_using_profiling_tools():
            e2e_time_usage_us = 1e6
        else:
            assert have_kernel(splitkv_kernel_name)
            if have_kernel(combine_kernel_name):
                e2e_time_usage_us = result.get_e2e_time(splitkv_kernel_name, combine_kernel_name) * 1e6
            else:
                e2e_time_usage_us = kernel_time_usages_us[splitkv_kernel_name]
        assert e2e_time_usage_us is not None

        flops_and_mem_vol = lib.count_flop_and_mem_vol_for_decode(p, t)

        e2e_time_usage_s = e2e_time_usage_us / 1e6
        theoritical_compute_memory_ratio = flops_and_mem_vol.flop / flops_and_mem_vol.mem_vol
        achieved_tflops = flops_and_mem_vol.flop / e2e_time_usage_s / 1e12
        achieved_gBps = flops_and_mem_vol.mem_vol / e2e_time_usage_s / 1e9
        def print_kernel_time_usage(name: str, short_name: str):
            if kernel_time_usages_us[name] is not None:
                print(f'{short_name} time: {kernel_time_usages_us[name]:.1f} us')
        print(f'Compute/Memory: {theoritical_compute_memory_ratio:.2f}')
        print(f'Time (per): {e2e_time_usage_us:.1f} us')
        print_kernel_time_usage(splitkv_kernel_name, "Splitkv")
        print_kernel_time_usage(combine_kernel_name, "Combine")
        print(f'TFlops: {achieved_tflops:.1f}')
        print(f'GB/s: {achieved_gBps:.0f}')

        performance_result = Result(True, theoritical_compute_memory_ratio, e2e_time_usage_us, kernel_time_usages_us[splitkv_kernel_name] or 0.0, kernel_time_usages_us[combine_kernel_name] or 0.0, achieved_tflops, achieved_gBps)
    
    is_correct = True
    if p.check_correctness:
        torch.cuda.synchronize()
        with torch.profiler.record_function("reference_flash_mla"):
            out_ref, lse_ref = ref.ref_sparse_attn_decode(p, t)

        is_out_correct = kk.check_is_allclose("out", out_ans, out_ref, abs_tol=1e-3, rel_tol=2.01/128, cos_diff_tol=5e-6)
        is_lse_correct = kk.check_is_allclose("lse", lse_ans, lse_ref, abs_tol=1e-6, rel_tol=8.01/65536)
        is_correct &= is_out_correct and is_lse_correct

    performance_result.is_correct = is_correct
    return performance_result


def main():
    dtype = torch.bfloat16
    device = torch.device("cuda:0")
    torch.set_default_dtype(dtype)
    torch.set_default_device(device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('high')
    torch.set_num_threads(32)

    raw_testcases = gen_testcase()
    testcases = [t.to_test_param() for t in raw_testcases]

    print(f"{kk.colors['CYAN_BG']}{len(testcases)} testcases to run{kk.colors['CLEAR']}")

    is_no_cooldown = lib.is_no_cooldown()
    num_testcases_len = len(str(len(testcases)))
    failed_cases = []
    results: List[Tuple[TestParam, Result]] = []
    for testcase_idx, testcase in enumerate(testcases):
        if testcase != testcases[0] and testcase.num_runs > 0 and not is_no_cooldown:
            time.sleep(0.3) # Cooldown
        print(f"[{testcase_idx+1:{num_testcases_len}d}/{len(testcases)}, {testcase_idx/len(testcases)*100:3.0f}%]  ", end='')
        result = run_test(testcase)
        results.append((testcase, result))
        if not result.is_correct:
            failed_cases.append(testcase)
            import sys
            sys.exit(1)

    console = rich.console.Console(width=120)
    table = rich.table.Table(show_header=True, header_style="bold cyan")
    table.add_column("topk")
    table.add_column("Bsz")
    table.add_column("h_q&k")
    table.add_column("sq")
    table.add_column("sk")
    table.add_column("d_qk")
    table.add_column("Feats")
    table.add_column("C/M")
    table.add_column("TFlops")
    table.add_column("GBps")
    table.add_column("us")
    table.add_column(" ")

    for testcase, result in results:
        assert testcase.decode
        topk_str = f"{testcase.topk}" if testcase.decode.extra_topk is None else f"{testcase.topk}+{testcase.decode.extra_topk}"
        table.add_row(
            topk_str,
            str(testcase.decode.b),
            f"{testcase.h_q:3d} {testcase.h_kv}",
            str(testcase.s_q),
            str(testcase.s_kv),
            str(testcase.d_qk),
            " V"[testcase.decode.is_varlen] + " L"[testcase.have_topk_length] + " E"[testcase.decode.have_extra_topk_length],
            f"{result.compute_memory_ratio:3.0f}",
            f"{result.achieved_tflops:3.0f}",
            f"{result.achieved_gBps:4.0f}",
            f"{result.time_usage_per_us:4.1f}",
            "" if result.is_correct else "X"
        )
    console.print(table)

    def geomean(l) -> float:
        import numpy
        return numpy.exp(numpy.mean(numpy.log(l)))
    
    num_correct_testcases = [result.is_correct for t, result in results if t.check_correctness].count(True)
    num_correctness_cases = sum([1 for t in testcases if t.check_correctness])
    if num_correct_testcases == num_correctness_cases:
        print(f"{kk.colors['GREEN_BG']}{num_correct_testcases}/{num_correctness_cases} correctness cases passed{kk.colors['CLEAR']}")
    else:
        print(f"{kk.colors['RED_BG']}{num_correct_testcases}/{num_correctness_cases} correctness cases passed{kk.colors['CLEAR']}")
        for t in failed_cases:
            print(f"\t{t},")

    valid_achieved_tflops = [result.achieved_tflops for _, result in results if result.achieved_tflops > 0.1]
    if len(valid_achieved_tflops) > 0:
        achieved_tflops_geomean = geomean(valid_achieved_tflops)    # > 0.1 to prune out correctness cases
        print(f"TFlops     geomean: {achieved_tflops_geomean:.1f}")
    

if __name__ == "__main__":
    main()
