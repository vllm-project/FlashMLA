"""Workload, vLLM output adapter and correctness checks for Hopper sparse decode."""

import math
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

# Use the same cache codec and independent math reference as the operator tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from quant import KVCacheLayout, dequantize_k_cache, quantize_k_cache
from test_sm90_fused_decode import reference, rotate


def make_inputs(requests, seed):
    queries = 4 * requests
    torch.manual_seed(seed + requests)

    def cache_and_indices(length, topk):
        pages = length // 32
        page_map = torch.randperm(requests * pages, device="cuda").view(requests, pages)
        chosen = torch.rand((queries, length), device="cuda").topk(topk).indices
        chosen = chosen.view(requests, -1)
        slots = page_map.gather(1, chosen // 32) * 32 + chosen % 32

        page_bytes = 32 * 584
        stride = math.ceil(page_bytes / 576) * 576
        storage = torch.empty(
            (requests * pages, stride), dtype=torch.uint8, device="cuda"
        )
        cache = storage[:, :page_bytes].view(-1, 32, 1, 584)
        for chunk in cache.split(512):
            raw = torch.randn(
                (*chunk.shape[:-1], 512), dtype=torch.bfloat16, device="cuda"
            )
            raw.mul_(0.1).clamp_(-1, 1)
            chunk.copy_(
                quantize_k_cache(raw, KVCacheLayout.V4_FP8Sparse).view(torch.uint8)
            )
        # Seven block scales and a padding byte follow each row in the scale plane.
        storage[:, 32 * 576 : page_bytes].view(-1, 32, 8)[:, :, 7].zero_()
        return cache, slots.int().view(queries, topk)

    swa, indices = cache_and_indices(128, 128)
    c2, extra_indices = cache_and_indices(32768, 512)
    positions = torch.randint(131072, (queries,), device="cuda")
    freq = 100000.0 ** (-torch.arange(32, device="cuda") / 32.0)
    phase = torch.outer(torch.arange(131072, device="cuda").float(), freq)
    table = torch.cat((phase.cos(), phase.sin()), dim=1)
    q = torch.randn((queries, 64, 512), device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(64, device="cuda")
    mask = torch.randn_like(sink)
    sink[mask > 0.5] = torch.inf
    sink[mask < -0.5] = -torch.inf
    kv = torch.randn((queries, 512), device="cuda", dtype=torch.bfloat16) * 0.1
    slots = indices[::4, :4].long().reshape(-1)
    assert slots.unique().numel() == queries
    args = {
        "q": q,
        "k_cache": swa,
        "indices_in_kvcache": indices,
        "extra_k_cache": c2,
        "extra_indices_in_kvcache": extra_indices,
        "token_positions": positions,
        "cos_sin_cache": table,
        "attn_sink": sink,
        "sm_scale": 512**-0.5,
        "topk_length": torch.full((queries,), 128, dtype=torch.int32, device="cuda"),
        "extra_topk_length": torch.full(
            (queries,), 512, dtype=torch.int32, device="cuda"
        ),
    }
    return args, kv, slots


def output_buffers(n):
    x = torch.empty((n, 8, 4096), dtype=torch.float8_e4m3fn, device="cuda")
    sf = torch.empty((8, 32, triton.cdiv(n, 4) * 4), dtype=torch.float32, device="cuda")
    return x, sf.permute(2, 0, 1)[:n]


@triton.jit
def inverse_rope_quant(y, x, sf, positions, angles, PAD: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1) * 8 + tl.arange(0, 8)
    channel = tl.arange(0, 512)
    pair = tl.arange(0, 256)
    offset = (token * 64 + head[:, None]) * 512 + channel[None, :]
    values = tl.load(y + offset).to(tl.float32)
    even, odd = tl.split(tl.reshape(values, (8, 256, 2)))
    phase = angles + tl.load(positions + token) * 64
    idx = tl.maximum(pair - 224, 0)
    c = tl.load(phase + idx)[None, :]
    s = tl.load(phase + 32 + idx)[None, :]
    re = tl.where(pair[None, :] >= 224, tl.fma(even, c, odd * s), even)
    im = tl.where(pair[None, :] >= 224, tl.fma(odd, c, -(even * s)), odd)
    rounded = tl.reshape(tl.join(re, im), (8, 4, 128)).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(rounded), axis=2), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
    exponent = ((bits - 1) >> 23) + 1
    inv = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    quantized = (rounded * inv[:, :, None]).to(tl.float8e4nv)
    tl.store(x + offset, tl.reshape(quantized, (8, 512)))
    words = head[:, None] * 4 + tl.arange(0, 4)[None, :]
    tl.store(sf + words * PAD + token, (exponent << 23).to(tl.float32, bitcast=True))


def native_inverse_rope(y, pos, table):
    from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import (
        fused_inv_rope_fp8_quant,
    )

    return fused_inv_rope_fp8_quant(
        y,
        pos,
        table,
        n_groups=8,
        heads_per_group=8,
        nope_dim=448,
        rope_dim=64,
        quant_group_size=128,
        tma_aligned_scales=False,
        quantize=False,
    )


def stock_pipeline(args, kv, slots, out, *, native_bf16=False):
    from vllm.third_party.flashmla.flash_mla_interface import (
        flash_mla_with_kvcache,
        get_mla_metadata,
    )

    q = args["q"]
    cache = args["k_cache"].flatten(1)
    assert cache.data_ptr() == args["k_cache"].data_ptr()
    pos, table = args["token_positions"], args["cos_sin_cache"]
    y = torch.empty_like(q[:, None])
    stock = {
        "k_cache": args["k_cache"],
        "block_table": None,
        "cache_seqlens": None,
        "head_dim_v": 512,
        "tile_scheduler_metadata": get_mla_metadata()[0],
        "softmax_scale": args["sm_scale"],
        "is_fp8_kvcache": True,
        "indices": args["indices_in_kvcache"][:, None],
        "attn_sink": args["attn_sink"],
        "extra_k_cache": args["extra_k_cache"],
        "extra_indices_in_kvcache": args["extra_indices_in_kvcache"][:, None],
        "topk_length": args["topk_length"],
        "extra_topk_length": args["extra_topk_length"],
        "out": y,
    }

    def rotate_and_insert():
        return torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
            q, kv, cache, slots, pos, table, 64, 1e-6, 32, False, False, True, False
        )

    def run():
        rotated = rotate_and_insert()
        _, lse = flash_mla_with_kvcache(q=rotated[:, None], **stock)
        if native_bf16:
            activation, empty = native_inverse_rope(y[:, 0], pos, table)
            return activation, empty, lse.reshape(len(q), 64)
        inverse_rope_quant[(len(q), 8)](
            y, *out, pos, table, out[1].stride(-1), num_warps=4, enable_fp_fusion=False
        )
        return *out, lse.reshape(len(q), 64)

    assert torch.equal(rotate_and_insert(), rotate(q, pos, table))
    x, sf, _ = run()
    grouped = rotate(y[:, 0], pos, table, inverse=True).float().reshape(-1, 8, 32, 128)
    if native_bf16:
        ref = grouped.reshape_as(x)
        assert x.dtype == torch.bfloat16 and sf.numel() == 0
        assert torch.equal(x.reshape(-1, 512)[:, :448], ref.reshape(-1, 512)[:, :448])
        assert (x.float() - ref).norm() / ref.norm() < 0.001
        return run
    exp = (grouped.abs().amax(-1).clamp_min(1e-4) / 448).log2().ceil()
    assert torch.equal(exp.exp2(), sf)
    expected = (grouped / exp.exp2()[..., None]).to(x.dtype).view(torch.uint8)
    assert torch.equal(expected, x.view(torch.uint8).reshape_as(expected))
    return run


def fused_pipeline(args, kv, slots, out):
    from flash_mla.fused_norm_rope_attn_rope_cast import decode_head_major

    def run():
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            kv,
            args["k_cache"].squeeze(2),
            slots,
            args["token_positions"],
            args["cos_sin_cache"],
            32,
            None,
            False,
        )
        return decode_head_major(**args, out=out)

    return run


def validate(args, stock, fused):
    for a, b in zip(stock, fused, strict=True):
        assert a.shape == b.shape and a.stride() == b.stride() and a.dtype == b.dtype

    def dequant(out):
        x, sf, _ = out
        return x.float().reshape(-1, 8, 32, 128) * sf[..., None]

    def errors(values, expected, lse, ref_lse, max_rms, max_lse):
        rms = ((values - expected).norm() / expected.norm()).item()
        diff = (lse - ref_lse).abs().max().item()
        assert rms < max_rms and diff < max_lse, (rms, diff)
        return {"dequant_relative_rms": rms, "lse_max_abs": diff}

    x, y = dequant(stock), dequant(fused)
    result = errors(y, x, fused[2], stock[2], 0.02, 2e-4)
    n = len(x)
    rows = [0, n // 2, n - 1]
    sample = {
        "q": args["q"][rows],
        "token_positions": args["token_positions"][rows],
        "cos_sin_cache": args["cos_sin_cache"],
        "sm_scale": args["sm_scale"],
        "attn_sink": args["attn_sink"],
    }
    sample["extra_topk_length"] = args["extra_topk_length"][rows]
    decoded = []
    for cache, indices in (
        ("k_cache", "indices_in_kvcache"),
        ("extra_k_cache", "extra_indices_in_kvcache"),
    ):
        slots = args[indices][rows].long()
        pages, local = (slots // 32).unique(return_inverse=True)
        sample[indices] = local * 32 + slots % 32
        decoded.append(
            dequantize_k_cache(args[cache][pages], KVCacheLayout.V4_FP8Sparse).reshape(
                -1, 512
            )
        )
    want, lse = reference(sample, *decoded)
    for name, values, out in (("stock", x, stock), ("fused", y, fused)):
        result[name + "_vs_fp32_sample"] = errors(
            values[rows], want, out[2][rows], lse, 0.035, 2e-5
        )
    return result
