"""Head-major Hopper decode against an independent attention and FP8 reference."""

import pytest
import torch
from quant import KVCacheLayout, quantize_k_cache

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="requires Hopper",
)


def make_case(tokens, extra):
    gen = torch.Generator(device="cuda").manual_seed(701 + tokens)

    def scope(width):
        # These values are exactly representable by the 584-byte cache encoding.
        raw = torch.randint(-8, 9, (24, 32, 1, 512), device="cuda", generator=gen)
        raw = raw.to(torch.bfloat16) / 8
        kv = quantize_k_cache(raw, KVCacheLayout.V4_FP8Sparse)
        indices = torch.randint(
            0, 24 * 32, (tokens, width), dtype=torch.int32, device="cuda", generator=gen
        )
        indices[:, 17::37] = -1
        lengths = torch.full((tokens,), width, dtype=torch.int32, device="cuda")
        if tokens == 1:
            indices[:, 1:] = -1
        else:
            lengths[::5], lengths[1::5], lengths[2::5] = 0, 1, width - 7
        return kv, indices, lengths, raw.view(-1, 512)

    q = torch.randn(
        (tokens, 64, 512), dtype=torch.bfloat16, device="cuda", generator=gen
    )
    angles = torch.randn((256, 32), device="cuda", generator=gen)
    positions = torch.randint(0, 256, (tokens,), device="cuda", generator=gen)
    kv, indices, lengths, raw = scope(128)
    args = {
        "q": q,
        "k_cache": kv,
        "indices_in_kvcache": indices,
        "token_positions": positions,
        "cos_sin_cache": torch.cat((angles.cos(), angles.sin()), dim=-1),
        "sm_scale": 512**-0.5,
    }
    if tokens > 1:
        args.update(
            topk_length=lengths, attn_sink=torch.randn(64, device="cuda", generator=gen)
        )
    if extra:
        kv, indices, lengths, extra_raw = scope(512)
        args.update(
            extra_k_cache=kv,
            extra_indices_in_kvcache=indices,
            extra_topk_length=lengths,
        )
    else:
        extra_raw = None
    return args, raw, extra_raw


def rotate(x, positions, table, inverse=False):
    cos, sin = table[positions, None].chunk(2, dim=-1)
    a, b = x[..., 448::2].float(), x[..., 449::2].float()
    out = x.clone()
    if inverse:
        out[..., 448::2] = torch.addcmul(b * sin, a, cos)
        out[..., 449::2] = torch.addcmul(-a * sin, b, cos)
    else:
        out[..., 448::2] = torch.addcmul(-b * sin, a, cos)
        out[..., 449::2] = torch.addcmul(b * cos, a, sin)
    return out


def reference(args, raw, extra_raw):
    def gather(cache, slots, lengths):
        valid = slots >= 0
        if lengths is not None:
            valid &= torch.arange(slots.size(1), device=slots.device) < lengths[:, None]
        return cache[slots.clamp_min(0).long()], valid

    keys, valid = gather(raw, args["indices_in_kvcache"], args.get("topk_length"))
    if extra_raw is not None:
        extra, extra_valid = gather(
            extra_raw, args["extra_indices_in_kvcache"], args["extra_topk_length"]
        )
        keys, valid = (
            torch.cat((keys, extra), dim=1),
            torch.cat((valid, extra_valid), dim=1),
        )
    positions, table = args["token_positions"], args["cos_sin_cache"]
    q = rotate(args["q"], positions, table)
    scores = (q.float() @ keys.float().transpose(1, 2)) * args["sm_scale"]
    scores.masked_fill_(~valid[:, None], -torch.inf)
    lse = scores.logsumexp(-1)
    denom = torch.logaddexp(lse, args["attn_sink"]) if "attn_sink" in args else lse
    probs = torch.exp(scores - denom.nan_to_num(neginf=0)[:, :, None])
    y = rotate((probs @ keys.float()).bfloat16(), positions, table, inverse=True)
    return y.float().reshape(-1, 8, 32, 128), lse.masked_fill(
        ~valid.any(-1)[:, None], torch.inf
    )


@pytest.mark.parametrize(("tokens", "extra"), [(1, False), (4, True), (79, True)])
def test_head_major_attention_and_fp8_layout(tokens, extra):
    from flash_mla.fused_norm_rope_attn_rope_cast import decode_head_major

    args, raw, extra_raw = make_case(tokens, extra)
    x, scales, lse = decode_head_major(**args)
    want, want_lse = reference(args, raw, extra_raw)
    torch.testing.assert_close(lse, want_lse, atol=2e-5, rtol=2e-5)
    assert x.shape == (tokens, 8, 4096) and x.dtype == torch.float8_e4m3fn
    assert scales.shape == (tokens, 8, 32) and scales.stride(0) == 1
    assert scales.dtype == torch.float32
    mantissa, _ = torch.frexp(scales)
    assert torch.all(mantissa == 0.5)
    values = x.float().reshape_as(want)
    if tokens == 1:
        # With one valid key the softmax weight is exactly one.
        exponent = (want.abs().amax(-1).clamp_min(1e-4) / 448).log2().ceil()
        assert torch.equal(scales, exponent.exp2())
        fp8 = (want / exponent.exp2().unsqueeze(-1)).to(torch.float8_e4m3fn)
        assert torch.equal(x.view(torch.uint8), fp8.view(torch.uint8).reshape_as(x))
    else:
        dequant = values * scales.unsqueeze(-1)
        empty = want_lse.isposinf().all(-1)
        assert torch.all(dequant[empty] == 0)
        assert torch.all(scales[empty] == 2**-22)
        # Includes E4M3 rounding and the BF16 probability operands used by WGMMA.
        assert (dequant - want).norm() / want.norm() < 0.035


def test_head_major_scale_uses_all_128_channels():
    from flash_mla.fused_norm_rope_attn_rope_cast import decode_head_major

    args, raw, _ = make_case(1, extra=False)
    stripes = torch.full((4, 128), 0.5, device="cuda", dtype=torch.bfloat16)
    for stripe, channel in enumerate([0, 45, 94, 127]):
        stripes[stripe, channel] = 2 ** (stripe + 1)
    row = stripes.flatten()
    raw.copy_(row)
    args["k_cache"] = quantize_k_cache(
        raw.view(24, 32, 1, 512), KVCacheLayout.V4_FP8Sparse
    )
    args["cos_sin_cache"][:, :32].fill_(1)
    args["cos_sin_cache"][:, 32:].zero_()
    x, scales, _ = decode_head_major(**args)
    want = row.float().expand(1, 8, 8, 512).reshape(1, 8, 32, 128)
    expected_scales = (want.amax(-1) / 448).log2().ceil().exp2()
    assert torch.equal(scales, expected_scales)
    assert torch.equal(x.float().reshape_as(want) * scales[..., None], want)


def test_head_major_graph_reuses_sliced_outputs():
    from flash_mla.fused_norm_rope_attn_rope_cast import decode_head_major

    n = 5
    args, _, _ = make_case(n, extra=True)
    x = torch.empty((n + 2, 8, 4096), dtype=torch.float8_e4m3fn, device="cuda")
    sf = torch.full((8, 35, 12), -1, dtype=torch.float32, device="cuda")
    x.view(torch.uint8).fill_(255)
    out = x[1:-1], sf[:, :32, 1 : n + 1].permute(2, 0, 1)
    decode_head_major(**args, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = decode_head_major(**args, out=out)
    args["token_positions"].add_(7).remainder_(256)
    for key in ("topk_length", "extra_topk_length"):
        args[key].copy_(args[key].flip((0,)))
    graph.replay()
    ref = decode_head_major(**args)
    assert torch.equal(got[0].view(torch.uint8), ref[0].view(torch.uint8))
    assert torch.equal(got[1], ref[1]) and torch.equal(got[2], ref[2])
    assert all(a.data_ptr() == b.data_ptr() for a, b in zip(got, out))
    assert torch.all(x[:: n + 1].view(torch.uint8) == 255)
    assert (
        torch.all(sf[:, 32:] == -1)
        and torch.all(sf[:, :, :1] == -1)
        and torch.all(sf[:, :, n + 1 :] == -1)
    )


def test_head_major_accepts_compact_window_and_rejects_mixed_formats():
    from flash_mla.fused_norm_rope_attn_rope_cast import decode_head_major

    args, _, _ = make_case(1, extra=False)
    compact = torch.zeros((24, 32, 1, 528), device="cuda", dtype=torch.uint8)
    x, sf, _ = decode_head_major(**dict(args, k_cache=compact))
    assert (x.float() == 0).all() and (sf == 2**-22).all()

    args, _, _ = make_case(1, extra=True)
    with pytest.raises(RuntimeError):
        decode_head_major(**dict(args, k_cache=compact))
    with pytest.raises(RuntimeError):
        decode_head_major(**dict(args, k_cache=compact, extra_k_cache=compact))
    with pytest.raises(RuntimeError):
        decode_head_major(**dict(args, k_cache=compact[..., :288]))


def test_head_major_requires_fp32_output_scales():
    from flash_mla.fused_norm_rope_attn_rope_cast import decode_head_major

    args, _, _ = make_case(1, extra=False)
    x, sf, _ = decode_head_major(**args)
    with pytest.raises(RuntimeError, match="float32 scales for head-major decode"):
        decode_head_major(**args, out=(x, sf.view(torch.int32)))
