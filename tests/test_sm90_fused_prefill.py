"""SM90 prefill against the BF16 sparse kernel and the head-major K128 layout."""

import pytest
import torch
from test_sm90_fused_decode import make_case as make_decode_case
from test_sm90_fused_decode import rotate

from flash_mla import flash_mla_sparse_fwd
from flash_mla.fused_norm_rope_attn_rope_cast import (
    decode_head_major,
    prefill_head_major,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="requires Hopper",
)


def make_prefill(tokens, width, variable):
    gen = torch.Generator(device="cuda").manual_seed(1509 + width)
    q = torch.randn(
        (tokens, 64, 512), device="cuda", dtype=torch.bfloat16, generator=gen
    )
    kv = torch.randn((1021, 1, 512), device="cuda", dtype=torch.bfloat16, generator=gen)
    indices = torch.randint(
        0, len(kv), (tokens, 1, width), device="cuda", dtype=torch.int32, generator=gen
    )
    indices[..., 5::13] = -1
    indices[..., 8::17] = len(kv)
    angles = torch.randn((256, 32), device="cuda", generator=gen)
    pos = torch.randint(0, len(angles), (tokens,), device="cuda", generator=gen)
    args = {
        "q": q,
        "kv": kv,
        "indices": indices,
        "token_positions": pos,
        "cos_sin_cache": torch.cat((angles.cos(), angles.sin()), -1),
        "sm_scale": 512**-0.5,
    }
    if variable:
        lengths = [0, 1, 63, 64, 65, width - 1, width]
        args["topk_length"] = (
            torch.tensor(lengths, device="cuda", dtype=torch.int32)
            .clamp(0, width)
            .repeat((tokens + len(lengths) - 1) // len(lengths))[:tokens]
        )
        sink = torch.randn(64, device="cuda", generator=gen)
        sink[0], sink[1] = torch.inf, -torch.inf
        args["attn_sink"] = sink
    return args


def reference(args):
    pos, table = args["token_positions"], args["cos_sin_cache"]
    q = rotate(args["q"], pos, table)
    indices = args["indices"]
    # The BF16 SM90 kernel processes pairs of 64-column KV tiles.
    width = max(128, (indices.size(-1) + 127) // 128 * 128)
    indices = torch.nn.functional.pad(indices, (0, width - indices.size(-1)), value=-1)
    y, max_logits, lse = flash_mla_sparse_fwd(
        q,
        args["kv"],
        indices,
        args["sm_scale"],
        topk_length=args.get("topk_length"),
        attn_sink=args.get("attn_sink"),
    )
    y = rotate(y, pos, table, inverse=True).float().reshape(-1, 8, 32, 128)
    sf = (y.abs().amax(-1).clamp_min(1e-4) / 448).log2().ceil().exp2()
    x = (y / sf[..., None]).to(torch.float8_e4m3fn).flatten(2)
    return x, sf, max_logits, lse


def assert_outputs(actual, expected):
    assert torch.equal(actual[0].view(torch.uint8), expected[0].view(torch.uint8))
    for got, want in zip(actual[1:], expected[1:], strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize(
    "tokens,width,variable",
    [
        (1, 1, False),
        (5, 0, False),
        (9, 129, True),
        (17, 128, True),
        (79, 640, True),
        (16, 640, False),
    ],
)
def test_prefill_matches_separate_rope_attention_and_cast(tokens, width, variable):
    args = make_prefill(tokens, width, variable)
    q_before = args["q"].clone()
    actual = prefill_head_major(**args)
    assert actual[1].stride(0) == 1
    assert_outputs(actual, reference(args))
    assert torch.equal(args["q"], q_before)


def test_prefill_accepts_empty_query_batch():
    actual = prefill_head_major(**make_prefill(0, 640, True))
    assert [tuple(v.shape) for v in actual] == [
        (0, 8, 4096),
        (0, 8, 32),
        (0, 64),
        (0, 64),
    ]


def test_prefill_against_dense_masked_attention():
    args = make_prefill(7, 13, True)
    x, sf, max_logits, lse = prefill_head_major(**args)
    pos, table = args["token_positions"], args["cos_sin_cache"]
    slots = args["indices"][:, 0]
    valid = (slots >= 0) & (slots < len(args["kv"]))
    valid &= torch.arange(slots.size(1), device="cuda") < args["topk_length"][:, None]
    keys = args["kv"][slots.clamp(0, len(args["kv"]) - 1).long(), 0].float()
    q = rotate(args["q"], pos, table).float()
    scores = (q @ keys.transpose(1, 2)) * args["sm_scale"]
    scores.masked_fill_(~valid[:, None], -torch.inf)
    want_lse = scores.logsumexp(-1)
    torch.testing.assert_close(max_logits, scores.amax(-1), rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(
        lse,
        want_lse.masked_fill(~valid.any(-1)[:, None], torch.inf),
        rtol=2e-5,
        atol=2e-5,
    )
    denominator = torch.logaddexp(want_lse, args["attn_sink"])
    probs = (scores - denominator[..., None]).exp().masked_fill(~valid[:, None], 0)
    want = rotate((probs @ keys).bfloat16(), pos, table, inverse=True).float()
    got = x.float().reshape(-1, 8, 32, 128) * sf[..., None]
    assert (got.reshape_as(want) - want).norm() / want.norm() < 0.035


def test_missing_kv_rows_produce_the_empty_attention_result():
    args = make_prefill(3, 65, False)
    args["kv"] = args["kv"][:0]
    x, sf, max_logits, lse = prefill_head_major(**args)
    assert torch.all(x.float() == 0) and torch.all(sf == 2**-22)
    assert max_logits.isneginf().all() and lse.isposinf().all()


def test_mixed_graph_writes_disjoint_decode_and_prefill_rows():
    decode_args, _, _ = make_decode_case(3, extra=True)
    prefill_args = make_prefill(7, 633, True)
    x = torch.empty((12, 8, 4096), device="cuda", dtype=torch.float8_e4m3fn)
    x.view(torch.uint8).fill_(255)
    storage = torch.full((8, 35, 16), -1.0, device="cuda")
    sf = storage[:, :32].permute(2, 0, 1)
    p, d = (x[4:11], sf[4:11]), (x[1:4], sf[1:4])
    prefill_head_major(**prefill_args, out=p)
    decode_head_major(**decode_args, out=d)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        prefill = prefill_head_major(**prefill_args, out=p)
        decode = decode_head_major(**decode_args, out=d)
    prefill_args["topk_length"].copy_(prefill_args["topk_length"].flip((0,)))
    prefill_args["token_positions"].add_(7).remainder_(256)
    decode_args["token_positions"].add_(11).remainder_(256)
    graph.replay()
    assert_outputs(prefill, reference(prefill_args))
    assert_outputs(decode, decode_head_major(**decode_args))
    for result, pair in ((prefill, p), (decode, d)):
        assert all(
            v.data_ptr() == buf.data_ptr()
            for v, buf in zip(result[:2], pair, strict=True)
        )
    assert torch.all(x[::11].view(torch.uint8) == 255)
    assert torch.all(sf[0] == -1) and torch.all(sf[11:] == -1)
    assert torch.all(storage[:, 32:] == -1)
