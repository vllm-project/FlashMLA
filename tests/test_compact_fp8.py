# SPDX-License-Identifier: Apache-2.0
"""Compare native K128 epilogues with an independent cast of #48 BF16."""
import pytest
import torch
import flash_mla
from flash_mla.fused_norm_rope_attn_rope_cast import (
    decode_head_major,
    prefill_head_major,
)
from test_flash_mla_h64_compact_decode import _pack_mxfp8_528, _pack_nvfp4_288
from test_sm90_fused_prefill import (
    assert_outputs as assert_prefill_outputs,
    make_prefill,
    reference as prefill_reference,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="requires SM90a",
)


def make_inputs(dual, rows=8):
    rng = torch.Generator(device="cuda").manual_seed(721 + rows)
    def rand(*sizes):
        return torch.randn(sizes, generator=rng, device="cuda", dtype=torch.bfloat16) * 0.3

    def indices(width, count):
        x = torch.randint(0, count, (rows, width), device="cuda", dtype=torch.int32, generator=rng)
        x[:, 1::29] = -1
        x[:, 3::47] = count
        return x

    def lens(w):
        return torch.tensor([0, 1, 63, 64, 65, w-1, w, w], dtype=torch.int32,
                            device="cuda").repeat((rows+7)//8)[:rows]

    theta = rand(256, 32).float()
    sw, _ = _pack_mxfp8_528(rand(9, 32, 512))
    args = dict(q=rand(rows, 64, 512), k_cache=sw.unsqueeze(2),
                indices_in_kvcache=indices(128, 288), topk_length=lens(128),
                token_positions=torch.arange(rows, device="cuda") % 256,
                cos_sin_cache=torch.cat((theta.cos(), theta.sin()), -1),
                sm_scale=512**-0.5, attn_sink=rand(64).float())
    if dual:
        cp, _ = _pack_nvfp4_288(rand(32, 32, 512))
        args.update(extra_k_cache=cp.unsqueeze(2), extra_indices_in_kvcache=indices(512, 1024),
                    extra_topk_length=lens(512))
    return args


def reference(a, splits):
    extra = a.get("extra_k_cache")
    bf, lse = flash_mla.flash_mla_sparse_decode_h64_compact(
        a["q"], a["k_cache"].squeeze(2), a["indices_in_kvcache"],
        a["topk_length"], a["attn_sink"],
        extra_kv=extra.squeeze(2) if extra is not None else None,
        extra_indices=a.get("extra_indices_in_kvcache"),
        extra_topk_length=a.get("extra_topk_length"),
        positions=a["token_positions"], cos_sin=a["cos_sin_cache"], sm_scale=a["sm_scale"],
        fuse_q_rope=True, fuse_o_inv_rope=True, num_splits=splits,
    )
    v = bf.float().view(-1, 8, 32, 128)
    scale = (v.abs().amax(-1).clamp_min(1.e-4) / 448).log2().ceil().exp2()
    return (v / scale[..., None]).to(torch.float8_e4m3fn).flatten(2), scale, lse


@pytest.mark.parametrize("dual", [True, False])
@pytest.mark.parametrize("splits", [0, 1, 2])
def test_compact_output(dual, splits):
    a = make_inputs(dual)
    n = len(a["q"])
    x = torch.empty((n+4, 8, 4096), dtype=torch.float8_e4m3fn, device="cuda")
    x.view(torch.uint8).fill_(255)
    sf = torch.full((8, 32, n+8), -1., device="cuda").permute(2, 0, 1)
    dest = (x[2:n+2], sf[2:n+2])
    decode_head_major(**a, num_splits=splits, out=dest)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = decode_head_major(**a, num_splits=splits, out=dest)
    for _ in range(2):
        a["token_positions"].add_(3)
        a["topk_length"].copy_(a["topk_length"].roll(2))
        graph.replay()
        ref = reference(a, splits)
        assert got[0].data_ptr() == dest[0].data_ptr()
        assert got[1].data_ptr() == dest[1].data_ptr()
        assert torch.equal(got[0].view(torch.uint8), ref[0].view(torch.uint8))
        assert torch.equal(got[1], ref[1])
        torch.testing.assert_close(got[2], ref[2], rtol=2e-5, atol=2e-5)
        for t in (x[:2], x[n+2:]):
            assert (t.view(torch.uint8) == 255).all()
        assert (sf[:2] == -1).all() and (sf[n+2:] == -1).all()


@pytest.mark.parametrize("dual", [True, False])
def test_optional_lengths_and_sinks(dual):
    a = make_inputs(dual)
    for k in ("attn_sink", "topk_length", "extra_topk_length"):
        a.pop(k, None)
    got = decode_head_major(**a, num_splits=2)
    ref = decode_head_major(**a, num_splits=1)
    torch.testing.assert_close(got[2], ref[2], rtol=2e-5, atol=2e-5)
    assert got[0].float().isfinite().all()


def test_compact_invalid():
    a = make_inputs(True)
    with pytest.raises(RuntimeError):
        decode_head_major(**a, num_splits=11)
    with pytest.raises(RuntimeError):
        decode_head_major(**dict(a, extra_k_cache=a["k_cache"]))


@pytest.mark.parametrize("splits", [1, 2])
def test_compact_mixed_graph_writes_disjoint_decode_and_prefill_rows(splits):
    decode_args = make_inputs(dual=True, rows=3)
    prefill_args = make_prefill(7, 633, True)
    x = torch.empty((12, 8, 4096), device="cuda", dtype=torch.float8_e4m3fn)
    x.view(torch.uint8).fill_(255)
    storage = torch.full((8, 35, 16), -1.0, device="cuda")
    sf = storage[:, :32].permute(2, 0, 1)
    p, d = (x[4:11], sf[4:11]), (x[1:4], sf[1:4])
    prefill_head_major(**prefill_args, out=p)
    decode_head_major(**decode_args, num_splits=splits, out=d)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        prefill = prefill_head_major(**prefill_args, out=p)
        decode = decode_head_major(**decode_args, num_splits=splits, out=d)
    prefill_args["topk_length"].copy_(prefill_args["topk_length"].flip((0,)))
    prefill_args["token_positions"].add_(7).remainder_(256)
    decode_args["topk_length"].copy_(decode_args["topk_length"].flip((0,)))
    decode_args["token_positions"].add_(11).remainder_(256)
    graph.replay()
    assert_prefill_outputs(prefill, prefill_reference(prefill_args))
    ref = reference(decode_args, splits)
    assert torch.equal(decode[0].view(torch.uint8), ref[0].view(torch.uint8))
    assert torch.equal(decode[1], ref[1])
    torch.testing.assert_close(decode[2], ref[2], rtol=2e-5, atol=2e-5)
    for result, pair in ((prefill, p), (decode, d)):
        assert all(
            v.data_ptr() == buf.data_ptr()
            for v, buf in zip(result[:2], pair, strict=True)
        )
    assert torch.all(x[::11].view(torch.uint8) == 255)
    assert torch.all(sf[0] == -1) and torch.all(sf[11:] == -1)
    assert torch.all(storage[:, 32:] == -1)
