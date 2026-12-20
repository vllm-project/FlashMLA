# SPDX-License-Identifier: Apache-2.0
"""Coverage for a caller-owned BF16 slice of an entire batch."""
import pytest
import torch
from test_sm90_fused_prefill import make_prefill, rotate
from flash_mla import flash_mla_sparse_fwd
from flash_mla.fused_norm_rope_attn_rope_cast import prefill_head_major

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="requires SM90a",
)


@pytest.mark.parametrize("width", [128, 640])
@pytest.mark.parametrize("variable", [True, False])
def test_grouped_replay(width, variable):
    args = make_prefill(11, width, variable)
    group = torch.full((8, 17, 4096), -123.0, device="cuda", dtype=torch.bfloat16)
    dest = group[:, 3:14]
    pos, cs = args["token_positions"], args["cos_sin_cache"]
    prefill_head_major(**args, out_bf16=dest)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y, sf, high, lse = prefill_head_major(**args, out_bf16=dest)
    assert sf is None and y.data_ptr() == dest.data_ptr()
    for _ in range(2):
        pos.add_(17).remainder_(len(cs))
        if variable:
            args["topk_length"].copy_(args["topk_length"].roll(3))
        graph.replay()
        q = rotate(args["q"], pos, cs)
        base, h, l = flash_mla_sparse_fwd(
            q, args["kv"], args["indices"], args["sm_scale"],
            topk_length=args.get("topk_length"), attn_sink=args.get("attn_sink"),
        )
        want = rotate(base, pos, cs, inverse=True).view(11, 8, 4096).transpose(0, 1)
        for got, ref in ((y, want), (high, h), (lse, l)):
            torch.testing.assert_close(got, ref, rtol=0, atol=0)
        assert (group[:, :3] == -123).all() and (group[:, 14:] == -123).all()


def test_multiple_chunks_and_empty():
    dest = torch.empty((8, 15, 4096), dtype=torch.bfloat16, device="cuda")
    first = torch.empty_like(dest)
    for lo, hi in ((0, 7), (7, 14), (14, 15), (15, 15)):
        args = make_prefill(hi - lo, 640, True)
        local = dest[:, lo:hi].contiguous().clone()
        prefill_head_major(**args, out_bf16=local)
        first[:, lo:hi].copy_(local)
        prefill_head_major(**args, out_bf16=dest[:, lo:hi])
    assert torch.equal(first, dest)


def test_grouped_contract():
    args = make_prefill(3, 128, False)
    y = torch.empty((8, 3, 4096), dtype=torch.bfloat16, device="cuda")
    for bad in (y.float(), y[..., ::2], y[:1].expand_as(y), y.transpose(0, 1)):
        with pytest.raises(RuntimeError):
            prefill_head_major(**args, out_bf16=bad)
    with pytest.raises(ValueError):
        prefill_head_major(**args, out=(y, y), out_bf16=y)
