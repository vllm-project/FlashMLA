import math
import pytest
import torch

import flash_mla


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _rotate_rope(x: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor, inverse: bool) -> torch.Tensor:
    angles = cos_sin[positions]
    cos = angles[:, None, :32]
    sin = angles[:, None, 32:]
    if inverse:
        sin = -sin
    out = x.clone()
    even = out[..., 448::2].float()
    odd = out[..., 449::2].float()
    out[..., 448::2] = (even * cos - odd * sin).to(torch.bfloat16)
    out[..., 449::2] = (odd * cos + even * sin).to(torch.bfloat16)
    return out


def _pack_mxfp8_528(bf16_kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [blocks, page_size, 512] BF16 keys into 528-byte MXFP8 records."""
    flat = bf16_kv.float().reshape(-1, 16, 32)
    amax = flat.abs().amax(dim=-1).clamp_min(1e-12)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127).to(torch.int32)
    e8m0 = (exp + 127).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(amax), exp)
    q = (flat / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    packed = torch.cat(
        [q.view(torch.uint8).reshape(-1, 512), e8m0.reshape(-1, 16)], dim=-1
    ).reshape(*bf16_kv.shape[:2], 528)
    dequant = (q.float() * scale.unsqueeze(-1)).reshape_as(bf16_kv)
    return packed.contiguous(), dequant


def _pack_nvfp4_288(bf16_kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [blocks, page_size, 512] BF16 keys into 288-byte NVFP4 E2M1/E4M3 records."""
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=bf16_kv.device)
    flat = bf16_kv.float().reshape(-1, 32, 16)
    amax = flat.abs().amax(dim=-1).clamp_min(1e-12)
    scale_fp8 = (amax / 6.0).to(torch.float8_e4m3fn)
    scale = scale_fp8.float().clamp_min(1e-12)
    scaled = flat / scale.unsqueeze(-1)
    sign = (scaled < 0).to(torch.uint8) << 3
    mag = scaled.abs().unsqueeze(-1)
    code = (mag - levels).abs().argmin(dim=-1).to(torch.uint8)
    nibble = sign | code
    packed_vals = (nibble[..., 0::2] | (nibble[..., 1::2] << 4)).reshape(-1, 256)
    packed = torch.cat(
        [packed_vals, scale_fp8.view(torch.uint8).reshape(-1, 32)], dim=-1
    ).reshape(*bf16_kv.shape[:2], 288)
    sign_f = torch.where((nibble & 8) != 0, -1.0, 1.0)
    dequant = (sign_f * levels[(nibble & 7).long()] * scale.unsqueeze(-1)).reshape_as(bf16_kv)
    return packed.contiguous(), dequant


def _ref_decode_fp32(
    q: torch.Tensor,
    swa_dequant: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    extra_dequant: torch.Tensor | None,
    extra_indices: torch.Tensor | None,
    extra_lens: torch.Tensor | None,
    sink: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    rows = q.shape[0]
    swa_flat = swa_dequant.reshape(-1, 512)
    extra_flat = extra_dequant.reshape(-1, 512) if extra_dequant is not None else None
    out = torch.zeros_like(q, dtype=torch.float32)
    for r in range(rows):
        ks = []
        n_swa = int(swa_lens[r].item())
        if n_swa > 0:
            idx = swa_indices[r, :n_swa]
            idx = idx[(idx >= 0) & (idx < swa_flat.shape[0])]
            if idx.numel() > 0:
                ks.append(swa_flat[idx])
        if extra_flat is not None and extra_indices is not None and extra_lens is not None:
            n_ext = int(extra_lens[r].item())
            if n_ext > 0:
                idx = extra_indices[r, :n_ext]
                idx = idx[(idx >= 0) & (idx < extra_flat.shape[0])]
                if idx.numel() > 0:
                    ks.append(extra_flat[idx])
        if not ks:
            continue
        k = torch.cat(ks, dim=0)
        logits = (q[r].float() @ k.T) * sm_scale
        max_v = torch.maximum(logits.max(dim=-1, keepdim=True).values, sink[:, None])
        probs = torch.exp(logits - max_v)
        denom = probs.sum(dim=-1, keepdim=True) + torch.exp(sink[:, None] - max_v)
        out[r] = (probs / denom) @ k
    return out.to(torch.bfloat16)


@pytest.mark.skipif(not _is_sm90(), reason="Requires SM90a (Hopper) GPU")
@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("num_splits", [1, 2])
@pytest.mark.parametrize("fuse_rope", [False, True])
@torch.inference_mode()
def test_h64_compact_decode_matches_fp32_reference(dual: bool, num_splits: int, fuse_rope: bool):
    torch.manual_seed(42)
    device = torch.device("cuda")
    rows = 4
    q = torch.randn((rows, 64, 512), dtype=torch.bfloat16, device=device) * 0.2
    swa_raw = torch.randn((4, 64, 512), dtype=torch.bfloat16, device=device) * 0.2
    swa_kv, swa_deq = _pack_mxfp8_528(swa_raw)
    swa_indices = torch.randint(0, 4 * 64, (rows, 128), dtype=torch.int32, device=device)
    swa_lens = torch.tensor([0, 17, 64, 128], dtype=torch.int32, device=device)

    extra_kv = extra_deq = extra_indices = extra_lens = None
    if dual:
        extra_raw = torch.randn((8, 64, 512), dtype=torch.bfloat16, device=device) * 0.2
        extra_kv, extra_deq = _pack_nvfp4_288(extra_raw)
        extra_indices = torch.randint(0, 8 * 64, (rows, 512), dtype=torch.int32, device=device)
        extra_lens = torch.tensor([0, 65, 256, 512], dtype=torch.int32, device=device)

    sink = torch.randn((64,), dtype=torch.float32, device=device) * 0.5
    positions = torch.tensor([0, 5, 19, 31], dtype=torch.int64, device=device)
    phase = torch.arange(64, device=device, dtype=torch.float32)[:, None] * torch.linspace(0.01, 0.1, 32, device=device)
    cos_sin = torch.cat([phase.cos(), phase.sin()], dim=-1).contiguous()
    sm_scale = 1.0 / math.sqrt(512.0)

    got, _ = flash_mla.flash_mla_sparse_decode_h64_compact(
        q,
        swa_kv,
        swa_indices,
        swa_lens,
        sink,
        extra_kv=extra_kv,
        extra_indices=extra_indices,
        extra_topk_length=extra_lens,
        positions=positions if fuse_rope else None,
        cos_sin=cos_sin if fuse_rope else None,
        sm_scale=sm_scale,
        fuse_q_rope=fuse_rope,
        fuse_o_inv_rope=fuse_rope,
        num_splits=num_splits,
    )

    q_ref = _rotate_rope(q, positions, cos_sin, inverse=False) if fuse_rope else q
    expected = _ref_decode_fp32(
        q_ref, swa_deq, swa_indices, swa_lens, extra_deq, extra_indices, extra_lens, sink, sm_scale
    )
    if fuse_rope:
        expected = _rotate_rope(expected, positions, cos_sin, inverse=True)

    assert torch.count_nonzero(got[0]) == 0
    rel = (got[1:].float() - expected[1:].float()).norm() / expected[1:].float().norm().clamp_min(1e-6)
    assert rel < 0.02, f"relative L2 error {rel:.4f} exceeded tolerance"
