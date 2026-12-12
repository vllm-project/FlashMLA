#!/usr/bin/env python3
"""Benchmark SM90 H64 compact (528/288) sparse decode on a single Hopper GPU.

Methodology (aligned with FlashMLA SM90 fused decode benchmarks):
- Paired synthetic KV pools quantized from identical underlying BF16 keys into
  both compact 528-byte MXFP8 SWA / 288-byte NVFP4 compressed records and
  584-byte V4_FP8Sparse records.
- Warmed torch.cuda.CUDAGraph per arm, cold-L2 scrub (max(128 MiB, 3 * L2))
  before every replay, and CUPTI GPU span (first kernel start -> last kernel
  completion, including inter-kernel gaps).
- Balanced cyclic + reversed round rotation across all arms; reports median of
  round medians, inter-round min/max, IQR, p95, kernel launches, and the actual
  split count launched by the kernel (derived from CUPTI grid dimensions).
- Verifies numerical accuracy against an FP32 reference before timing.

Protocols:
- ``attn-only`` (default, standalone FlashMLA, zero vLLM dependency):
  Pre-rotated BF16 Q -> BF16 attention output before inverse RoPE. Compares
  ``flash_mla_sparse_decode_h64_compact`` (auto splits, split=1, plus optional
  ``--sweep-splits``) against upstream ``flash_mla_with_kvcache`` on 584-byte
  KV with reused scheduler metadata.
- ``fused``:
  Unrotated BF16 Q -> inverse-rotated BF16 attention output with fused Q/O RoPE
  on ``flash_mla_sparse_decode_h64_compact``. Optional flags add external
  baselines in isolated spawn workers (so ``torch.ops._flashmla_C`` never
  collides): ``--with-vllm`` (vLLM 584 split-KV + external RoPE, optionally
  ``--with-cute`` for 528/288 CuTe and ``--with-wo-a`` for grouped BF16 / W8A8
  ``wo_a`` Endpoint 2) and ``--pr46-site DIR`` (``decode_head_major`` K128 FP8).

Examples:
    # Standalone H100/H20 BF16 attention-only comparison + split sweep
    python benchmark/bench_sm90_h64_compact_decode.py \\
        --protocol attn-only --modes dual --pos-list 1 \\
        --requests 1 4 8 16 24 32 39 40 48 64 65 128 \\
        --sweep-splits 1 2 3 4 5 6 8 10 --output attn_only.json

    # Full two-endpoint C3 comparison with vLLM and an isolated #46 install
    python benchmark/bench_sm90_h64_compact_decode.py \\
        --protocol fused --with-vllm --with-cute --with-wo-a \\
        --pr46-site /path/to/pr46-site-packages --output c3_two_endpoints.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import torch.multiprocessing as mp

N_GROUPS = 8
HEADS_PER_GROUP = 8
HEAD_DIM = 512
GROUP_DIM = HEADS_PER_GROUP * HEAD_DIM  # 4096
O_LORA_RANK = 1024
PAGE_SIZE = 32


# ---------------------------------------------------------------------------
# Pure-PyTorch quantization, dequantization, and reference helpers
# ---------------------------------------------------------------------------

def rotate_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    angles = cos_sin[positions]
    cos = angles[:, None, :32]
    sin = angles[:, None, 32:]
    even = x[..., 448::2].float()
    odd = x[..., 449::2].float()
    out = x.clone()
    if inverse:
        out[..., 448::2] = torch.addcmul(odd * sin, even, cos).to(torch.bfloat16)
        out[..., 449::2] = torch.addcmul(-even * sin, odd, cos).to(torch.bfloat16)
    else:
        out[..., 448::2] = torch.addcmul(-odd * sin, even, cos).to(torch.bfloat16)
        out[..., 449::2] = torch.addcmul(odd * cos, even, sin).to(torch.bfloat16)
    return out


def pack_mxfp8_528_chunk(bf16_kv: torch.Tensor) -> torch.Tensor:
    """Pack [pages, page_size, 512] BF16 -> [pages, page_size, 528] uint8 MXFP8."""
    flat = bf16_kv.float().reshape(-1, 16, 32)
    amax = flat.abs().amax(dim=-1).clamp_min(1e-12)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127).to(torch.int32)
    e8m0 = (exp + 127).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(amax), exp)
    q = (flat / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return torch.cat(
        [q.view(torch.uint8).reshape(-1, 512), e8m0.reshape(-1, 16)], dim=-1
    ).reshape(*bf16_kv.shape[:2], 528).contiguous()


def dequant_mxfp8_528(packed: torch.Tensor) -> torch.Tensor:
    flat = packed.reshape(-1, 528)
    q = flat[:, :512].view(torch.float8_e4m3fn).float().reshape(-1, 16, 32)
    e8m0 = flat[:, 512:].to(torch.int32) - 127
    scale = torch.ldexp(torch.ones_like(e8m0, dtype=torch.float32), e8m0)
    return (q * scale.unsqueeze(-1)).reshape(-1, 512)


def pack_nvfp4_288_chunk(bf16_kv: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """Pack [pages, page_size, 512] BF16 -> [pages, page_size, 288] uint8 NVFP4."""
    flat = bf16_kv.float().reshape(-1, 32, 16)
    amax = flat.abs().amax(dim=-1).clamp_min(1e-12)
    scale_fp8 = (amax / 6.0).to(torch.float8_e4m3fn)
    scale = scale_fp8.float().clamp_min(1e-12)
    scaled = flat / scale.unsqueeze(-1)
    sign = (scaled < 0).to(torch.uint8) << 3
    code = (scaled.abs().unsqueeze(-1) - levels).abs().argmin(dim=-1).to(torch.uint8)
    nibble = sign | code
    packed_vals = (nibble[..., 0::2] | (nibble[..., 1::2] << 4)).reshape(-1, 256)
    return torch.cat(
        [packed_vals, scale_fp8.view(torch.uint8).reshape(-1, 32)], dim=-1
    ).reshape(*bf16_kv.shape[:2], 288).contiguous()


def dequant_nvfp4_288(packed: torch.Tensor) -> torch.Tensor:
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed.device)
    flat = packed.reshape(-1, 288)
    vals = flat[:, :256]
    lo = vals & 0x0F
    hi = (vals >> 4) & 0x0F
    nibbles = torch.stack([lo, hi], dim=-1).reshape(-1, 32, 16)
    sign_f = torch.where((nibbles & 8) != 0, -1.0, 1.0)
    mag = levels[(nibbles & 7).long()]
    scale = flat[:, 256:].view(torch.float8_e4m3fn).float().unsqueeze(-1)
    return (sign_f * mag * scale).reshape(-1, 512)


def pack_v4_584_chunk(bf16_kv: torch.Tensor) -> torch.Tensor:
    """Pack [pages, page_size, 512] BF16 into V4_FP8Sparse [pages, page_size, 1, 584] uint8."""
    num_blocks, block_size, d = bf16_kv.shape
    assert d == 512
    bytes_per_token = 584
    size_per_block_padded = (block_size * bytes_per_token + 575) // 576 * 576
    backing = torch.zeros(
        (num_blocks, size_per_block_padded),
        dtype=torch.uint8,
        device=bf16_kv.device,
    )
    result = backing[:, : block_size * bytes_per_token]
    data_plane = result[:, : block_size * 576].view(num_blocks, block_size, 576)
    nope_dst = data_plane[:, :, :448].view(torch.float8_e4m3fn)
    rope_dst = data_plane[:, :, 448:].view(torch.bfloat16)
    scale_dst = (
        result[:, block_size * 576 :]
        .view(num_blocks, block_size, 8)[:, :, :7]
        .view(torch.float8_e8m0fnu)
    )
    rope_dst.copy_(bf16_kv[:, :, 448:])
    for tile_idx in range(7):
        lo = tile_idx * 64
        hi = lo + 64
        tile = bf16_kv[:, :, lo:hi].float()
        amax = tile.abs().amax(dim=-1) / 448.0
        scale_f32 = torch.pow(2.0, torch.clamp_min(amax, 1e-4).log2().ceil())
        scale_dst[:, :, tile_idx] = scale_f32.to(torch.float8_e8m0fnu)
        nope_dst[:, :, lo:hi] = (tile / scale_f32.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return result.view(num_blocks, block_size, 1, bytes_per_token)


def dequant_v4_584(packed: torch.Tensor) -> torch.Tensor:
    num_blocks, block_size, h_k, _ = packed.shape
    assert h_k == 1
    flat = packed.reshape(num_blocks, -1)
    data_plane = flat[:, : block_size * 576].view(num_blocks, block_size, 576)
    nope = data_plane[:, :, :448].view(torch.float8_e4m3fn)
    rope = data_plane[:, :, 448:].view(torch.bfloat16)
    scales = (
        flat[:, block_size * 576 :]
        .view(num_blocks, block_size, 8)[:, :, :7]
        .view(torch.float8_e8m0fnu)
    )
    out = torch.empty((num_blocks, block_size, 512), dtype=torch.bfloat16, device=packed.device)
    out[:, :, 448:] = rope
    for tile_idx in range(7):
        lo = tile_idx * 64
        hi = lo + 64
        cur = nope[:, :, lo:hi].to(torch.bfloat16)
        sc = scales[:, :, tile_idx].to(torch.bfloat16).unsqueeze(-1)
        out[:, :, lo:hi] = cur * sc
    return out.reshape(-1, 512).float()


def quantize_woa_weights_128x128(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-128x128 UE8M0 FP8 quantization of [8, 1024, 4096] BF16 weights."""
    g, n, k = w_bf16.shape
    blocks = w_bf16.float().view(g, n // 128, 128, k // 128, 128)
    amax = blocks.abs().amax(dim=(2, 4)).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    scaled = (blocks / scale[:, :, None, :, None]).clamp(-448.0, 448.0)
    w_fp8 = scaled.to(torch.float8_e4m3fn).reshape(g, n, k).contiguous()
    return w_fp8.view(torch.uint8), scale.contiguous()


def fp32_reference_rows(
    q: torch.Tensor,
    pos: torch.Tensor,
    cos_sin: torch.Tensor,
    sink: torch.Tensor,
    sm_scale: float,
    swa_kv_rows: torch.Tensor,
    swa_idx: torch.Tensor,
    swa_lens: torch.Tensor,
    c2_kv_rows: torch.Tensor | None,
    c2_idx: torch.Tensor | None,
    c2_lens: torch.Tensor | None,
    apply_rope: bool,
) -> torch.Tensor:
    q_in = rotate_rope(q, pos, cos_sin, inverse=False) if apply_rope else q
    k_rows = q.shape[0]
    out = torch.zeros((k_rows, 64, 512), dtype=torch.float32, device=q.device)
    for r in range(k_rows):
        ks = []
        n_s = int(swa_lens[r].item())
        if n_s > 0:
            idx = swa_idx[r, :n_s]
            idx = idx[idx >= 0].long()
            if idx.numel() > 0:
                ks.append(swa_kv_rows[idx])
        if c2_kv_rows is not None and c2_idx is not None and c2_lens is not None:
            n_c = int(c2_lens[r].item())
            if n_c > 0:
                idx = c2_idx[r, :n_c]
                idx = idx[idx >= 0].long()
                if idx.numel() > 0:
                    ks.append(c2_kv_rows[idx])
        if not ks:
            continue
        k = torch.cat(ks, dim=0)
        logits = (q_in[r].float() @ k.T) * sm_scale
        max_v = torch.maximum(logits.max(dim=-1, keepdim=True).values, sink[:, None])
        probs = torch.exp(logits - max_v)
        denom = probs.sum(dim=-1, keepdim=True) + torch.exp(sink[:, None] - max_v)
        out[r] = (probs / denom) @ k
    out_bf16 = out.to(torch.bfloat16)
    if apply_rope:
        return rotate_rope(out_bf16, pos, cos_sin, inverse=True).float()
    return out_bf16.float()


def make_inputs(
    requests: int,
    pos_per_req: int,
    dual: bool,
    seed: int,
    apply_rope: bool,
    swa_len: int,
    c2_len: int,
    c2_topk: int,
    w_bf16: torch.Tensor | None,
    w_fp8_u8: torch.Tensor | None,
    w_sf: torch.Tensor | None,
):
    """Build identical underlying BF16 KV quantized to 528/288 and 584 formats."""
    rows = requests * pos_per_req
    gen = torch.Generator(device="cuda").manual_seed(seed)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")

    def build_pool(length: int, topk: int, compact_kind: str):
        pages_per_req = length // PAGE_SIZE
        total_pages = requests * pages_per_req
        page_map = torch.randperm(total_pages, device="cuda", generator=gen).view(
            requests, pages_per_req
        )
        if topk == length:
            chosen = torch.arange(length, device="cuda").unsqueeze(0).expand(rows, length)
        else:
            chunks = []
            for start in range(0, rows, 32):
                end = min(start + 32, rows)
                scores = torch.rand((end - start, length), device="cuda", generator=gen)
                chunks.append(scores.topk(topk, sorted=False).indices)
            chosen = torch.cat(chunks, dim=0)
        chosen_req = chosen.reshape(requests, pos_per_req * topk)
        slots = page_map.gather(1, chosen_req // PAGE_SIZE) * PAGE_SIZE + (
            chosen_req % PAGE_SIZE
        )
        indices = slots.int().view(rows, topk).contiguous()

        page_bytes_584 = PAGE_SIZE * 584
        stride_584 = math.ceil(page_bytes_584 / 576) * 576
        storage_584 = torch.empty((total_pages, stride_584), dtype=torch.uint8, device="cuda")
        cache_584 = storage_584[:, :page_bytes_584].view(total_pages, PAGE_SIZE, 1, 584)

        width_compact = 528 if compact_kind == "mxfp8" else 288
        cache_compact = torch.empty(
            (total_pages, PAGE_SIZE, width_compact), dtype=torch.uint8, device="cuda"
        )

        chunk_pages = 512
        for p0 in range(0, total_pages, chunk_pages):
            p1 = min(p0 + chunk_pages, total_pages)
            raw = torch.randn(
                (p1 - p0, PAGE_SIZE, 512),
                dtype=torch.bfloat16,
                device="cuda",
                generator=gen,
            )
            raw.mul_(0.1).clamp_(-1.0, 1.0)
            cache_584[p0:p1].copy_(pack_v4_584_chunk(raw))
            if compact_kind == "mxfp8":
                cache_compact[p0:p1].copy_(pack_mxfp8_528_chunk(raw))
            else:
                cache_compact[p0:p1].copy_(pack_nvfp4_288_chunk(raw, levels))
        storage_584[:, PAGE_SIZE * 576 : page_bytes_584].view(-1, PAGE_SIZE, 8)[:, :, 7].zero_()
        return cache_compact, cache_584, storage_584, indices

    swa_528, swa_584, swa_584_storage, swa_idx = build_pool(swa_len, swa_len, "mxfp8")
    swa_lens = torch.full((rows,), swa_len, dtype=torch.int32, device="cuda")

    c2_288 = c2_584 = c2_584_storage = c2_idx = c2_lens = None
    if dual:
        c2_288, c2_584, c2_584_storage, c2_idx = build_pool(c2_len, c2_topk, "nvfp4")
        c2_lens = torch.full((rows,), c2_topk, dtype=torch.int32, device="cuda")

    positions = torch.randint(0, 131072, (rows,), dtype=torch.int64, device="cuda", generator=gen)
    freq = 100000.0 ** (-torch.arange(32, device="cuda", dtype=torch.float32) / 32.0)
    phase = torch.outer(torch.arange(131072, device="cuda", dtype=torch.float32), freq)
    cos_sin = torch.cat((phase.cos(), phase.sin()), dim=1).contiguous()
    q = torch.randn((rows, 64, 512), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.5
    sink = torch.randn((64,), dtype=torch.float32, device="cuda", generator=gen) * 0.5
    sm_scale = 512.0 ** -0.5

    sample_idx = sorted(set([0, rows // 2, rows - 1]))
    s_t = torch.tensor(sample_idx, device="cuda", dtype=torch.long)

    def gather_deq(cache, idx_rows, deq_fn):
        slots = idx_rows.long()
        pages, local = (slots // PAGE_SIZE).unique(return_inverse=True)
        remapped = (local * PAGE_SIZE + (slots % PAGE_SIZE)).int()
        return deq_fn(cache[pages]), remapped

    swa_deq_c, swa_idx_c = gather_deq(swa_528, swa_idx[s_t], dequant_mxfp8_528)
    swa_deq_5, swa_idx_5 = gather_deq(swa_584, swa_idx[s_t], dequant_v4_584)
    if dual:
        c2_deq_c, c2_idx_c = gather_deq(c2_288, c2_idx[s_t], dequant_nvfp4_288)
        c2_deq_5, c2_idx_5 = gather_deq(c2_584, c2_idx[s_t], dequant_v4_584)
    else:
        c2_deq_c = c2_idx_c = c2_deq_5 = c2_idx_5 = None

    ref_attn_c = fp32_reference_rows(
        q[s_t], positions[s_t], cos_sin, sink, sm_scale,
        swa_deq_c, swa_idx_c, swa_lens[s_t],
        c2_deq_c, c2_idx_c, c2_lens[s_t] if dual else None,
        apply_rope=apply_rope,
    )
    ref_attn_5 = fp32_reference_rows(
        q[s_t], positions[s_t], cos_sin, sink, sm_scale,
        swa_deq_5, swa_idx_5, swa_lens[s_t],
        c2_deq_5, c2_idx_5, c2_lens[s_t] if dual else None,
        apply_rope=apply_rope,
    )
    refs = {
        "attn_c": ref_attn_c.cpu(),
        "attn_5": ref_attn_5.cpu(),
    }
    if w_bf16 is not None:
        w_f32 = w_bf16.float()
        refs["woa_c"] = torch.einsum(
            "bhr,hdr->bhd", ref_attn_c.reshape(-1, N_GROUPS, GROUP_DIM), w_f32
        ).cpu()
        refs["woa_5"] = torch.einsum(
            "bhr,hdr->bhd", ref_attn_5.reshape(-1, N_GROUPS, GROUP_DIM), w_f32
        ).cpu()

    tensors = {
        "q": q,
        "swa_528": swa_528,
        "swa_584": swa_584,
        "swa_idx": swa_idx,
        "swa_lens": swa_lens,
        "c2_288": c2_288,
        "c2_584": c2_584,
        "c2_idx": c2_idx,
        "c2_lens": c2_lens,
        "positions": positions,
        "cos_sin": cos_sin,
        "sink": sink,
        "sm_scale": sm_scale,
        "w_bf16": w_bf16,
        "w_fp8_u8": w_fp8_u8,
        "w_sf": w_sf,
        "sample_idx": sample_idx,
    }
    keepalive = (swa_584_storage, c2_584_storage)
    meta = {
        "unique_swa": int(swa_idx.unique().numel()),
        "unique_c2": int(c2_idx.unique().numel()) if dual else 0,
    }
    return tensors, keepalive, refs, meta


# ---------------------------------------------------------------------------
# Cold-L2 CUPTI TimedGraph
# ---------------------------------------------------------------------------

def kernel_events(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    return sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])


class TimedGraph:
    def __init__(self, run, scrub: torch.Tensor):
        self.run = run
        self.scrub = scrub
        run()  # Warm outside capture (JIT, scheduler metadata init)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.outputs = run()
        for _ in range(8):
            self.replay()
        torch.cuda.synchronize()
        events = kernel_events(self.graph.replay)
        assert len(events) > 0, "Captured graph launched zero CUDA kernels"
        self.names = [e["name"] for e in events]
        self.launches = [
            {
                "name": e["name"],
                "grid": e.get("args", {}).get("grid"),
                "block": e.get("args", {}).get("block"),
            }
            for e in events
        ]

    def replay(self):
        self.scrub.zero_()
        self.graph.replay()

    def measure(self, repeats: int) -> list[float]:
        def batch():
            for _ in range(repeats):
                self.replay()

        events = [e for e in kernel_events(batch) if e["name"] in self.names]
        if [e["name"] for e in events] != self.names * repeats:
            raise RuntimeError(
                f"CUPTI trace mismatch: expected {len(self.names) * repeats} events "
                f"({self.names}), got {len(events)}"
            )
        n = len(self.names)
        spans = []
        for offset in range(0, len(events), n):
            row = events[offset : offset + n]
            spans.append(max(e["ts"] - row[0]["ts"] + e["dur"] for e in row))
        return spans


def balanced_orders(arm_names: list[str], rounds: int) -> list[list[str]]:
    n = len(arm_names)
    orders = []
    for r in range(rounds):
        shift = r % n
        seq = arm_names[shift:] + arm_names[:shift]
        if (r // n) % 2 == 1:
            seq = list(reversed(seq))
        orders.append(seq)
    return orders


def summarize_rounds(
    arm: str,
    round_samples: list[list[float]],
    launches: list[dict],
    dtype: str,
    rel_err: float,
    rows: int,
) -> dict:
    round_medians = [statistics.median(r) for r in round_samples]
    med = statistics.median(round_medians)
    if len(round_medians) >= 2:
        q1, _, q3 = statistics.quantiles(round_medians, n=4, method="inclusive")
        iqr = q3 - q1
    else:
        iqr = 0.0
    pooled = sorted(x for r in round_samples for x in r)
    p95 = (
        statistics.quantiles(pooled, n=100, method="inclusive")[94]
        if len(pooled) >= 2
        else pooled[0]
    )
    grid0 = launches[0]["grid"] if launches else None
    launched_splits = None
    is_compact = arm.startswith(("attn__compact_", "woa__compact_"))
    if is_compact and grid0 and len(grid0) >= 3 and grid0[2] % rows == 0:
        launched_splits = grid0[2] // rows
    return {
        "median_us": round(med, 3),
        "round_min_us": round(min(round_medians), 3),
        "round_max_us": round(max(round_medians), 3),
        "round_iqr_us": round(iqr, 3),
        "p95_us": round(p95, 3),
        "round_medians_us": [round(x, 3) for x in round_medians],
        "num_kernels": len(launches),
        "launched_splits": launched_splits,
        "launches": launches,
        "output_dtype": dtype,
        "fp32_rel_l2_err": round(rel_err, 5),
    }


# ---------------------------------------------------------------------------
# Optional isolated worker processes (vLLM / PR #46)
# ---------------------------------------------------------------------------

_W_GRAPHS: dict[str, TimedGraph] = {}
_W_SCRUB: torch.Tensor | None = None
_W_KIND: str = ""
_W_CFG: dict = {}


def _ensure_scrub() -> torch.Tensor:
    global _W_SCRUB
    if _W_SCRUB is None:
        l2 = torch.cuda.get_device_properties(0).L2_cache_size
        _W_SCRUB = torch.empty(max(128 << 20, 3 * l2), device="cuda", dtype=torch.uint8)
    return _W_SCRUB


def _worker_init(kind: str, cfg: dict) -> dict:
    global _W_KIND, _W_CFG
    _W_KIND = kind
    _W_CFG = cfg
    torch.cuda.set_device(0)
    if kind == "pr46":
        site_dir = cfg["pr46_site"]
        sys.path.insert(0, site_dir)
        import flash_mla

        assert str(flash_mla.__file__).startswith(site_dir), flash_mla.__file__
        so = next(Path(flash_mla.__file__).parent.glob("_flashmla_C*.so"))
        if cfg.get("with_wo_a"):
            from vllm.utils.deep_gemm import fp8_einsum  # noqa: F401
        return {
            "kind": kind,
            "file": flash_mla.__file__,
            "so_sha256": hashlib.sha256(so.read_bytes()).hexdigest(),
        }
    if kind == "vllm":
        import vllm
        import vllm._C_stable_libtorch  # noqa: F401
        from vllm.models.deepseek_v4.common.ops import fused_inv_rope_fp8_quant  # noqa: F401
        from vllm.third_party.flashmla import flash_mla_interface  # noqa: F401

        if cfg.get("with_cute"):
            from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (
                sparse_mla,  # noqa: F401
            )
        if cfg.get("with_wo_a"):
            from vllm.utils.deep_gemm import fp8_einsum  # noqa: F401
        so_list = list(Path(vllm.__file__).parent.glob("_flashmla_C*.so"))
        so_sha = hashlib.sha256(so_list[0].read_bytes()).hexdigest() if so_list else "none"
        return {"kind": kind, "file": vllm.__file__, "so_sha256": so_sha}
    raise ValueError(f"Unknown worker kind: {kind}")


def _worker_release():
    _W_GRAPHS.clear()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def _worker_measure(arm: str, repeats: int) -> list[float]:
    return _W_GRAPHS[arm].measure(repeats)


def _worker_prepare(tensors: dict) -> dict:
    _worker_release()
    scrub = _ensure_scrub()
    q = tensors["q"]
    rows = q.shape[0]
    swa_528 = tensors["swa_528"]
    swa_584 = tensors["swa_584"]
    swa_idx = tensors["swa_idx"]
    swa_lens = tensors["swa_lens"]
    c2_288 = tensors["c2_288"]
    c2_584 = tensors["c2_584"]
    c2_idx = tensors["c2_idx"]
    c2_lens = tensors["c2_lens"]
    pos = tensors["positions"]
    cos_sin = tensors["cos_sin"]
    sink = tensors["sink"]
    sm_scale = tensors["sm_scale"]
    w_bf16 = tensors["w_bf16"]
    w_bf16_t = w_bf16.transpose(1, 2) if w_bf16 is not None else None
    w_fp8 = tensors["w_fp8_u8"].view(torch.float8_e4m3fn) if tensors["w_fp8_u8"] is not None else None
    w_sf = tensors["w_sf"]
    s_t = torch.tensor(tensors["sample_idx"], device="cuda", dtype=torch.long)
    with_wo_a = bool(_W_CFG.get("with_wo_a"))
    info = {}

    if _W_KIND == "vllm":
        import vllm._C_stable_libtorch  # noqa: F401
        from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import (
            fused_inv_rope_fp8_quant,
        )
        from vllm.third_party.flashmla.flash_mla_interface import (
            flash_mla_with_kvcache,
            get_mla_metadata,
        )

        raw_tail = q[..., 448:]
        swa_idx_3d = swa_idx[:, None]
        c2_idx_3d = c2_idx[:, None] if c2_idx is not None else None

        if _W_CFG.get("with_cute"):
            from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.sparse_mla import (
                sparse_mla,
            )

            rot_c = q.clone()
            rot_c_tail = rot_c[..., 448:]
            out_c = torch.empty((rows, 64, 512), dtype=torch.bfloat16, device="cuda")

            def run_cute_attn():
                torch.ops._C.rotary_embedding_out(
                    pos, raw_tail, None, rot_c_tail, None, 64, cos_sin, False
                )
                sparse_mla(
                    rot_c, swa_528, swa_idx, swa_lens,
                    c2_288, c2_idx, c2_lens,
                    sink, sm_scale, None, None, out_c, v4_records=False,
                )
                act, _ = fused_inv_rope_fp8_quant(
                    out_c, pos, cos_sin,
                    n_groups=N_GROUPS, heads_per_group=HEADS_PER_GROUP,
                    nope_dim=448, rope_dim=64, quant_group_size=128,
                    tma_aligned_scales=False, quantize=False,
                )
                return act

            g_ca = TimedGraph(run_cute_attn, scrub)
            g_ca.replay()
            torch.cuda.synchronize()
            _W_GRAPHS["attn__cute_compact"] = g_ca
            info["attn__cute_compact"] = {
                "launches": g_ca.launches,
                "sample_out": g_ca.outputs[s_t].reshape(-1, 64, 512).float().cpu(),
                "dtype": "bf16",
                "ref_key": "attn_c",
            }
            if with_wo_a:
                z_cb = torch.empty((rows, N_GROUPS, O_LORA_RANK), dtype=torch.bfloat16, device="cuda")
                z_cb_t = z_cb.transpose(0, 1)

                def run_cute_woa():
                    act = run_cute_attn()
                    torch.bmm(act.transpose(0, 1), w_bf16_t, out=z_cb_t)
                    return z_cb

                g_cw = TimedGraph(run_cute_woa, scrub)
                g_cw.replay()
                torch.cuda.synchronize()
                _W_GRAPHS["woa__cute_compact_bf16"] = g_cw
                info["woa__cute_compact_bf16"] = {
                    "launches": g_cw.launches,
                    "sample_out": z_cb[s_t].float().cpu(),
                    "dtype": "bf16_woa",
                    "ref_key": "woa_c",
                }

        rot_f = q.clone()
        rot_f_tail = rot_f[..., 448:]
        y_584 = torch.empty((rows, 1, 64, 512), dtype=torch.bfloat16, device="cuda")
        meta1 = get_mla_metadata()[0]

        def run_584_attn():
            torch.ops._C.rotary_embedding_out(
                pos, raw_tail, None, rot_f_tail, None, 64, cos_sin, False
            )
            flash_mla_with_kvcache(
                q=rot_f[:, None], k_cache=swa_584, block_table=None, cache_seqlens=None,
                head_dim_v=512, tile_scheduler_metadata=meta1, softmax_scale=sm_scale,
                is_fp8_kvcache=True, indices=swa_idx_3d, attn_sink=sink,
                extra_k_cache=c2_584, extra_indices_in_kvcache=c2_idx_3d,
                topk_length=swa_lens, extra_topk_length=c2_lens, out=y_584,
            )
            act, _ = fused_inv_rope_fp8_quant(
                y_584[:, 0], pos, cos_sin,
                n_groups=N_GROUPS, heads_per_group=HEADS_PER_GROUP,
                nope_dim=448, rope_dim=64, quant_group_size=128,
                tma_aligned_scales=False, quantize=False,
            )
            return act

        g_5a = TimedGraph(run_584_attn, scrub)
        g_5a.replay()
        torch.cuda.synchronize()
        _W_GRAPHS["attn__vllm_584_splitkv"] = g_5a
        info["attn__vllm_584_splitkv"] = {
            "launches": g_5a.launches,
            "sample_out": g_5a.outputs[s_t].reshape(-1, 64, 512).float().cpu(),
            "dtype": "bf16",
            "ref_key": "attn_5",
        }

        if with_wo_a:
            from vllm.utils.deep_gemm import fp8_einsum

            z_5b = torch.empty((rows, N_GROUPS, O_LORA_RANK), dtype=torch.bfloat16, device="cuda")
            z_5b_t = z_5b.transpose(0, 1)
            meta2 = get_mla_metadata()[0]

            def run_584_woa_bf16():
                torch.ops._C.rotary_embedding_out(
                    pos, raw_tail, None, rot_f_tail, None, 64, cos_sin, False
                )
                flash_mla_with_kvcache(
                    q=rot_f[:, None], k_cache=swa_584, block_table=None, cache_seqlens=None,
                    head_dim_v=512, tile_scheduler_metadata=meta2, softmax_scale=sm_scale,
                    is_fp8_kvcache=True, indices=swa_idx_3d, attn_sink=sink,
                    extra_k_cache=c2_584, extra_indices_in_kvcache=c2_idx_3d,
                    topk_length=swa_lens, extra_topk_length=c2_lens, out=y_584,
                )
                act, _ = fused_inv_rope_fp8_quant(
                    y_584[:, 0], pos, cos_sin,
                    n_groups=N_GROUPS, heads_per_group=HEADS_PER_GROUP,
                    nope_dim=448, rope_dim=64, quant_group_size=128,
                    tma_aligned_scales=False, quantize=False,
                )
                torch.bmm(act.transpose(0, 1), w_bf16_t, out=z_5b_t)
                return z_5b

            g_5wb = TimedGraph(run_584_woa_bf16, scrub)
            g_5wb.replay()
            torch.cuda.synchronize()
            _W_GRAPHS["woa__vllm_584_bf16"] = g_5wb
            info["woa__vllm_584_bf16"] = {
                "launches": g_5wb.launches,
                "sample_out": z_5b[s_t].float().cpu(),
                "dtype": "bf16_woa",
                "ref_key": "woa_5",
            }

            z_5f = torch.empty((rows, N_GROUPS, O_LORA_RANK), dtype=torch.bfloat16, device="cuda")
            meta3 = get_mla_metadata()[0]

            def run_584_woa_fp8():
                torch.ops._C.rotary_embedding_out(
                    pos, raw_tail, None, rot_f_tail, None, 64, cos_sin, False
                )
                flash_mla_with_kvcache(
                    q=rot_f[:, None], k_cache=swa_584, block_table=None, cache_seqlens=None,
                    head_dim_v=512, tile_scheduler_metadata=meta3, softmax_scale=sm_scale,
                    is_fp8_kvcache=True, indices=swa_idx_3d, attn_sink=sink,
                    extra_k_cache=c2_584, extra_indices_in_kvcache=c2_idx_3d,
                    topk_length=swa_lens, extra_topk_length=c2_lens, out=y_584,
                )
                act_fp8, act_sf = fused_inv_rope_fp8_quant(
                    y_584[:, 0], pos, cos_sin,
                    n_groups=N_GROUPS, heads_per_group=HEADS_PER_GROUP,
                    nope_dim=448, rope_dim=64, quant_group_size=128,
                    tma_aligned_scales=False, quantize=True,
                )
                fp8_einsum(
                    "bhr,hdr->bhd", (act_fp8, act_sf), (w_fp8, w_sf), z_5f, recipe=(1, 128, 128)
                )
                return z_5f

            g_5wf = TimedGraph(run_584_woa_fp8, scrub)
            g_5wf.replay()
            torch.cuda.synchronize()
            _W_GRAPHS["woa__vllm_584_w8a8"] = g_5wf
            info["woa__vllm_584_w8a8"] = {
                "launches": g_5wf.launches,
                "sample_out": z_5f[s_t].float().cpu(),
                "dtype": "w8a8_woa",
                "ref_key": "woa_5",
            }

    elif _W_KIND == "pr46":
        import triton
        from flash_mla.fused_norm_rope_attn_rope_cast import decode_head_major

        x_buf = torch.empty((rows, N_GROUPS, GROUP_DIM), dtype=torch.float8_e4m3fn, device="cuda")
        sf_backing = torch.empty(
            (N_GROUPS, 32, triton.cdiv(rows, 4) * 4), dtype=torch.float32, device="cuda"
        )
        sf_buf = sf_backing.permute(2, 0, 1)[:rows]

        def run_pr46_attn():
            return decode_head_major(
                q=q, k_cache=swa_584, indices_in_kvcache=swa_idx,
                token_positions=pos, cos_sin_cache=cos_sin, sm_scale=sm_scale,
                attn_sink=sink, topk_length=swa_lens,
                extra_k_cache=c2_584, extra_indices_in_kvcache=c2_idx,
                extra_topk_length=c2_lens, out=(x_buf, sf_buf),
            )

        g_46a = TimedGraph(run_pr46_attn, scrub)
        g_46a.replay()
        torch.cuda.synchronize()
        deq_46 = (
            x_buf[s_t].float().reshape(-1, 8, 32, 128) * sf_buf[s_t][..., None]
        ).reshape(-1, 64, 512).cpu()
        _W_GRAPHS["attn__pr46_fused_fp8"] = g_46a
        info["attn__pr46_fused_fp8"] = {
            "launches": g_46a.launches,
            "sample_out": deq_46,
            "dtype": "fp8_k128",
            "ref_key": "attn_5",
        }

        if with_wo_a:
            from vllm.utils.deep_gemm import fp8_einsum

            z_46 = torch.empty((rows, N_GROUPS, O_LORA_RANK), dtype=torch.bfloat16, device="cuda")

            def run_pr46_woa():
                decode_head_major(
                    q=q, k_cache=swa_584, indices_in_kvcache=swa_idx,
                    token_positions=pos, cos_sin_cache=cos_sin, sm_scale=sm_scale,
                    attn_sink=sink, topk_length=swa_lens,
                    extra_k_cache=c2_584, extra_indices_in_kvcache=c2_idx,
                    extra_topk_length=c2_lens, out=(x_buf, sf_buf),
                )
                fp8_einsum(
                    "bhr,hdr->bhd", (x_buf, sf_buf), (w_fp8, w_sf), z_46, recipe=(1, 128, 128)
                )
                return z_46

            g_46w = TimedGraph(run_pr46_woa, scrub)
            g_46w.replay()
            torch.cuda.synchronize()
            _W_GRAPHS["woa__pr46_fused_fp8"] = g_46w
            info["woa__pr46_fused_fp8"] = {
                "launches": g_46w.launches,
                "sample_out": z_46[s_t].float().cpu(),
                "dtype": "w8a8_woa",
                "ref_key": "woa_5",
            }

    return info


# ---------------------------------------------------------------------------
# Local FlashMLA arm preparation (zero vLLM dependency)
# ---------------------------------------------------------------------------

def prepare_local_arms(
    tensors: dict,
    scrub: torch.Tensor,
    protocol: str,
    sweep_splits: list[int],
    with_wo_a: bool,
    with_vllm: bool,
) -> tuple[dict[str, TimedGraph], dict[str, dict]]:
    import flash_mla

    q = tensors["q"]
    rows = q.shape[0]
    swa_528 = tensors["swa_528"]
    swa_584 = tensors["swa_584"]
    swa_idx = tensors["swa_idx"]
    swa_lens = tensors["swa_lens"]
    c2_288 = tensors["c2_288"]
    c2_584 = tensors["c2_584"]
    c2_idx = tensors["c2_idx"]
    c2_lens = tensors["c2_lens"]
    pos = tensors["positions"]
    cos_sin = tensors["cos_sin"]
    sink = tensors["sink"]
    sm_scale = tensors["sm_scale"]
    s_t = torch.tensor(tensors["sample_idx"], device="cuda", dtype=torch.long)

    fuse_rope = protocol == "fused"
    total_blocks = (swa_idx.shape[1] + (c2_idx.shape[1] if c2_idx is not None else 0)) // 64
    graphs: dict[str, TimedGraph] = {}
    info: dict[str, dict] = {}

    split_specs: list[tuple[str, int]] = [("attn__compact_auto", 0), ("attn__compact_sp1", 1)]
    seen = {0, 1}
    for sp in sweep_splits:
        if 1 <= sp <= min(total_blocks, 10) and sp not in seen and rows * sp <= 65535:
            split_specs.append((f"attn__compact_sp{sp}", sp))
            seen.add(sp)

    for arm, ns in split_specs:
        ob = torch.empty((rows, 64, 512), dtype=torch.bfloat16, device="cuda")

        def make_compact_run(s=ns, b=ob):
            def run():
                return flash_mla.flash_mla_sparse_decode_h64_compact(
                    q,
                    swa_528,
                    swa_idx,
                    swa_lens,
                    sink,
                    extra_kv=c2_288,
                    extra_indices=c2_idx,
                    extra_topk_length=c2_lens,
                    positions=pos if fuse_rope else None,
                    cos_sin=cos_sin if fuse_rope else None,
                    sm_scale=sm_scale,
                    fuse_q_rope=fuse_rope,
                    fuse_o_inv_rope=fuse_rope,
                    num_splits=s,
                    out=b,
                )

            return run

        g = TimedGraph(make_compact_run(), scrub)
        g.replay()
        torch.cuda.synchronize()
        graphs[arm] = g
        info[arm] = {
            "launches": g.launches,
            "sample_out": ob[s_t].float().cpu(),
            "dtype": "bf16",
            "ref_key": "attn_c",
        }

    if protocol == "attn-only":
        y_584 = torch.empty((rows, 1, 64, 512), dtype=torch.bfloat16, device="cuda")
        meta = flash_mla.get_mla_metadata()[0]
        swa_idx_3d = swa_idx[:, None]
        c2_idx_3d = c2_idx[:, None] if c2_idx is not None else None

        def run_upstream_584():
            return flash_mla.flash_mla_with_kvcache(
                q=q[:, None],
                k_cache=swa_584,
                block_table=None,
                cache_seqlens=None,
                head_dim_v=512,
                tile_scheduler_metadata=meta,
                softmax_scale=sm_scale,
                is_fp8_kvcache=True,
                indices=swa_idx_3d,
                attn_sink=sink,
                extra_k_cache=c2_584,
                extra_indices_in_kvcache=c2_idx_3d,
                topk_length=swa_lens,
                extra_topk_length=c2_lens,
                out=y_584,
            )

        g_up = TimedGraph(run_upstream_584, scrub)
        g_up.replay()
        torch.cuda.synchronize()
        graphs["attn__upstream_584"] = g_up
        info["attn__upstream_584"] = {
            "launches": g_up.launches,
            "sample_out": y_584[:, 0][s_t].float().cpu(),
            "dtype": "bf16",
            "ref_key": "attn_5",
        }

    if fuse_rope and with_wo_a:
        w_bf16_t = tensors["w_bf16"].transpose(1, 2)
        for arm, ns in (("woa__compact_auto_bf16", 0), ("woa__compact_sp1_bf16", 1)):
            ob = torch.empty((rows, 64, 512), dtype=torch.bfloat16, device="cuda")
            zb = torch.empty((rows, N_GROUPS, O_LORA_RANK), dtype=torch.bfloat16, device="cuda")
            ob_g = ob.view(rows, N_GROUPS, GROUP_DIM).transpose(0, 1)
            zb_t = zb.transpose(0, 1)

            def make_wb(s=ns, b=ob, bg=ob_g, z=zb, zt=zb_t):
                def run():
                    flash_mla.flash_mla_sparse_decode_h64_compact(
                        q, swa_528, swa_idx, swa_lens, sink,
                        extra_kv=c2_288, extra_indices=c2_idx, extra_topk_length=c2_lens,
                        positions=pos, cos_sin=cos_sin, sm_scale=sm_scale,
                        fuse_q_rope=True, fuse_o_inv_rope=True, num_splits=s, out=b,
                    )
                    torch.bmm(bg, w_bf16_t, out=zt)
                    return z

                return run

            g_wb = TimedGraph(make_wb(), scrub)
            g_wb.replay()
            torch.cuda.synchronize()
            graphs[arm] = g_wb
            info[arm] = {
                "launches": g_wb.launches,
                "sample_out": zb[s_t].float().cpu(),
                "dtype": "bf16_woa",
                "ref_key": "woa_c",
            }

        if with_vllm:
            from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import (
                fused_inv_rope_fp8_quant,
            )
            from vllm.utils.deep_gemm import fp8_einsum

            w_fp8 = tensors["w_fp8_u8"].view(torch.float8_e4m3fn)
            w_sf = tensors["w_sf"]
            ob_f = torch.empty((rows, 64, 512), dtype=torch.bfloat16, device="cuda")
            zb_f = torch.empty((rows, N_GROUPS, O_LORA_RANK), dtype=torch.bfloat16, device="cuda")

            def run_compact_w8a8():
                flash_mla.flash_mla_sparse_decode_h64_compact(
                    q, swa_528, swa_idx, swa_lens, sink,
                    extra_kv=c2_288, extra_indices=c2_idx, extra_topk_length=c2_lens,
                    positions=pos, cos_sin=cos_sin, sm_scale=sm_scale,
                    fuse_q_rope=True, fuse_o_inv_rope=False, num_splits=0, out=ob_f,
                )
                act_fp8, act_sf = fused_inv_rope_fp8_quant(
                    ob_f, pos, cos_sin,
                    n_groups=N_GROUPS, heads_per_group=HEADS_PER_GROUP,
                    nope_dim=448, rope_dim=64, quant_group_size=128,
                    tma_aligned_scales=False, quantize=True,
                )
                fp8_einsum(
                    "bhr,hdr->bhd", (act_fp8, act_sf), (w_fp8, w_sf), zb_f, recipe=(1, 128, 128)
                )
                return zb_f

            g_wf = TimedGraph(run_compact_w8a8, scrub)
            g_wf.replay()
            torch.cuda.synchronize()
            graphs["woa__compact_auto_w8a8"] = g_wf
            info["woa__compact_auto_w8a8"] = {
                "launches": g_wf.launches,
                "sample_out": zb_f[s_t].float().cpu(),
                "dtype": "w8a8_woa",
                "ref_key": "woa_c",
            }

    return graphs, info


def collect_env() -> dict:
    import flash_mla

    props = torch.cuda.get_device_properties(0)
    so_list = list(Path(flash_mla.__file__).parent.glob("_flashmla_C*.so"))
    so_sha = hashlib.sha256(so_list[0].read_bytes()).hexdigest() if so_list else "none"
    try:
        driver = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
            )
            .splitlines()[0]
            .strip()
        )
    except Exception:
        driver = "unknown"
    try:
        root = Path(__file__).resolve().parents[1]
        git_head = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        git_head = "unknown"
    return {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gpu": props.name,
        "sm_count": props.multi_processor_count,
        "l2_bytes": props.L2_cache_size,
        "driver": driver,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "flash_mla_file": flash_mla.__file__,
        "flash_mla_so_sha256": so_sha,
        "git_head": git_head,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        choices=("attn-only", "fused"),
        default="attn-only",
        help="attn-only: pre-rotated BF16 Q vs upstream 584 split-KV; "
        "fused: unrotated BF16 Q with fused Q/O RoPE (optional vLLM / #46 baselines)",
    )
    parser.add_argument(
        "--modes",
        type=str,
        nargs="+",
        choices=("dual", "swa_only"),
        default=["dual", "swa_only"],
    )
    parser.add_argument(
        "--requests",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64, 128],
    )
    parser.add_argument("--pos-list", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--swa-len", type=int, default=128)
    parser.add_argument("--c2-len", type=int, default=32768)
    parser.add_argument("--c2-topk", type=int, default=512)
    parser.add_argument(
        "--sweep-splits",
        type=int,
        nargs="*",
        default=[],
        help="Additional fixed split counts to measure (e.g. 2 3 4 5 6 8 10)",
    )
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--seed", type=int, default=4800)
    parser.add_argument(
        "--with-vllm",
        action="store_true",
        help="(fused protocol) Add vLLM 584 split-KV + external RoPE in an isolated worker",
    )
    parser.add_argument(
        "--with-cute",
        action="store_true",
        help="(fused protocol + --with-vllm) Also benchmark vLLM 528/288 CuTe sparse_mla",
    )
    parser.add_argument(
        "--with-wo-a",
        action="store_true",
        help="(fused protocol) Also time Endpoint 2 through grouped wo_a [8, 4096 -> 1024]",
    )
    parser.add_argument(
        "--pr46-site",
        type=str,
        default="",
        help="(fused protocol) site-packages dir containing #46 decode_head_major",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.rounds < 1 or args.repeats < 1:
        parser.error("--rounds and --repeats must be positive")
    if args.swa_len <= 0 or args.swa_len % 64 != 0:
        parser.error("--swa-len must be a positive multiple of 64")
    if args.c2_topk <= 0 or args.c2_topk % 64 != 0:
        parser.error("--c2-topk must be a positive multiple of 64")
    if args.c2_len < args.c2_topk or args.c2_len % PAGE_SIZE != 0:
        parser.error(f"--c2-len must be >= --c2-topk and a multiple of {PAGE_SIZE}")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0):
        parser.error("Requires an SM90 (Hopper) CUDA GPU on device 0")
    if args.protocol == "attn-only" and (
        args.with_vllm or args.with_cute or args.with_wo_a or args.pr46_site
    ):
        parser.error("--with-vllm / --with-cute / --with-wo-a / --pr46-site require --protocol fused")
    if args.with_cute and not args.with_vllm:
        parser.error("--with-cute requires --with-vllm")

    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    env = collect_env()
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    scrub = torch.empty(max(128 << 20, 3 * l2), device="cuda", dtype=torch.uint8)

    w_bf16 = w_fp8_u8 = w_sf = None
    if args.with_wo_a:
        w_gen = torch.Generator(device="cuda").manual_seed(9991)
        w_bf16 = (
            torch.randn(
                (N_GROUPS, O_LORA_RANK, GROUP_DIM),
                device="cuda",
                dtype=torch.bfloat16,
                generator=w_gen,
            )
            * 0.02
        ).contiguous()
        w_fp8_u8, w_sf = quantize_woa_weights_128x128(w_bf16)

    workers: dict[str, ProcessPoolExecutor] = {}
    worker_meta: dict[str, dict] = {}
    ctx = mp.get_context("spawn")
    worker_cfg = {
        "with_cute": args.with_cute,
        "with_wo_a": args.with_wo_a,
        "pr46_site": args.pr46_site,
    }
    if args.with_vllm:
        workers["vllm"] = ProcessPoolExecutor(1, mp_context=ctx)
    if args.pr46_site:
        workers["pr46"] = ProcessPoolExecutor(1, mp_context=ctx)

    try:
        for k, w in workers.items():
            worker_meta[k] = w.submit(_worker_init, k, worker_cfg).result()

        results = {
            "meta": {
                **env,
                "protocol": args.protocol,
                "rounds": args.rounds,
                "repeats": args.repeats,
                "swa_len": args.swa_len,
                "c2_len": args.c2_len,
                "c2_topk": args.c2_topk,
                "workers": worker_meta,
            },
            "cases": [],
        }

        total_cases = len(args.modes) * len(args.pos_list) * len(args.requests)
        case_idx = 0
        for mode in args.modes:
            dual = mode == "dual"
            for pos_per_req in args.pos_list:
                for reqs in args.requests:
                    case_idx += 1
                    rows = reqs * pos_per_req
                    t0 = time.monotonic()
                    seed = args.seed + (1000 if dual else 0) + 100 * pos_per_req + reqs
                    tensors, keepalive, refs, inp_meta = make_inputs(
                        reqs,
                        pos_per_req,
                        dual,
                        seed,
                        apply_rope=(args.protocol == "fused"),
                        swa_len=args.swa_len,
                        c2_len=args.c2_len,
                        c2_topk=args.c2_topk,
                        w_bf16=w_bf16,
                        w_fp8_u8=w_fp8_u8,
                        w_sf=w_sf,
                    )
                    torch.cuda.synchronize()

                    local_graphs, prep_all = prepare_local_arms(
                        tensors,
                        scrub,
                        args.protocol,
                        args.sweep_splits,
                        args.with_wo_a,
                        args.with_vllm,
                    )
                    arm_owner = {arm: "local" for arm in local_graphs}
                    for k, w in workers.items():
                        w_info = w.submit(_worker_prepare, tensors).result()
                        prep_all.update(w_info)
                        for arm in w_info:
                            arm_owner[arm] = k

                    ep1_names = [a for a in prep_all if a.startswith("attn__")]
                    ep2_names = [a for a in prep_all if a.startswith("woa__")]

                    rel_errs = {}
                    for arm in ep1_names + ep2_names:
                        ref = refs[prep_all[arm]["ref_key"]]
                        got = prep_all[arm]["sample_out"]
                        rel = float((got - ref).norm() / ref.norm().clamp_min(1e-6))
                        rel_errs[arm] = rel
                        dt = prep_all[arm]["dtype"]
                        limit = 0.08 if "fp8" in dt or "w8a8" in dt else 0.03
                        assert rel < limit, (
                            f"[{mode} {reqs}x{pos_per_req}] {arm} accuracy fail: "
                            f"rel={rel:.4f} >= {limit}"
                        )

                    def run_endpoint(names: list[str]) -> dict[str, dict]:
                        if not names:
                            return {}
                        orders = balanced_orders(names, args.rounds)
                        samples = {a: [] for a in names}
                        for r in range(args.rounds):
                            for arm in orders[r]:
                                owner = arm_owner[arm]
                                if owner == "local":
                                    times = local_graphs[arm].measure(args.repeats)
                                else:
                                    times = workers[owner].submit(
                                        _worker_measure, arm, args.repeats
                                    ).result()
                                samples[arm].append(times)
                        return {
                            a: summarize_rounds(
                                a,
                                samples[a],
                                prep_all[a]["launches"],
                                prep_all[a]["dtype"],
                                rel_errs[a],
                                rows,
                            )
                            for a in names
                        }

                    ep1_sum = run_endpoint(ep1_names)
                    ep2_sum = run_endpoint(ep2_names)

                    local_graphs.clear()
                    for w in workers.values():
                        w.submit(_worker_release).result()
                    del tensors, keepalive
                    gc.collect()
                    torch.cuda.empty_cache()

                    auto_sp = ep1_sum["attn__compact_auto"]["launched_splits"]
                    rec = {
                        "mode": mode,
                        "dual": dual,
                        "requests": reqs,
                        "pos_per_req": pos_per_req,
                        "rows": rows,
                        "compact_auto_splits": auto_sp,
                        **inp_meta,
                        "endpoint1_attn": ep1_sum,
                        **({"endpoint2_wo_a": ep2_sum} if ep2_sum else {}),
                        "wall_sec": round(time.monotonic() - t0, 2),
                    }
                    results["cases"].append(rec)
                    if args.output is not None:
                        args.output.parent.mkdir(parents=True, exist_ok=True)
                        args.output.write_text(json.dumps(results, indent=2) + "\n")

                    ep1_str = " ".join(
                        f"{k.removeprefix('attn__')}={v['median_us']:5.1f}"
                        for k, v in ep1_sum.items()
                    )
                    ep2_str = (
                        " | EP2: "
                        + " ".join(
                            f"{k.removeprefix('woa__')}={v['median_us']:5.1f}"
                            for k, v in ep2_sum.items()
                        )
                        if ep2_sum
                        else ""
                    )
                    print(
                        f"[{case_idx:2d}/{total_cases}] {mode:8s} {reqs:3d}x{pos_per_req} "
                        f"(rows={rows:3d}, sp={auto_sp}): {ep1_str}{ep2_str} us "
                        f"({rec['wall_sec']:.1f}s)",
                        flush=True,
                    )
    finally:
        for w in workers.values():
            try:
                w.submit(_worker_release).result(timeout=10)
            except Exception:
                pass
            w.shutdown(wait=True)


if __name__ == "__main__":
    main()
