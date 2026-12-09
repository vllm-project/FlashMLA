"""Compare Hopper sparse prefill from raw BF16 Q and gathered BF16 KV to the projection input."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import torch.multiprocessing as mp
from sm90_bench_utils import (
    TimedGraph,
    collect_rounds,
    environment,
    release_stock,
    set_stock_graphs,
    summarize,
)
from sm90_decode_workload import (
    inverse_rope_quant,
    native_inverse_rope,
    output_buffers,
    rotate,
)


def make_inputs(tokens, pattern, seed):
    pool, width = 32768, 640
    gen = torch.Generator(device="cuda").manual_seed(seed + tokens)
    q = torch.randn(
        (tokens, 64, 512), device="cuda", dtype=torch.bfloat16, generator=gen
    )
    kv = torch.randn((pool, 1, 512), device="cuda", dtype=torch.bfloat16, generator=gen)
    pos = torch.arange(tokens, device="cuda")
    chunks = []
    if pattern == "full":
        positions = pool - tokens + pos
        lengths = torch.full_like(pos, width)
        for rows in pos.split(128):
            scores = torch.rand((len(rows), pool), device="cuda", generator=gen)
            chunks.append(scores.topk(width, sorted=False).indices.int())
    else:
        positions = pos
        swa = (pos + 1).clamp(max=128)
        pairs = (pos + 1) // 2
        lengths = swa + pairs.clamp(max=512)
        # Rows [0,T) contain SWA entries. Compressed pair j at row T+j
        # becomes available when both source tokens have been seen.
        candidates = torch.arange(max(512, tokens // 2), device="cuda")
        cols = torch.arange(width, device="cuda")[None, :]
        for rows in pos.split(128):
            scores = torch.rand(
                (len(rows), len(candidates)), device="cuda", generator=gen
            )
            scores.masked_fill_(candidates >= pairs[rows, None], -1)
            compressed = scores.topk(512).indices
            offsets = cols - swa[rows, None]
            slots = torch.where(
                offsets < 0,
                rows[:, None] + 1 + offsets,
                tokens + compressed.gather(1, offsets.clamp(0, 511)),
            )
            chunks.append(slots.masked_fill(cols >= lengths[rows, None], -1).int())
    angles = torch.randn((pool, 32), device="cuda", generator=gen)
    return {
        "q": q,
        "kv": kv,
        "indices": torch.cat(chunks)[:, None],
        "token_positions": positions,
        "cos_sin_cache": torch.cat((angles.cos(), angles.sin()), 1),
        "attn_sink": torch.randn(64, device="cuda", generator=gen),
        "topk_length": lengths.int(),
        "sm_scale": 512**-0.5,
    }


def prepare_stock(args, out_bytes, scales, max_logits, lse, native_bf16):
    import vllm._C_stable_libtorch  # noqa: F401
    from vllm.third_party.flashmla.flash_mla_interface import flash_mla_sparse_fwd

    q, pos, table = args["q"], args["token_positions"], args["cos_sin_cache"]
    rotated, y = q.clone(), torch.empty_like(q)
    raw_tail, rotated_tail = q[..., 448:], rotated[..., 448:]
    x = out_bytes.view(torch.float8_e4m3fn)

    def attention():
        torch.ops._C.rotary_embedding_out(
            pos, raw_tail, None, rotated_tail, None, 64, table, False
        )
        return flash_mla_sparse_fwd(
            rotated,
            args["kv"],
            args["indices"],
            args["sm_scale"],
            attn_sink=args["attn_sink"],
            topk_length=args["topk_length"],
            out=y,
        )[1:]

    def fp8():
        maximum, normalizer = attention()
        inverse_rope_quant[(len(q), 8)](
            y,
            x,
            scales,
            pos,
            table,
            scales.stride(2),
            num_warps=4,
            enable_fp_fusion=False,
        )
        return maximum, normalizer

    stages = ("rotary_embedding_out_kernel", "sparse_attn_fwd_kernel")
    graph = TimedGraph((*stages, "inverse_rope_quant"), fp8)
    graph.replay()
    max_logits.copy_(graph.outputs[0])
    lse.copy_(graph.outputs[1])
    rows = torch.tensor([0, len(q) // 2, len(q) - 1], device="cuda")
    assert torch.equal(rotated[rows], rotate(q[rows], pos[rows], table))
    grouped = (
        rotate(y[rows], pos[rows], table, inverse=True).float().reshape(-1, 8, 32, 128)
    )
    sf = (grouped.abs().amax(-1).clamp_min(1e-4) / 448).log2().ceil().exp2()
    assert torch.equal(sf, scales[rows])
    expected = (
        (grouped / sf[..., None]).to(x.dtype).view(torch.uint8).reshape(-1, 8, 4096)
    )
    assert torch.equal(expected, out_bytes[rows])
    graphs = {"stock": graph}
    if native_bf16:

        def bf16():
            maximum, normalizer = attention()
            activation, _ = native_inverse_rope(y, pos, table)
            return activation, maximum, normalizer

        native = TimedGraph((*stages, ""), bf16)
        native.replay()
        activation, maximum, normalizer = native.outputs
        assert activation.dtype == torch.bfloat16 and activation.shape == x.shape
        assert torch.equal(maximum, max_logits) and torch.equal(normalizer, lse)
        assert (
            native.names[:2] == graph.names[:2] and native.names[-1] != graph.names[-1]
        )
        observed = activation[rows].reshape_as(grouped).float()
        assert (observed - grouped).norm() / grouped.norm() < 0.001
        graphs["native_bf16"] = native
    torch.cuda.synchronize()
    set_stock_graphs(graphs)
    return {arm: g.launches for arm, g in graphs.items()}


def benchmark(tokens, pattern, options):
    from flash_mla.fused_norm_rope_attn_rope_cast import prefill_head_major

    args = make_inputs(tokens, pattern, options.seed)
    q = args["q"]
    raw_q = q.clone()
    x, sf = output_buffers(tokens)
    max_logits = torch.empty((tokens, 64), device="cuda")
    lse = torch.empty_like(max_logits)
    torch.cuda.synchronize()
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as stock:
        launches = stock.submit(
            prepare_stock,
            args,
            x.view(torch.uint8),
            sf,
            max_logits,
            lse,
            options.native_bf16,
        ).result()
        buffers = output_buffers(tokens)
        fused = TimedGraph(
            ("head_major_sparse_prefill_kernel",),
            lambda: prefill_head_major(**args, out=buffers),
        )
        fused.replay()
        y, scales, maximum, normalizer = fused.outputs
        assert torch.equal(q, raw_q)
        # The two extensions can round at different FP8 bin boundaries.
        # Compare physical values and also report every byte/scale mismatch.
        stock_values = x.float().view(tokens, 8, 32, 128) * sf[..., None]
        fused_values = y.float().view_as(stock_values) * scales[..., None]
        relative_rms = (
            (fused_values - stock_values).norm() / stock_values.norm()
        ).item()
        assert relative_rms < 0.001, relative_rms
        torch.testing.assert_close(maximum, max_logits, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(normalizer, lse, rtol=1e-4, atol=1e-4)
        accuracy = {
            "dequant_relative_rms": relative_rms,
            "fp8_byte_mismatches": (x.view(torch.uint8) != y.view(torch.uint8))
            .sum()
            .item(),
            "scale_mismatches": (scales != sf).sum().item(),
            "raw_q_unchanged": True,
            "max_logits_max_abs_error": (maximum - max_logits).abs().max().item(),
            "lse_max_abs_error": (normalizer - lse).abs().max().item(),
        }
        launches["fused"] = fused.launches
        samples = collect_rounds(
            fused, stock, launches, options.rounds, options.repeats
        )
        stock.submit(release_stock).result()

    lengths = args["topk_length"]
    pairs = lengths.sum().item()
    flops = 2 * 64 * (512 + 512) * pairs
    return {
        "queries": tokens,
        "pattern": pattern,
        "kv_pool": len(args["kv"]),
        "index_width": 640,
        "valid_kv_min": lengths.min().item(),
        "valid_kv_max": lengths.max().item(),
        "valid_kv_total": pairs,
        "qk_pv_flops": flops,
        "accuracy": accuracy,
        **{
            arm: summarize(rows, launches[arm], tokens, flops)
            for arm, rows in samples.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[128, 1024, 4096])
    parser.add_argument(
        "--patterns", nargs="+", choices=("full", "causal"), default=["full", "causal"]
    )
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--seed", type=int, default=4100)
    parser.add_argument(
        "--native-bf16",
        action="store_true",
        help="also time the vLLM BF16 inverse RoPE",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(t < 1 or t > 16384 for t in args.tokens):
        parser.error("tokens must be between 1 and 16384")
    if min(args.rounds, args.repeats) < 1 or args.rounds * args.repeats < 2:
        parser.error(
            "need positive round/replay counts and at least two samples per arm"
        )
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0):
        parser.error("select a Hopper SM90 GPU with CUDA_VISIBLE_DEVICES")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "environment": environment(),
        "rounds": args.rounds,
        "repeats": args.repeats,
        "seed": args.seed,
        "native_bf16": args.native_bf16,
        "quant_group_size": 128,
        "cases": [],
    }
    for pattern in args.patterns:
        for t in args.tokens:
            row = benchmark(t, pattern, args)
            report["cases"].append(row)
            times = ", ".join(
                f"{k} {row[k]['median_us']:.2f} us"
                for k in ("native_bf16", "stock", "fused")
                if k in row
            )
            print(f"{pattern}, {t} queries: {times}", flush=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
