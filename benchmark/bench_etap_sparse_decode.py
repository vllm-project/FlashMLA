"""Measure ETAP SM90 FP8 sparse decode latency.

Run with PYTHONPATH=.:tests. Each measurement includes attention and SplitKV
combine in a CUDA graph, using FlashInfer CUPTI timing and cold L2. Quantization,
allocation and scheduler initialization are outside the measured graph.
Disjoint locality assigns each query its own cache region; shared locality
samples all queries from the same region.
Indices are uniform random samples with replacement. Extra KV uses the same
values with an independent index list, optionally quantized to V4.1 FP4.
These workloads do not model a particular serving trace.
"""

import argparse
import csv
import statistics
import sys

import torch
from flashinfer.testing import bench_gpu_time_with_cupti

import flash_mla
import quant


@torch.inference_mode()
def benchmark(tokens, heads, dim, topk, extra_topk, args):
    torch.manual_seed(42)
    layout = (
        quant.KVCacheLayout.V41_FP8Sparse if args.kv_format == "v41"
        else (quant.KVCacheLayout.V4_FP8Sparse if dim == 512 else quant.KVCacheLayout.V32_FP8Sparse)
    )
    extra_layout = quant.KVCacheLayout.V41_FP4 if args.extra_fp4 else layout
    region = ((max(args.region_tokens, topk + extra_topk) + 63) // 64) * 64
    cache_tokens = region * (tokens if args.locality == "disjoint" else 1)
    kv = torch.randn(
        (cache_tokens // 64, 64, 1, dim), device="cuda", dtype=torch.bfloat16
    ) / 10
    cache = quant.quantize_k_cache(kv, layout)
    extra_cache = quant.quantize_k_cache(kv, extra_layout) if extra_topk and args.extra_fp4 else cache
    del kv

    def make_indices(width):
        indices = torch.randint(region, (tokens, 1, width), device="cuda", dtype=torch.int32)
        if args.locality == "disjoint":
            indices += torch.arange(tokens, device="cuda", dtype=torch.int32)[:, None, None] * region
        return indices

    indices = make_indices(topk)
    extra_indices = make_indices(extra_topk) if extra_topk else None
    q = torch.randn((tokens, 1, 64, dim), device="cuda", dtype=torch.bfloat16)[:, :, 8:8 + heads]
    sink = torch.randn(heads, device="cuda", dtype=torch.float32)
    output = torch.empty((tokens, 1, 64, 512), device="cuda", dtype=torch.bfloat16)[:, :, 8:8 + heads]
    meta, _ = flash_mla.get_mla_metadata()

    def run():
        return flash_mla.flash_mla_with_kvcache(
            q, cache, None, None, 512, meta,
            is_fp8_kvcache=True, indices=indices, attn_sink=sink,
            extra_k_cache=extra_cache if extra_topk else None,
            extra_indices_in_kvcache=extra_indices, out=output,
        )

    # Initialize metadata before capture; numerical checks live in the decode tests.
    run()
    samples = []
    for _ in range(args.rounds):
        times = bench_gpu_time_with_cupti(
            run, use_cuda_graph=True, cold_l2_cache=True,
            dry_run_iters=10, repeat_iters=args.repeat_iters,
        )
        samples.append(statistics.median(times) * 1000)
    row = [tokens, heads, dim, topk, extra_topk, args.locality, cache_tokens,
           layout.name, extra_layout.name if extra_topk else "none"]
    row.extend(f"{value:.3f}" for value in (
        statistics.median(samples), min(samples), max(samples)
    ))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 4, 32, 128])
    parser.add_argument("--heads", nargs="+", type=int, default=[8, 16, 32])
    parser.add_argument("--dims", nargs="+", type=int)
    parser.add_argument("--kv-format", choices=["auto", "v41"], default="auto",
                        help="auto selects V4 at dim 512 and V3.2 at dim 576")
    parser.add_argument("--extra-fp4", action="store_true", help="use FP4 extra KV with --kv-format v41")
    parser.add_argument("--topk", nargs="+", type=int, default=[128])
    parser.add_argument("--extra-topk", nargs="+", type=int, default=[0, 512])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeat-iters", type=int, default=100)
    parser.add_argument("--region-tokens", type=int, default=2048)
    parser.add_argument("--locality", choices=["disjoint", "shared"], default="disjoint")
    args = parser.parse_args()
    if args.dims is None:
        args.dims = [512] if args.kv_format == "v41" else [512, 576]
    if args.kv_format == "v41" and args.dims != [512]:
        parser.error("V4.1 requires --dims 512")
    if args.extra_fp4 and args.kv_format != "v41":
        parser.error("--extra-fp4 requires --kv-format v41")
    if min(args.tokens + args.topk + [args.rounds, args.repeat_iters, args.region_tokens]) <= 0 or min(args.extra_topk) < 0:
        parser.error("counts must be positive; extra-topk may be zero")
    if not set(args.heads) <= {8, 16, 32} or not set(args.dims) <= {512, 576}:
        parser.error("requires heads 8/16/32 and dimensions 512/576")
    if torch.cuda.get_device_capability()[0] != 9:
        parser.error("requires SM90")
    print(f"# GPU={torch.cuda.get_device_name()}, torch={torch.__version__}, "
          f"rounds={args.rounds}, repeat_iters={args.repeat_iters}, cold_L2=True", flush=True)
    writer = csv.writer(sys.stdout)
    header = ["tokens", "heads", "dim", "topk", "extra_topk", "locality", "cache_tokens", "kv_format", "extra_kv_format"]
    writer.writerow(header + ["etap_us", "etap_round_min_us", "etap_round_max_us"])
    for dim in args.dims:
        for topk in args.topk:
            for extra in args.extra_topk:
                for tokens in args.tokens:
                    for heads in args.heads:
                        writer.writerow(benchmark(tokens, heads, dim, topk, extra, args))
                        sys.stdout.flush()


if __name__ == "__main__":
    main()
