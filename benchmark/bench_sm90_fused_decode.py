"""Compare vLLM split-KV and FlashMLA head-major fused decode on one Hopper GPU."""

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
    fused_pipeline,
    make_inputs,
    output_buffers,
    stock_pipeline,
    validate,
)

STAGES = {
    "stock": (
        "RopeKVRopeQuantInsertKernel",
        "splitkv_mla_fp8_sparse_kernel",
        "mla_combine_kernel",
        "inverse_rope_quant",
    ),
    "fused": ("RopeKVRopeQuantInsertKernel", "flash_mla_fused_decode_h64_kernel"),
}
STAGES["native_bf16"] = (*STAGES["stock"][:3], "")


def prepare_stock(args, kv, slots, out, lse, initial, native_bf16):
    import vllm._C_stable_libtorch  # noqa: F401

    # Transfer FP8 storage as bytes for CUDA IPC on PyTorch builds without a
    # legacy FP8 storage type. The kernel still sees an E4M3 output buffer.
    buffers = out[0].view(torch.float8_e4m3fn), out[1]
    run = stock_pipeline(args, kv, slots, buffers)

    def restore_cache():
        args["k_cache"].copy_(initial)

    stock = TimedGraph(STAGES["stock"], run, restore_cache)
    graphs = {"stock": stock}
    stock.replay()
    actual_lse = stock.outputs[2]
    assert (actual_lse.shape, actual_lse.stride(), actual_lse.dtype) == (
        lse.shape,
        lse.stride(),
        lse.dtype,
    )
    lse.copy_(actual_lse)
    if native_bf16:
        native = TimedGraph(
            STAGES["native_bf16"],
            stock_pipeline(args, kv, slots, None, native_bf16=True),
            restore_cache,
        )
        native.replay()
        assert (
            native.names[:3] == stock.names[:3] and native.names[-1] != stock.names[-1]
        )
        assert native.launches[-1]["grid"][:2] == [len(args["q"]), 16]
        assert torch.equal(native.outputs[2], lse)
        graphs["native_bf16"] = native
    torch.cuda.synchronize()
    set_stock_graphs(graphs)
    return {name: graph.launches for name, graph in graphs.items()}


def benchmark(requests, options):
    import vllm._C_stable_libtorch  # noqa: F401

    args, kv, slots = make_inputs(requests, options.seed)
    q, cache = args["q"], args["k_cache"]
    initial, raw_q = cache.clone(), q.clone()
    n = len(q)
    x, sf = output_buffers(n)
    lse = torch.empty((n, 64), dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    # The extensions register identical torch.ops names. Only the stock worker
    # imports vllm._flashmla_C. Both processes see the same GPU tensors via IPC.
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as stock:
        launches = stock.submit(
            prepare_stock,
            args,
            kv,
            slots,
            (x.view(torch.uint8), sf),
            lse,
            initial,
            options.native_bf16,
        ).result()
        updated = cache.clone()
        assert not torch.equal(initial, updated), (
            "Stock replay left the SWA cache unchanged"
        )
        assert torch.equal(q, raw_q), "Stock replay modified the raw query"
        fused = TimedGraph(
            STAGES["fused"],
            fused_pipeline(args, kv, slots, output_buffers(n)),
            lambda: cache.copy_(initial),
        )
        fused.replay()
        assert torch.equal(cache, updated), (
            "The graph replays produced different SWA bytes"
        )
        assert torch.equal(q, raw_q), "Fused replay modified the raw query"
        accuracy = validate(args, (x, sf, lse), fused.outputs)
        accuracy.update(
            raw_q_unchanged=True,
            swa_cache_byte_exact=True,
            stock_fp8_and_scales_byte_exact=True,
        )
        torch.cuda.synchronize()

        launches["fused"] = fused.launches
        samples = collect_rounds(
            fused, stock, launches, options.rounds, options.repeats
        )
        stock.submit(release_stock).result()

    unique_swa = args["indices_in_kvcache"].unique().numel()
    unique_c2 = args["extra_indices_in_kvcache"].unique().numel()
    flops = 2 * n * 64 * (128 + 512) * (512 + 512)
    volume = 2 * n * 64 * (512 + 512) + 584 * (unique_swa + unique_c2)
    results = {
        arm: summarize(rows, launches[arm], n, flops, volume)
        for arm, rows in samples.items()
    }
    ratio = results["stock"]["median_us"] / results["fused"]["median_us"]
    return {
        "requests": requests,
        "queries": n,
        "unique_swa": unique_swa,
        "unique_c2": unique_c2,
        "qk_pv_flops": flops,
        "logical_bytes": volume,
        **results,
        "speedup": ratio,
        "latency_reduction_pct": 100 * (1 - 1 / ratio),
        "accuracy": accuracy,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--requests",
        type=int,
        nargs="+",
        choices=(32, 64, 128),
        default=[32, 64, 128],
        help="requests per GPU, each with four query positions",
    )
    parser.add_argument(
        "--rounds", type=int, default=12, help="paired rounds per shape"
    )
    parser.add_argument(
        "--repeats", type=int, default=24, help="graph replays per arm per round"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=4100,
        help="input seed offset (added to request count)",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="write raw samples and metrics to JSON",
    )
    parser.add_argument(
        "--native-bf16",
        action="store_true",
        help="also time vLLM's native split-KV path through BF16 inverse RoPE "
        "(requires the vLLM wheel's full Python runtime dependencies)",
    )
    options = parser.parse_args()
    if (
        options.rounds < 1
        or options.repeats < 1
        or options.rounds * options.repeats < 2
    ):
        parser.error(
            "need positive round/replay counts and at least two samples per arm"
        )
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0):
        parser.error("select a Hopper SM90 GPU with CUDA_VISIBLE_DEVICES")
    options.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    report = {
        "environment": environment(),
        "seed": options.seed,
        "rounds": options.rounds,
        "repeats": options.repeats,
        "queries_per_request": 4,
        "quant_group_size": 128,
        "native_bf16": options.native_bf16,
        "cases": [],
    }
    for requests in options.requests:
        row = benchmark(requests, options)
        report["cases"].append(row)
        arms = (
            ("native_bf16", "stock", "fused")
            if options.native_bf16
            else ("stock", "fused")
        )
        times = ", ".join(f"{arm} {row[arm]['median_us']:.2f} us" for arm in arms)
        print(f"{requests} x 4: {times}", flush=True)
        torch.cuda.empty_cache()
    options.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {options.output}")


if __name__ == "__main__":
    main()
