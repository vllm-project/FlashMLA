"""Cold-cache CUDA Graph timing and provenance for SM90 attention benchmarks."""

import gc
import hashlib
import itertools
import json
import platform
import statistics
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def kernel_events(run):
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        run()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    return sorted(
        (e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"]
    )


class TimedGraph:
    def __init__(self, stages, run, prepare=None):
        self.run = run  # Keep all captured tensors and the stock scheduler alive.
        self.prepare = prepare
        l2 = torch.cuda.get_device_properties(0).L2_cache_size
        self.scrub = torch.empty(
            max(128 << 20, 3 * l2), device="cuda", dtype=torch.uint8
        )
        run()  # Materialize scheduler metadata and compile outside graph capture.
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.outputs = run()
        for _ in range(8):
            self.replay()
        torch.cuda.synchronize()
        events = kernel_events(self.graph.replay)
        self.names = [e["name"] for e in events]
        if len(events) != len(stages) or any(
            stage not in name for stage, name in zip(stages, self.names)
        ):
            raise RuntimeError(
                f"Expected {stages}, got: {self.names}. "
                "Check the wheel and CUDA profiler."
            )
        self.launches = [
            {"name": e["name"], "grid": e["args"]["grid"], "block": e["args"]["block"]}
            for e in events
        ]

    def replay(self):
        if self.prepare is not None:
            self.prepare()
        self.scrub.zero_()
        self.graph.replay()

    def measure(self, repeats):
        def batch():
            for _ in range(repeats):
                self.replay()

        events = [e for e in kernel_events(batch) if e["name"] in self.names]
        if [e["name"] for e in events] != self.names * repeats:
            raise RuntimeError("CUPTI trace is missing or reordering graph kernels")
        n = len(self.names)
        spans = []
        for offset in range(0, len(events), n):
            row = events[offset : offset + n]
            spans.append(max(e["ts"] - row[0]["ts"] + e["dur"] for e in row))
        return spans


_stock_graphs = {}


def set_stock_graphs(graphs):
    _stock_graphs.update(graphs)


def measure_stock(arm, repeats):
    return _stock_graphs[arm].measure(repeats)


def release_stock():
    # Release the consumer's graph and IPC mappings while the producer is alive.
    _stock_graphs.clear()
    gc.collect()


def collect_rounds(fused, stock, arms, rounds, repeats):
    samples = {arm: [] for arm in arms}
    orders = list(itertools.permutations(arms))
    for r in range(rounds):
        for arm in orders[r % len(orders)]:
            times = (
                fused.measure(repeats)
                if arm == "fused"
                else stock.submit(measure_stock, arm, repeats).result()
            )
            samples[arm].append(times)
    return samples


def summarize(rounds, launches, queries, flops, volume=None):
    median = statistics.median(map(statistics.median, rounds))
    pooled = sorted(t for batch in rounds for t in batch)
    return {
        "median_us": median,
        "p95_us": statistics.quantiles(pooled, n=100, method="inclusive")[94],
        "queries_per_second": queries * 1e6 / median,
        "effective_tflop_s": flops / (median * 1e6),
        **({"effective_tb_s": volume / (median * 1e6)} if volume is not None else {}),
        "launches": launches,
        "round_samples_us": rounds,
    }


def environment():
    import vllm

    import flash_mla

    props = torch.cuda.get_device_properties(0)

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *args], text=True
        ).strip()

    def binary_digest(package, pattern):
        (path,) = Path(package.__file__).parent.glob(pattern)
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    return {
        "gpu": props.name,
        "sm_count": props.multi_processor_count,
        "l2_bytes": props.L2_cache_size,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).splitlines()[0],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": version("triton"),
        "vllm": version("vllm"),
        "flashmla_commit": git("rev-parse", "HEAD"),
        "flashmla_dirty": bool(
            git("status", "--porcelain", "--untracked-files=normal")
        ),
        "cutlass_commit": git("rev-parse", "HEAD:csrc/3rdparty/cutlass"),
        "candidate_sha256": binary_digest(flash_mla, "_flashmla_C*.so"),
        "stock_flashmla_sha256": binary_digest(vllm, "_flashmla_C*.so"),
        "vllm_kv_ops_sha256": binary_digest(vllm, "_C_stable_libtorch*.so"),
    }
