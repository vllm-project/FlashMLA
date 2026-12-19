# Reproduce head-major sparse decode and prefill on Hopper

Run this benchmark from a checkout of the PR on a Linux x86-64 machine with a Hopper GPU, a CUDA 13.0 toolkit (`nvcc`), a compatible NVIDIA driver with CUPTI, Git and uv. The inputs are synthetic. One GPU is sufficient.

## Build and run

Set `CUDA_HOME` to a CUDA 13.0 toolkit. The pinned public vLLM wheel supplies the baseline attention and rotary kernels. Install its runtime dependencies to include the native BF16 output controls. Each command below runs from the FlashMLA repository root.

```bash
git submodule update --init csrc/3rdparty/cutlass
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  torch==2.14.0 triton==3.8.0 numpy==2.3.5 pytest==9.2.0 \
  ninja==1.13.2 setuptools==80.10.2 packaging==26.4 wheel==0.48.0
uv pip install --python .venv/bin/python \
  'https://wheels.vllm.ai/e5fb19408db2ab9e584464399d64c88fe6916459/vllm-0.34.1rc1.dev122%2Bge5fb19408-cp38-abi3-manylinux_2_28_x86_64.whl#sha256=94a2a85eb6250f2d5958653d805ce3a32bf9228f842c86a7b79444029a4db646'

PATH="$PWD/.venv/bin:$CUDA_HOME/bin:$PATH" FLASH_MLA_DISABLE_SM100=1 \
  NVCC_THREADS=1 MAX_JOBS=8 .venv/bin/python setup.py build_ext --inplace
export CUDA_VISIBLE_DEVICES=0
.venv/bin/python -m pytest -q tests/test_sm90_fused_decode.py tests/test_sm90_fused_prefill.py tests/test_api_registration.py tests/test_output_buffer_api.py
.venv/bin/python benchmark/bench_sm90_fused_decode.py --native-bf16 --output ../h20-decode.json
.venv/bin/python benchmark/bench_sm90_fused_prefill.py --native-bf16 --output ../h20-prefill.json
```

For a quick smoke test, use `--requests 32 --rounds 2 --repeats 2` for decode or `--tokens 128 --rounds 2 --repeats 2` for prefill. The defaults cover the full workloads. The FP8-only comparisons also work with the same wheel installed using `--no-deps` after the pinned dependencies above, omitting `--native-bf16`.

## Decode

Each request contributes four query positions. The three cases have 32, 64 and 128 requests on one GPU, giving 128, 256 and 512 queries. Each query has 64 heads of width 512 and attends to 128 SWA entries and 512 C2 entries selected from 32,768 candidates per request. Both caches use the Hopper 584-byte format and 32-token pages. The sizes follow the [64-head DeepSeek performance cases](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/tests/test-fused-norm-rope-attn-rope-cast.py#L539-L542).

| Path | Timed GPU work in execution order |
| --- | --- |
| Native BF16 (`--native-bf16`) | vLLM Q RoPE and SWA KV insertion, FlashMLA split-KV attention, combine, vLLM inverse RoPE with `quantize=False` |
| Split-KV with FP8 adapter | Same first three kernels, benchmark Triton inverse RoPE and K128 FP8 cast |
| FlashMLA fused | vLLM SWA KV insertion, `decode_head_major` with Q RoPE, attention, inverse RoPE and K128 FP8 cast |

The processes share the same unrotated BF16 Q, raw SWA KV and cache tensors through CUDA IPC. Each replay restores the initial SWA cache and updates one distinct attended slot per query. C2 data, sparse indices and split-KV scheduler metadata are ready before timing. The FP8 paths end at contiguous head-major E4M3 `[T,8,4096]`, one power-of-two FP32 scale per 128 channels in `[T,8,32]` with unit token stride, and FP32 LSE `[T,64]`. The native BF16 path produces the activation layout used by vLLM's BF16 grouped projection. Timing ends before `wo_a` in all three cases.

Before timing, the script checks that Q is unchanged, that both graph replays produce byte-identical updated SWA caches, and that vLLM's rotated Q and the adapter's FP8 values and scale bytes match a PyTorch reference exactly. It compares every dequantized output and LSE between paths and checks three query rows per shape against independent FP32 attention.

## Prefill

The three paths share normalized, unrotated BF16 Q of shape `[T,64,512]`, a gathered and already rotated BF16 KV tensor `[32768,1,512]`, and the same sparse indices, valid lengths, sink and rotary positions. KV preparation and selection are outside the timed interval. In the two controls, vLLM rotates only the last 64 Q channels into a separate buffer. Its identical 448-channel prefix is populated before timing. Each graph replay therefore reads the same raw Q and requires no timed full-Q copy.

| Path | Timed GPU work in execution order |
| --- | --- |
| BF16 output control (`--native-bf16`) | vLLM Q RoPE → wheel FlashMLA BF16 sparse prefill → vLLM inverse RoPE with `quantize=False` |
| Matched FP8 output control | The same Q RoPE and sparse prefill → benchmark inverse RoPE and K128 cast |
| Fused FP8 | `prefill_head_major` applies Q RoPE, sparse attention, inverse RoPE and the K128 cast in one kernel |

Each shape uses 128, 1,024 or 4,096 query rows on one GPU. `--patterns full` selects 640 distinct gathered rows per query uniformly from the pool. `--patterns causal` starts one synthetic prompt at position zero. Position `p` can attend to its latest `min(128,p+1)` uncompressed rows and up to 512 uniformly sampled completed pairs out of `floor((p+1)/2)` available compressed rows. The two sources occupy disjoint regions in the gathered tensor. The valid indices are packed at the front of each 640-entry row. Both patterns use precomputed indices.

The stock and candidate CUDA extensions run in separate processes and use the same input tensors through CUDA IPC. The benchmark checks Q preservation, the full dequantized output, max logits and LSE. It records the count of differing FP8 bytes and scales, and independently checks the adapter on sampled rows. The unit tests also cover an independent dense masked reference, empty and partially filled rows, and decode and prefill writing disjoint slices of the same output pair under CUDA Graph replay.

## Read the results

Each JSON contains raw per-round GPU times in microseconds, launch names and grids, numerical errors, GPU and software versions, the checkout revision and the SHA-256 of the measured extensions. Launch-sequence checks verify 4/4/2 kernels for decode and 3/3/1 for prefill (BF16 control, matched FP8 control, fused).

Each CUDA graph is warmed. Each of 12 rounds times 24 replays per path. The benchmark cycles through all permutations of the enabled paths. Before every replay, a separate write scrubs at least three times the L2 capacity (minimum 128 MiB). CUPTI measures the first graph kernel's start through the last kernel's completion, including gaps between kernels. Decode cache restoration, L2 eviction and host work are outside that span.

Headline latency is the median of the 12 round medians. P95 pools all 288 replays per path and shape. Speedup is stock latency divided by fused latency. Effective TFLOP/s counts QK and PV as `2 × 64 × (512 + 512) × sum(valid KV lengths)` FLOPs. For decode and full-width prefill, the sum is `T × 640`. Decode effective TB/s uses the DeepSeek logical volume, `2 × T × 64 × (512 + 512) + 584 × (unique SWA slots + unique C2 slots)` bytes. Physical HBM traffic requires a hardware counter measurement.
