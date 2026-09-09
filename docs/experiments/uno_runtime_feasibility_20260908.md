# Uno runtime feasibility audit — 2026-09-08

This is a source-only audit of the official Uno repository for a possible local RTX 3090/L4 or GH200 smoke. It did not install dependencies, download weights, start a GPU process, or change a frozen experiment.

The source checkout is pinned at commit `b1cb7af9eda01342cc4e861ec2b135acf810c6d7` and was clean. The full source receipt, including hashes of the inspected files, is on 8T at:

`/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/SOURCE_RECEIPT.json`

Receipt SHA-256: `fe04b4eff5a26d193b0508874cc6812492457cd1a7cd086b93d6933fad83cae7`.

## What the released code supports

The release has two explicit model families in `nano_vllm_uno/engine/model_runner.py`: `qwen3`/`sdar` use the native `Qwen3ForCausalLM`; `xllm`, `k2_aurora`, and `k2_horizon` use `XllmForCausalLM`. Other model types fail before loading. This is an architecture dispatch list, not a general Transformers compatibility layer.

The public model table contains Uno Qwen3-8B, Uno 8B, and Uno 1B. There is no released Uno Qwen3.5 9B/27B or Qwen3.8 9B/27B adapter. A Qwen3.5/3.8 trial would require a new Uno-prepared model interface, conditional gated-LoRA adapter, and training artifact; it cannot use the current vLLM/OpenCode server as a drop-in backend.

The runtime is a Python CLI around a custom Nano-vLLM engine. The repository contains no OpenAI-compatible inference server, HTTP `/v1/chat/completions` endpoint, streaming API, tool-call interface, or multimodal image path. The current OpenCode harness therefore needs a separate adapter/process boundary if Uno is ever tested there.

The repository exposes a nominal AR control through `SamplingParams.diffusion_block_size=1`, whose comment says size 1 is autoregressive. However, `TwoPassDecoder.run_cycle()` still runs `draft_stage()` and `verify_stage()`, and `_apply_committed_rows()` records two forwards per cycle. There is no explicit `--ar-baseline` switch. Treat `B=1` as an internal control path until a real base-AR implementation is separately measured; do not call it a clean one-forward AR baseline.

## GPU/backend matrix

| Target | Linear sampler | Tree sampler | Evidence and qualification |
|---|---|---|---|
| RTX 3090 (Ampere, SM86) | Feasible in principle with FA2 | Not supported by the official FA3 target list | FlashAttention-2 documents Ampere support; Uno README says FA2 is sufficient for linear decoding. |
| L4 (Ada, SM89) | Feasible in principle with FA2 | Not supported by the official FA3 target list | Same FA2 qualification; a wheel/build and actual kernel smoke are still required. |
| GH200 (Hopper GPU, Arm Grace CPU) | FA2 possible, but the released wheel path is x86_64 | Plausible only after a native Hopper/ARM build and smoke | FlashAttention-3 documents H100/H800 and CUDA >=12.3, not GH200 by name. GH200's GPU is Hopper SM90, but the Uno README's FA2 wheel is tagged `linux_x86_64`; Grace is Arm. |

The official FlashAttention source explicitly lists FA2 support for Ampere, Ada, and Hopper, with BF16 on those architectures. It separately states that FA3 is optimized for Hopper and currently released for H100/H800. Uno's README installs FA2 from a prebuilt `cp310`/`linux_x86_64` wheel and builds FA3 from the `hopper` subdirectory. Therefore:

- 3090/L4 should start with **linear FA2 only**.
- Tree FA3 should not be attempted on 3090/L4.
- GH200 must be treated as a native-build porting gate: use an Arm-compatible Python/Torch/Triton stack, build the attention backend on the host, and record `nvidia-smi`, `torch.cuda.get_device_capability()`, import success, and one decode. H100 documentation alone is not GH200 validation.

The GH200 CPU/ABI issue is concrete: NVIDIA identifies GH200 as an Arm Grace CPU paired with a Hopper GPU. The Uno release's dependency recipe is not an Arm wheel recipe, and its custom engine has not been shown to work on the Grace userland.

## Context, KV cache, and parallelism

`nano_vllm_uno.config.Config` defaults are `max_model_len=8192`, `max_num_batched_tokens=16384`, `max_num_seqs=512`, `gpu_memory_utilization=0.9`, KV page size 256, and tensor parallel size 1. The Qwen3 example wrapper raises the first two limits to 32,768 and defaults to FA2. KV pages are computed from free CUDA memory after warmup and the configured utilization fraction; there is no independent fixed KV-budget flag.

The engine warms up at the configured batch/context shape, allocates the KV cache, and then captures CUDA graphs unless eager mode is selected. Large `max_model_len`, `max_num_batched_tokens`, or `max_num_seqs` therefore affect startup memory before the first user request. Tensor parallelism uses NCCL and local TCP/file/shared-memory coordination; `tensor_parallel_size` is bounded to 1–8. The data-parallel wrapper launches local subprocesses and partitions `CUDA_VISIBLE_DEVICES`; it is not a multi-node server.

Conservative first settings for a 24-GB 3090/L4 are:

```text
max_model_len=8192
max_num_batched_tokens=8192
max_num_seqs=1
max_diffusion_block_size=8
attention_backend=fa2
gpu_memory_utilization=0.85
```

Only after a clean decode should context be raised to 16,384 and then 32,768. A GH200 smoke can start at 32,768 context/batched tokens, `max_num_seqs=1`, utilization 0.9, and then test tree `(B,K,V)=(16,32,60)` after FA3 import/build succeeds. Every run must record warmup, KV page count, CUDA-graph capture status, peak memory, and preemptions.

## Proposed no-download paired smoke

These commands are staged examples only. They require a released Qwen3-8B snapshot already present on approved storage; `--hf-local-files-only` makes a missing snapshot fail instead of downloading it. Set `MODEL_DIR` to the local snapshot containing the frozen base and `adapter/` directory.

```bash
set -euo pipefail
UNO=/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/source
MODEL_DIR=/media/jcole75/8T/models/s-sahoo--uno-qwen3-8B
OUT=/media/jcole75/8T/arc2026-runs/uno_feasibility_20260908/smoke
mkdir -p "$OUT"
test -f "$UNO/inference.py"
test -f "$MODEL_DIR/config.json"
test -f "$MODEL_DIR/adapter/adapter_config.json"
PROMPT='Return exactly the token UNO_SMOKE_OK and nothing else.'

# 3090/L4 linear Uno path; synthetic text only.
CUDA_VISIBLE_DEVICES=0 python "$UNO/inference.py" \
  --model "$MODEL_DIR" --gated-lora-subfolder adapter \
  --hf-local-files-only --prompt "$PROMPT" \
  --max-tokens 128 --max-model-len 8192 \
  --max-num-batched-tokens 8192 --max-num-seqs 1 \
  --gpu-memory-utilization 0.85 --attention-backend fa2 \
  --diffusion-block-size 8 --temperature 0 \
  > "$OUT/uno_linear_l4_or_3090.json"

# Base checkpoint control. This omits the adapter; B=1 is an internal
# control path and must be reported with its measured forward statistics.
CUDA_VISIBLE_DEVICES=0 python "$UNO/inference.py" \
  --model "$MODEL_DIR" --hf-local-files-only --prompt "$PROMPT" \
  --max-tokens 128 --max-model-len 8192 \
  --max-num-batched-tokens 8192 --max-num-seqs 1 \
  --gpu-memory-utilization 0.85 --attention-backend fa2 \
  --diffusion-block-size 1 --temperature 0 \
  > "$OUT/base_b1_control_l4_or_3090.json"

sha256sum "$OUT"/*.json > "$OUT/OUTPUT_SHA256SUMS"
```

For a GH200 tree smoke, use the same local snapshot and prompt only after the Arm/native dependency gate passes:

```bash
CUDA_VISIBLE_DEVICES=0 python "$UNO/inference.py" \
  --model "$MODEL_DIR" --gated-lora-subfolder adapter \
  --hf-local-files-only --prompt "$PROMPT" \
  --max-tokens 128 --max-model-len 32768 \
  --max-num-batched-tokens 32768 --max-num-seqs 1 \
  --gpu-memory-utilization 0.90 --attention-backend fa3 \
  --diffusion-block-size 16 --tree-candidate-top-k 32 \
  --tree-verify-size 60 --temperature 0 \
  > "$OUT/uno_tree_gh200.json"
```

Before any model request, the target-specific preflight should run:

```bash
python - <<'PY'
import torch
print({'torch': torch.__version__, 'cuda': torch.version.cuda,
       'device': torch.cuda.get_device_name(0),
       'capability': torch.cuda.get_device_capability(0)})
PY
python -c 'import flash_attn; print("FA2 import OK")'       # 3090/L4 linear
# GH200 only, after native FA3 build:
python -c 'import flash_attn_interface; print("FA3 import OK")'
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
```

The smoke is a runtime/adapter check, not an ARC result and not evidence that Uno can serve OpenCode tools. A useful follow-up requires a small OpenAI-compatible wrapper around the CLI/engine, explicit request serialization, and a separate clean one-forward AR control.

## Decision

A local 3090/L4 **linear FA2** reproduction is technically plausible once the released Qwen3-8B snapshot and pinned Python 3.10/Torch 2.11 environment are staged on 8T. It should be a standalone synthetic throughput/equivalence experiment; it is not a Qwen3.5/3.8 trial and cannot be wired directly into the existing vLLM/OpenCode service.

A GH200 **tree FA3** trial is potentially attractive but remains blocked by the Arm/x86_64 package boundary, the lack of a GH200-specific FA3 statement in the official source, and the absence of an OpenAI server surface. The minimum next action is a native dependency/import smoke on a funded GH200, followed by the synthetic paired command above. No GPU or model launch is justified from this source audit alone.

## Primary sources

- [Uno repository at the pinned commit](https://github.com/ifm-ai/uno/tree/b1cb7af9eda01342cc4e861ec2b135acf810c6d7)
- [Uno README](https://github.com/ifm-ai/uno/blob/b1cb7af9eda01342cc4e861ec2b135acf810c6d7/README.md)
- [Uno Qwen3 model runner](https://github.com/ifm-ai/uno/blob/b1cb7af9eda01342cc4e861ec2b135acf810c6d7/nano_vllm_uno/engine/model_runner.py)
- [Uno attention/backend code](https://github.com/ifm-ai/uno/blob/b1cb7af9eda01342cc4e861ec2b135acf810c6d7/nano_vllm_uno/layers/attention.py)
- [Official FlashAttention support matrix](https://raw.githubusercontent.com/Dao-AILab/flash-attention/main/README.md)
- [NVIDIA Grace/GH200 architecture guide](https://docs.nvidia.com/grace-performance-tuning-guide.pdf)
