# Qwen3.8-Flash-Next GH200 ARC-2 smoke

## Status

Prepared only. Do not build, download, replace a server, or launch this arm
while either GH200 is running the matched rolling-c15 experiments. The first
execution must use a newly idle host and must preserve the existing
Qwen3.8-27B NVFP4 service and artifacts.

## Why this is worth a bounded test

Qwen3.8-Flash-Next is a 125B-total / 6B-activated experimental Qwen4 MoE with
a native 262,144-token context. Its sparse active parameter count makes it a
plausible higher-quality code agent, but the large PLE/ngram tables make its
small GGUFs memory-heavy. Public coding benchmarks are screening evidence,
not ARC evidence; promotion requires the same host-side ARC scorer and
label-safe OpenCode protocol used for the 27B controls.

Authoritative upstream references:

- <https://unsloth.ai/docs/models/qwen3.8-next>
- <https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF>
- <https://github.com/ggml-org/llama.cpp/pull/27742>

## Frozen runtime and model

Use an isolated checkout and port. Do not modify the installed llama.cpp,
vLLM environment, or port 8000.

- llama.cpp PR 27742 head:
  `035e22731a7fd70b9854b3a2d64ec68e9b1a45d3`
- Preferred first quant: `UD-Q2_K_XL` (78,869,128,864 bytes across three
  shards, about 73.46 GiB).
- Fallback only if Q2 cannot satisfy the memory/context gate: `UD-IQ1_M`
  (74,538,755,776 bytes, about 69.42 GiB).
- Model endpoint: `http://127.0.0.1:8001`.
- Served model name: `qwen38-flash-next-q2`.
- Context: 65,536 for the matched ARC smoke. Do not claim 262K viability from
  the 65K experiment.

Q2 shard contracts from the Hugging Face repository on 2026-08-27:

| shard | bytes | SHA-256 |
|---|---:|---|
| `Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf` | 10,946,624 | `a4f3b21e77353999829f2f767e9ac21ce9c71d29a74f2cc9eda48c9bf23c8b86` |
| `Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00003.gguf` | 49,979,779,296 | `2e3bf1ee7d2a04e261e9f342a2d968f696cce5941d082b0e434deb9b1edc12c6` |
| `Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00003.gguf` | 28,878,402,944 | `ec8c106759fdf4f463039c34c0707718d7d8908d53d892bd4f002e71620803f9` |

The PR was open and reported an unstable merge state when this contract was
written. Build the pinned head itself; do not silently substitute the current
llama.cpp main branch.

## Admission and safety gates

Before any build or model download:

1. Confirm the selected host has no evaluator, OpenCode child, rolling
   orchestrator, or queued follow-up that owns the GPU.
2. Confirm the current vLLM has zero running/waiting requests and archive its
   terminal experiment first.
3. Preserve the vLLM launch command and PID. Stop it only after the above
   checks, and never delete its model or environment.
4. Require at least 120 GB free filesystem space for the checkout, build, GGUF
   shards, logs, and partial-download headroom.
5. Keep the Flash-Next checkout, model, server log, PID, and experiment root
   unique. A failed preflight must not overwrite a result from another model.

## Stage 1: server/API gate

Build the pinned CUDA llama.cpp in an isolated directory, verify the binary
commit, download all three Q2 shards, and verify every shard hash before model
load. Start one server at port 8001 with the first shard as `--model`, full GPU
offload, 65,536 context, and exactly one parallel sequence.

The server gate passes only if all of the following are recorded:

- clean process exit or readiness without CUDA OOM;
- resident GPU/unified-memory peak leaving at least 4 GiB operational margin;
- `/health` and `/v1/models` succeed;
- a 1,024-token thinking request succeeds with the recommended
  `temperature=1.0`, `top_p=0.95`, `top_k=20`, and `min_p=0`;
- OpenAI-compatible messages preserve reasoning and final content;
- a minimal OpenCode file-read/write/tool-call smoke is protocol-clean;
- exact tokens/s, prompt-processing speed, wall time, model hash, binary hash,
  command line, and GPU-memory samples are archived.

If Q2 fails only the memory gate, repeat Stage 1 once with pinned `UD-IQ1_M`.
Do not weaken the 65K context or sandbox to make a quant pass.

## Stage 2: matched ARC smoke

Use the first four IDs in the frozen confirm15 order, without inspecting their
solutions inside the model runtime:

```text
221dfab4
2d0172a1
332f06d7
446ef5d2
```

Run one whole task at a time (`concurrency=1`) through the current exact-compat
OpenCode evaluator:

- context 65,536;
- solver output 32,768;
- unrestricted precommit reasoning, no format repair;
- precommit output 32,768;
- stage/precommit timeout 14,400 seconds;
- recovery/final-candidate timeout 1 second;
- `airv-mode=single`, `opencode-variant=xhigh`;
- isolated bubblewrap sandbox, no tool-first, no reasoning feed, no reconcile;
- empty NVARC input so scoring measures OpenCode only.

The host scorer opens solutions only after each whole-task record is frozen.
Archive task-macro top-1/top-2, query hits, cell accuracy, solver writes,
training verification, errors, stage timing, trace audit, and model throughput.

## Promotion gate

Do not run full holdout30 merely because the server starts. Promote to a
matched dev15 only if:

- all four task records are structurally complete and protocol-clean;
- there are no forbidden-access successes or fixture mutations;
- at least three tasks reach an executable solver write or a valid direct
  candidate;
- aggregate wall time per completed task is no worse than 2.5 times the
  corresponding 27B c8 control; and
- official task points are not less than 50% of the matched 27B control.

Promote from dev15 to full holdout30 only if official task points per wall-hour
meet or exceed the matched 27B c8 result. Report raw task accuracy and
points/hour separately: a sparse model that is more accurate per task but too
slow at concurrency one is not automatically a better Kaggle fallback.

## Kaggle decision

This model is not a candidate for the current L4x4 notebook. Even the smallest
published GGUF is roughly 72.5 GB, and this experimental architecture requires
the special llama.cpp implementation. Keep the existing 27B L4x4 notebook
unchanged unless a separately verified L4 deployment becomes practical.
