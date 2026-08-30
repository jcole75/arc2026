# Qwen3.8-Flash-Next GH200 ARC-2 smoke

## Status

Execution admitted on GH200A only after both of that host's full30 arms
finished 30/30 with zero failed orchestrator jobs.  GH200B remains occupied
and is untouched.  The existing Qwen3.8-27B NVFP4 container, launch command,
model, and experiment artifacts are preserved; it is stopped only after the
Flash runtime, model hashes, and idle-host checks pass.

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

- llama.cpp runtime: Unsloth prebuilt release tag
  `b10639-mix-f6f92fe`, source commit
  `2a36554fc89e1fdbbd0de8cb382afbc1677b1b65`.  This release was published
  after the original PR-head contract and is built locally for GH200's ARM64
  host with CUDA 12.8 / SM90; the downloaded x86-64 prebuilt was rejected by
  an architecture probe before model load.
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
first written.  The execution uses the explicitly recorded newer Unsloth
release above rather than silently substituting current llama.cpp main.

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

### Stage 1 execution result

`UD-Q2_K_XL` passed Stage 1 on GH200A.  All three shards matched the frozen
byte counts and SHA-256 values above.  Native `llama-server` reports build
10639 / commit `2a36554fc`; its binary SHA-256 is
`f0bb66f564ad966140cd41cec897466a485363e8ce65b57c6b181e71ff1e8f16`.
The exact idle 27B container was inspected and its launch command archived,
then stopped without deleting the container or model.  Flash started on
127.0.0.1:8001 with one slot, 65,536 context, `--n-gpu-layers 99`, Flash
Attention, and q8_0 K/V cache.  The observed residency below is authoritative;
the layer flag must not be paraphrased as proof that every architecture-specific
table resides in HBM.

The ready server used 49,597 MiB of 97,871 MiB HBM, leaving 47,172 MiB free.
Its OpenAI-compatible model metadata reports 65,536 active context and
262,144 trained context.  A thinking request returned separate
`reasoning_content` and final `content` correctly in 1.83 seconds: 82 prompt
tokens at 311.45 tokens/s and 115 generated tokens at 72.97 tokens/s.  The
isolated bubblewrap OpenCode tool gate then read the seeded workspace file and
wrote the exact `FLASH_TOOL_OK\n` artifact in three agent steps (7,236 input,
240 output tokens), with rc0, no timeout, and no stderr.  Q2 therefore passes
the load, memory, health, models, reasoning/final, throughput, and sandboxed
file-tool gates; the IQ1 fallback is not needed.

## Stage 2: matched ARC smoke

The exact orchestrator plan is frozen at
`docs/experiments/qwen38_flash_next_gh200_smoke_plan_20260827.json`.
Its file SHA-256 is
`bc7155a05ed5a9bec110c490521129e02b6dae5c78a917afe47e8703ef8d2d49`;
the orchestrator canonical plan and common settings SHA-256 values are
`9cce205c11ca5bdbed75ce5e0cb8371010c94b001a7a9a2237c12e0e4c2f780a`
and `45d937742fdfd0d583af1bf89a6a0eeafed89a5a7560a9bbb50589ff8a5cb29f`.
The Stage 2 root is
`/home/ubuntu/arc2026/eval_out/qwen38_flash_next_q2_stage2_c1_20260827`.
Launch validation found exactly one active whole-task job (`221dfab4`), three
pending, zero completed/failed, and peak/target concurrency one.  The live
dashboard is
`grouped-gh200a-qwen38-flash-next-q2-stage2-c1-20260827.html` in the shared
dashboard directory and initially showed one precommit / three queued tasks.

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

## Current bounded c4 recovery evidence

The initial c4 server accidentally divided a 65,536 aggregate context into
four 16,384-token slots, so its truncations are diagnostic only. A corrected
c15 server with 15 full 65,536-token slots and a corrected c8 server with eight
full slots both later aborted in the CUDA fused RMSNorm path. A fusion-off c8
attempt crossed that boundary but failed in CUDA PDL. None of those roots is
model-quality evidence.

The current recovery disables both fusion and PDL and keeps four independent
65,536-token slots (`--parallel 4 --ctx-size 262144`, q8 K/V). It runs the exact
frozen confirm15 task list with unchanged OpenCode settings and strict isolated
sandboxing. At the first three completed tasks it had zero runtime/protocol
errors and no forbidden-access success:

| Task | Flash points | Flash seconds | 27B A points | 27B A seconds | 27B B points | 27B B seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `221dfab4` | 0.0 | 3,336.23 | 0.0 | 1,857.61 | 0.5 | 825.08 |
| `332f06d7` | 1.0 | 4,863.19 | 1.0 | 2,172.45 | 1.0 | 1,557.14 |
| `446ef5d2` | 0.5 | 4,770.58 | 0.0 | 2,869.91 | 1.0 | 5,327.04 |
| `53fb4810` | 1.0 | 3,003.11 | 1.0 | 909.36 | 1.0 | 1,142.63 |

On this small matched prefix Flash has 2.5 official=strict points versus
2.0 for both the original A control and the live B replicate. Its summed task
time is 15,973.11 seconds, 2.05 times A's 7,809.33 and 1.80 times B's
8,851.89. That remains inside the preregistered 2.5x runtime gate, but four
tasks are far too few for promotion. Continue the frozen 15-task run unchanged
and decide only from the terminal matched official score, strict score, and
wall/task time.
