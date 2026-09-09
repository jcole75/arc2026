# NVARC 4B inference compatibility with the Uno engine

This is the first target-checkpoint GPU gate for a possible NVARC diffusion
adapter. It is not an ARC evaluation, a TTT comparison, or a diffusion speed
measurement. The released Uno 8B adapter is not used with the 4B checkpoint.

## Frozen pilot

- Checkpoint: `/media/jcole75/8T/arc2026-data/models/nvarc-qwen3-4b-step93000-kaggle`.
- Output: `/media/jcole75/8T/arc2026-runs/nvarc_uno_ar_canary_20260909`.
- Launcher: `scripts/run_nvarc_uno_ar_canary_20260909.py`.
- Unit: `arc-nvarc-uno-ar-canary-20260909.service`.
- Dispatch invocation: `1e7753b2262d4d069156516260570759`.
- Hardware: local RTX 3090, shared research GPU lease; empty GPU required before
  each arm. Existing GH200 solvers and queues are untouched.
- Arms: Hugging Face Qwen3 autoregression followed by Uno's Nano-VLLM engine
  with the previously implemented one-forward autoregressive decoder, no LoRA.
- BF16 transformer and output head, FlashAttention 2, greedy decoding, seed
  20260909, concurrency one, 64-token diagnostic output ceiling, EOS token 15.
- Two explicit synthetic grid-token prompts; no task corpus, hidden queries,
  labels, TTT, adapter training, or correctness scoring.
- Compare token IDs before the first EOS; retain the raw outputs. An empty
  output or token-cap termination is inspectable and is not a task solve.

The checkpoint has a custom 16-token vocabulary and no chat template. Explicit
role/grid tokens avoid applying the unrelated 8B tokenizer or template.
These synthetic prompts do not establish compatibility with every NVARC
competition prompt or its TTT/rescoring paths.

`PLAN.json` binds model weight shards, configuration, tokenizer, source receipt,
launcher, and raw prompt IDs before generation. `hf.json`, `nano.json`, arm logs,
and `STATUS.json` are the authoritative result artifacts. An arm failure stops
this pilot without a retry; any correction must preserve the failed receipt.

The three-task NVARC timing profile spent 750.05 of 1123.27 controller seconds
in decoding (66.77%), but only 3/5 queries had decoded candidates. That makes
decode acceleration relevant while leaving full-coverage throughput unresolved.
This pilot cannot resolve that larger coverage or competition runtime question.

## First setup failure and separate retry

The first HF stage failed before model inference: `device_map` requires the
optional Accelerate package, which is absent in the pinned feasibility runtime.
The original output directory and terminal receipt remain intact. The corrected
launcher uses ordinary CPU loading followed by `.to('cuda:0')`, and writes to
`/media/jcole75/8T/arc2026-runs/nvarc_uno_ar_canary_20260909_retry2`.
No model, prompt, precision, or decoding setting changed. The registered
systemd unit was restarted only after its first invocation was terminal with
MainPID zero. The retry plan binds the corrected launcher hash separately.

## Completed retry result

The retry completed successfully; both prompts had exact greedy token agreement
before EOS (5 and 7 tokens), with neither reaching the 64-token diagnostic
ceiling. Both engines reproduced the synthetic copy transformation. The Nano
engine recorded 12 accepted tokens, 12 decoder forwards and no preemptions.

HF generation took 1.7662 seconds; Nano generation took 3.7488 seconds. These
short cold-path measurements do not establish throughput or a speedup. Total
process measurements (78.55 versus 39.44 seconds) also include different load
paths and cache order and must not be used as an acceleration claim.

The local GPU compute list was empty after completion. `COMPARISON.json` binds
the plan, terminal receipt and both output artifacts. Basic 4B model/runtime
compatibility is now demonstrated on this limited scope. The next gate is a
CPU training-layout prototype with causal-isolation and adapter-routing checks;
no 4B diffusion adapter has been trained.
