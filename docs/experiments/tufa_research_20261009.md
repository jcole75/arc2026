# Tufa Labs: public footprint (2026-10-09 evening research)

Requested by the user ("find out all you can on Tufa's approach"). Nothing public shows their ARC-AGI-2 method;
members have posted nothing in the ARC-AGI-2 forum, and no ARC-AGI-2 weights/notebooks are public.

## Verified
- LB: 32.5 (08-24) → 49.9 (09-14) → 58.3 → 71.1 (09-15/16) → 83.1 (09-22) → 88.1 (10-07); full ~12 h runs.
- 08-18: Dries Smit uploads the official Qwen3.8-27B FP8 (with the 477 MB MTP shard) to Kaggle, 6 days before
  their first ARC-AGI-2 score. The ARC-AGI-2 team id is much newer than their ARC-AGI-3 team (formed ~August).
- 09-09: GitHub org forks slime, miles, verl (RL post-training), sglang, vllm, flashinfer, flash-attention,
  transformers, transformer-engine; created and last pushed the same day (no public commits). The 48 → 83 climb
  follows 4–13 days later. Lab focus: RLVR / GRPO / on-policy self-distillation (OPSD paper arXiv 2605.30070:
  the student-vs-privileged-self-teacher gap before training predicts the RL gain, R² 0.95–0.996; LiveCodeBench,
  Qwen3 0.6–8B; no ARC).
- `context-answer-metamodels` (10-06): one "init" commit, empty README. `tufazip`: enwik9 compressor, unrelated.
- Duck (ARC-AGI-3) serving, from its public setup_commands.json: vLLM 0.19, Qwen3.6-27B FP8, TP1 on an RTX Pro
  6000, 64k context, prefix caching, preserve_thinking, qwen3_coder tool parser, temperature 0.6 / top-p 0.95 /
  top-k 20, no speculative decoding, 28 concurrent games; Makefile has runtime LoRA reloading (rank 16) plumbing.
- Jeroen (09-23): final solution to be released after the competition.

## Speculative
- A post-trained Qwen3.8-27B (RL or OPSD on ARC with privileged context: true outputs or execution feedback),
  private dataset. Possibly program verification carried over from the Duck; possibly SGLang serving.

## Checks against our pipeline
- preserve_thinking: our chained follow-ups already carry the earlier reasoning (median prompt 75k tokens vs 6.5k
  for first turns), so no change needed.
- Sampling: Duck uses temperature 0.6; we use the model's generation config (temperature 1.0, top-k 20, top-p 0.95).
  Untested on ARC-AGI-2 direct prompting: a GH200 eval120 attempt-1 arm would measure it.
- Self-distillation screen (their own law): measure the 27B's direct accuracy vs accuracy with privileged hints
  (a failed train pair, a solution sketch). A large gap predicts RL/OPSD gains. Fine-tuning is a long shot per the
  user (10-08); this screen is the cheap way to size it.

Files: scratchpad/tufa/ (Duck notebooks, TAAF source bundles, dataset metadata, forum dumps).
