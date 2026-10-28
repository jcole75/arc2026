# Task: review our ARC-AGI-2 Kaggle submission settings for missed levers

We compete in Kaggle "ARC Prize 2026 - ARC-AGI-2". Final submissions close Nov 2, 2026; about 4 daily submission slots remain. Our best public score is 46.39 (Oct 27 entry). We want to know if we are missing obvious levers in how the submission is configured: serving, sampling, scheduling, memory, client harness, time budget. Do a comprehensive, skeptical review.

## Competition constraints
- Kaggle notebook on 4x NVIDIA L4 (24 GB each; host RAM is that of a g2-standard-48, ~192 GB), no internet, 12-hour limit.
- Hidden test set ~240 tasks (~344 test outputs); 2 attempts per output (attempt_1 / attempt_2); score = share of outputs correct.
- Public evaluation set: 120 tasks / 172 outputs.

## The current entry (46.39), as far as we can see it
The exact notebook is private. What we have:
- `materials/r64_bundle/r64_overlay_build_run.log`: a run of the same serving bundle; it records the vLLM 0.30 server command (search for "server_start"). Model: Qwen3.8-Flash-Next (hybrid: Gated DeltaNet + attention, 512-expert MoE top-10), pruned to 256 experts per layer (`keep256_reap.json`), INT8 dense / W4 experts, Marlin MoE, per-layer embeddings (PLE) pinned in host RAM in FP8, INT4 KV, DP2 x TP2 + EP4, 32 seqs per engine (64 lanes), MTP-1 drafter, chunked prefill with max-num-batched-tokens 2048, `--no-enable-prefix-caching`, a forced reasoning end string, CUDA graphs FULL_DECODE_ONLY.
- `materials/r64_bundle/arc2_fnx_plugins_src/`: the team's vLLM plugins (KV block sizing, FP8 attention plugin, host embedding, quant).
- Client harness: `materials/r64_client_harness_direct_arm.py` with flags `materials/r64_client_flags.json` and prompt `materials/r64_prompt_template.txt`. One xhigh attempt per output with a 64k completion cap, chained multi-test prompts, a same-conversation second guess (16k) that fills attempt_2, a tail pass that resumes capped outputs, adaptive caps.
- The older public notebook of the same line (41.81 era) is `materials/son_s56k_notebook_41.81_line.ipynb`. It runs NVARC (a small fine-tuned model) for ~5 h first, then Flash-Next for ~6 h.
- `materials/fnx_boot_C26.py` is an earlier server launcher (for reference).
- `materials/SUBMISSION_LEDGER.md` lists every entry and its score; `materials/fn-throughput-kv.md`, `fn-tail-time.md`, `27b-serving-levers.md` are serving measurements from the team.

## Measured facts (from our box runs; treat as data)
- Sampling: the server uses the model's generation_config (temperature 1.0, top_k 20, top_p 0.95). The client does not set temperature. On 83 public-eval outputs today, temperature 0.6 scored 44 vs 35 for 1.0 (13 wins / 6 losses; second half still running).
- On Kaggle the 64 lanes fill the KV pool from about minute 40; later throughput drops and the tail of long outputs is starved; resumes re-prefill (no prefix caching).
- Prefix caching is off; a follow-up turn re-reads ~40k tokens of its own conversation. A caching on/off and host-KV-tier test is queued.
- Rolling-window context tests: keeping the last ~40k reasoning tokens visible matched full context; 12k lost about half the late solves.
- On stand-in models, verified program execution (the model writes transform(grid), the harness runs it on the demonstrations) clearly helps; Flash-Next cannot do follow-up code turns, so a turn-1 program variant is being tested.
- Asking for two answers in one request, self-check follow-ups and prompt checklists all hurt or did nothing.

## What to deliver (by Oct 29 09:00 US Central)
`REVIEW.md` in this folder:
1. A ranked list of levers we are missing or misconfiguring, each with: what to change (exact flag/setting), why (cite the file/line or measurement), expected effect on score or throughput with your confidence, risk, and the cheapest test that would confirm it before a submission.
2. Anything in the current configuration that looks wrong or inconsistent (e.g. settings that contradict each other, dead options, likely bugs).
3. A recommended configuration for the next submission, and what to leave alone.

Rules: read and reason only. Do not run GPU jobs, do not submit to Kaggle, do not post anywhere, do not spend money. You may read vLLM 0.30 source/docs online. Work only inside this folder. Be concrete; prefer a few well-supported findings over a long speculative list.
