# Final-month plan (2026-09-29 → 2026-11-02)

Agreed with the user on 2026-09-29, after reviewing the repository, submission
history and leaderboard.

## Position

- **Gold target: about 38–40% real.** The cutoff is roughly rank 14
  (10 + 0.2% of 2,249 teams), which is 33.89 on the public leaderboard on
  Sep 29. Much of the 33–37 cluster is NVARC-fork rerun luck.
- **NVARC is worth about 30 ± 2.** Near-identical reruns of the original 4B
  scored 32.36, 30.28, 29.44 and 29.44. The 93k continuation has never beaten
  the original. Tuning NVARC settings is chasing noise.
- **ARCsmith is the only source of +6–10 points, but it is too slow on L4.**
  - GH200, uncapped, public eval (task-macro, contaminated): 55.5/120.
  - Cost per task: median ~495k tokens and 2,066 s at c15.
  - L4x4 vs GH200: about 4.8x slower. Cold start takes 13–14 min.
  - Matched one-hour test: L4 got 1/40 outputs, GH200 got 7/40.
  - Full-120 on L4 at c16: 8 tasks returned; 96 tasks were never admitted.
- **Where ARCsmith's tokens go:**
  - The first `solver.py` write comes at a median of about 32 min.
  - 81% of output happens before any code exists.
  - Compaction takes about 28% of output. About half of file reads are
    repeats.
- **Already tried without success:** caps, half budgets, thinking off, 9B
  agent (0/15), RL (R56 checkpoint 4/50 vs base 9/50) and SFT/DPO.

## Decisions

1. **Stop the 27B direct-solve and TTT work; freeze DRM, T5Gemma, CodeT5 and
   harness RL.** 27B TTT cannot be deployed on L4x4 in 12h, and it overlaps
   with NVARC. Use the GH200 for ARCsmith work.
2. **Build a lean program-synthesis loop to replace the OpenCode agent as the
   first pass.**
   - Call vLLM directly: task grids plus "write `transform(grid)`", with
     thinking capped at about 6–8k tokens.
   - Run the code in a sandbox against the train pairs.
   - On failure, send back one short diff-feedback turn. Allow at most 2–3
     rounds, with no file tools and no compaction.
   - Take `n` = 4–8 samples per task over a shared prefix. Stop at the first
     program that passes every train pair.
   - Target: about 60–100k tokens per task, with a hard per-task limit.
     Unsolved tasks escalate to the ARCsmith agent if time remains.
3. **Choose the model by correct outputs per L4-hour:** Qwen3.8-27B vs
   Qwen3.6-35B-A3B (about 3B active) inside the lean loop.
4. **Stop starving NVARC.** Run 128/16/8 with the DFS perfpatch. The choice
   between the original Sorokin 4B and 93k is open: holdout30 cannot decide it,
   because the original was trained with those tasks. On the public
   leaderboard the two are within noise of each other. Measure a 2+2 GPU split: NVARC workers on 2 L4s, the
   ARCsmith server at TP2 on 2 L4s, both from t=0. Cache vLLM compile
   artifacts.
5. **Merge:** a program that passes every train pair supplies attempt 2
   wherever it differs from NVARC attempt 1. On holdout30, the 93k model's
   top-2 equals its top-1. Re-check this on another panel.
6. **Evaluation discipline:**
   - Use the label-free holdout30 panel, not the public 120.
   - Metric: paired points per GPU-hour, reported both per output and per task.
     The written rule is per output, but observed scores fit per task (see the
     results log).
   - Finals: one NVARC-only entry and one NVARC + lean ARCsmith entry.

## Schedule and gates

| Dates | Work | Gate |
|---|---|---|
| Sep 30 – Oct 6 | Build the lean loop. GH200 benchmark: lean loop vs current ARCsmith, and 27B vs 35B-A3B. | The lean loop must beat 18/43 per GH200-hour at c15 on the panel, or at least match it with ≥3x fewer tokens. |
| Oct 7 – 13 | L4 port, 2+2 split, cached startup. Visible Kaggle eval run, then first submission. | Visible run completes all tasks under the deadline. |
| Oct 14 – 26 | Tune the time split, merge rule and task order. 1–2 submissions per day. | Keep net-positive changes only. |
| Oct 27 – Nov 2 | Freeze. Deadline and fault tests. Select the two finals. | — |

If the lean loop fails the Oct 6 gate, fall back to the ARCsmith agent on the
2+2 split with per-task time limits (shortest-job-first, then escalation).

## Results log

- **2026-09-29, lean loop:** failed the gate on holdout30, scoring 1/50
  against ARCsmith's 9/50. See `docs/experiments/lean_arcsmith_20260929.md`.
  The ARCsmith agent is complementary to NVARC93k: the union is 14/50 against
  6/50 alone. New direction: fit the agent on L4 (try the faster 35B-A3B model
  in the agent, time-box tasks, route by NVARC confidence) rather than replace
  it.
- **2026-09-29, metric (unresolved):** the written rule is per output. Every
  observed public score is a multiple of 1/720, which fits per-task scoring
  over 120 tasks. Report both metrics until this is resolved.
- **2026-09-30, NVARC settings:** the leaderboard is flat around 30 across
  93k at 32, 64 and 128 fine-tuning items (28.6–30.3), NVARC+DRM (28.2–30.1)
  and original 4B at 128 (29.4–32.4). Holdout30 gains from 128 items (6→11/50)
  do not carry over to the leaderboard. Setting tweaks are exhausted as a lever.
  The perfpatch is a no-op, since the vocabulary has 16 tokens.
- **2026-09-30, 27B direction (user decision):** restarted Qwen3.8-27B
  NVARC-style continued training as 25k-step segments from the pre5000
  adapter, with a TTT10/AIRV10 holdout30 check after each segment.
  - Driver: GH200
    `/home/ubuntu/arc2026-staged/qwen38-27b-segments-20260930/driver.sh`.
  - Curve: `CURVE.log` in the same directory. Create `STOP` there to halt.
  - Baselines: pre5000 scores 0 (TTT10) or 0.5 (TTT128) out of 30 tasks. The
    base 27B direct with reasoning scores 3/50 outputs.
  - Decision gate around day 3–4, at about 55–80k cumulative steps.
- **Next candidate after that:** RL (user suggestion). Scope to be decided.
- **2026-10-02 resubmission draw:** the 30.14 version (Qwen93k + DRM W1280 Safe Ensemble 4/2 grp3
  cleanup, resubmitted as a fork, Version 1) scored **28.19** on a fresh hidden rerun; runtime between
  11 h 46 min and 12 h 01 min (watcher at 15-min resolution). Confirms the ±2 rerun noise of the pipeline.
- **2026-10-02 direct-fallback submission:** `nvarc-direct-prompt-fallback` Version 2 (NVARC v13 primary +
  direct-prompt fill of plan-empty slots) scored **28.47**; hidden run complete in under 10 h (first poll at
  T+10 h already COMPLETE), versus ~12 h for the v13-style runs. Inside NVARC's rerun band; the early finish
  suggests the direct phase ended early (error -> primary restored, or few holes). Visible canary (24k cap,
  3-task panel) to be run after the Fri 7 pm quota reset to inspect the phase receipts.
- **2026-10-02 27B segment evals moved local (user decision):** the GH200's `eval_segment.sh` failed its own
  preconditions (stale `submission.json` in the eval source root; path-string comparison of the holdout file;
  both fixed in place with a backup), and segment 2 had already started. Rather than pause training, the light
  eval (TTT10/AIRV10, holdout30) is reproduced on the local 3090 in 4-bit: stock `Qwen/Qwen3.8-27B` from HF
  (root NVMe, allowed as of today), the same `export_numericchars_causal_lm.py` (byte-identical to the GH200
  copy; args max length 8192 / generation 1024), the GH200 source snapshot + its unsloth 2026.9.12 overlay on
  PYTHONPATH (transformers 5.5.0 and bitsandbytes 0.48.1 already match), `NUMERICCHARS_LOAD_IN_4BIT=true`,
  no causal_conv1d. Launcher `/media/jcole75/8T/arc2026-models/qwen38/local_eval_27b.sh`; auto-driver
  `run_local_evals_when_ready.sh` runs seg1 then the pre5000 baseline under the same local protocol, so the
  gate compares like with like. Runs land in `/home/jcole75/models/runs/`.
- **2026-10-02 18:50 CDT, segment 2 stopped (user decision)** at ~5.6k/25k steps: the segment recipe runs
  micro-batch 1 x GA 4 (~2.2k tok/s on the GH200), so continuing was judged a waste before fixing batching.
  Segment-1 eval (TTT10/AIRV10, holdout30) relaunched on the GH200 with the fixed `eval_segment.sh`.
  Staged for after the eval: `train_segment_mb4.sh` (micro-batch 4, GA 1, same effective batch) and
  `driver_from_seg2_mb4.sh` (restarts from the segment-1 adapter; run names `*_mb4_20261002`), pending a
  2-step canary to confirm memory and measure the speedup. Aborted run kept as
  `qwen38_nc_nvarc_v2_seg2_25k_20260930_aborted_*`.
- **2026-10-02 19:45 CDT, local export verified:** `Qwen/Qwen3.8-27B` (18 shards, sizes verified) exported
  locally with the same script/arguments; 16 of 18 shards byte-identical to the GH200 export, the other two
  are `embed_tokens` and `lm_head` (one `<unk>` seed row differs: 248044 vs 248046), which the adapter
  overwrites (`modules_to_save = [embed_tokens, lm_head]`). Tokenizer encodes/decodes identically; the local
  config's `mtp_num_hidden_layers` key was removed for parity. Local adapter copies had their
  `base_model_name_or_path` pointed at the local export (originals kept as `.gh200_orig`). Local 4-bit
  segment-1 eval running on the 3090 (Unsloth fast mode, adapter reused, ~15 GB).
- **2026-10-02 20:10 CDT, local 3090 eval crashed the machine:** NVIDIA Xid 154 (GPU recovery: node
  reboot required) during the 4-bit load/TTT with the FLA torch-fallback kernels; machine rebooted. The local
  4-bit eval is parked (not relaunched) until the cause is understood (candidates: fallback kernels without
  `causal_conv1d`/`fla` fast path, driver/VRAM fault). The GH200 bf16 eval of segment 1 continues.
- **2026-10-02 22:10 CDT, 27B segment-1 eval (GH200, bf16, TTT10/AIRV10, holdout30): 0/50 top-1, 0/50 top-2**
  (pre5000: 0/30). All 100 attempts valid grids, 43/50 right shape, best-view pixel accuracy 0.92–0.97: format
  and structure learned, no exact solves after 120k examples at LoRA r16, batch 4. Decision-tree branch
  "R ≤ 1/30": the continuation line is parked; a micro-batch-4 speed test runs to inform whether a faster
  recipe (mb4, r64, ~1M examples) is worth the GH200 for the remaining weeks; GH200 otherwise goes to
  fallback research. Run: `qwen38_nc_nvarc_v2_seg1_25k_20260930_ttt10_airv10_h30/score.log`.
- **Direct-fallback handoff failure found (canary v3):** `inline source mismatch: scripts/arcprize_system_prompt.txt`
  — Kaggle's executor appends a newline to a cell whose text lacks one, so the bundled prompt file's checksum
  failed, `unpack_embedded_bundle` raised, the primary was restored, and the hidden run of v2 ended early.
  Builder now newline-terminates bundled files; v4 pushed 22:05 CDT for a fresh canary.
- **2026-10-02 22:40 CDT, micro-batch-4 speed test (60 steps, GH200):** 1,486 tok/s, 0.49 examples/s at
  micro-batch 4 / GA 1, versus ~1,400–2,200 tok/s at micro-batch 1 / GA 4 (pre5000: 2,243 tok/s). Padded
  micro-batching of variable-length sequences gives no gain; a real speedup needs packing/kernel work.
  Combined with 0/50 after 120k examples, the 27B NVARC-style continuation is parked; GH200 time goes to
  fallback research and NVARC-side trade-offs unless new evidence appears.
- **2026-10-03 01:48 CDT, local 4-bit segment-1 eval (3090, 280 W cap):** completed, 30 tasks in 18,298 s,
  **0/30 top-1 and top-2**, matching the GH200 bf16 protocol; no GPU drop-off at the cap (telemetry in
  `/media/jcole75/8T/arc2026-cache/gpu_watch/gpu_watch.log`). The local eval route works
  (`/media/jcole75/8T/arc2026-models/qwen38/local_eval_27b.sh`); the pre5000 follow-up failed at launch (rc=1).

- 2026-10-03 06:52 CDT: local 4-bit eval of the pre5000 adapter (RTX 3090, 280 W cap, TTT10/AIRV10,
  holdout30) finished cleanly in ~7.5 h: **0/30 top-1, 0/30 top-2**, matching the GH200 pre5000 and
  segment-1 (0/50) results. The local route reproduces the GH200 protocol; the 27B NVARC-style continuation
  stays parked at zero. No further 3090 crash under the 280 W cap.
