# ARC-AGI-2 Improvement Log

Every variant attempted against the local 120-task public-eval gate.
Mirrors `IMPROVEMENT_LOG.md` at the repo root for Orbit Wars.

Format per entry:
- **Agent**: file under `arc2/seeds/` or `arc2/configs/`
- **Hypothesis**: written **before** the result, why we expect it to help
- **What**: concrete code/config change vs the parent
- **Result**: mean accuracy + 95% CI on local eval (n=120 unless noted)
- **Verdict**: ✅ WIN / ❌ LOSS / ⚖️ PARITY / 🟡 AMBIGUOUS

CI rule of thumb at p≈0.25 (NVARC baseline level): n=120 → ±~7 pp.
For tighter CI run training-split sweeps (n=1000 → ±~3 pp).

---

## 2026-04-26 — `seeds/identity.py`
- **Hypothesis**: Establishes a floor — predict input unchanged.
- **What**: Returns `[[test_input, test_input], ...]`.
- **Result**: 0/167 = 0.0% on public eval (n=120 tasks).
- **Verdict**: ⚖️ PARITY (with the floor — sanity check passed; harness end-to-end works).

## 2026-04-26 — `seeds/constant_zero.py`
- **Hypothesis**: Second floor — should also be 0%; catches harness regressions.
- **What**: Returns all-zero grid same shape as input.
- **Result**: pending — run `python3 -m arc2.local_eval --candidate arc2/seeds/constant_zero.py`.
- **Verdict**: pending.

## 2026-04-27 — DGX Spark (GB10) characterization
- **Hypothesis**: Blackwell GB10 (SM_121) + Unsloth + flash-attn 2.8.1 (aarch64 wheel)
  would be 0.4–0.5× of 4090 throughput per task, useful for parallel auto-research.
- **What**: Set up Spark 1 (`gx10-a108`) end-to-end — torch 2.10.0+cu128 aarch64,
  flash-attn 2.8.1 aarch64, unsloth 2026.4.8, NVARC checkpoint via Kaggle CLI,
  Python headers extracted from .deb (no sudo). Ran `local_starter --tasks 0934a4d8`.
- **Result**:
    - TTT 128 steps: **1549.7 s** (12.1 s/step) vs 4090's **130 s** (1.0 s/step) — **12× slower**.
    - Hit NVARC's hard `1200 s` per-task budget (`arc_solver.py:407`); zero inference outputs.
    - Soft warning at startup: PyTorch 2.10 max compute_cap=12.0; GB10 is **12.1 → fallback path**.
- **Verdict**: ❌ LOSS for the current NVARC config. Unsloth's Triton kernels not tuned
  for SM_121; falls back to slow PyTorch path. Sparks **not useful for the Apr-30
  seed submission** with this stack. P3 implication: need a vanilla-transformers
  path (no Unsloth) to use Sparks AND Strix Halo for parallel auto-research.

## 2026-04-26 — `runner/` (NVARC reproduction, P0)
- **Hypothesis**: NVARC's Qwen3-4B + per-task LoRA TTT (rank-256, 128 steps) ports
  cleanly from 4× L4 to 1× 4090 by (a) dropping `embed_tokens`/`lm_head` from LoRA
  targets — Unsloth tries to disk-offload them on 24 GB cards and the inference
  path then trips on CPU/CUDA mismatch — and (b) enabling gradient checkpointing.
- **What**:
    - Extracted notebook into `arc2/runner/{arc_loader,arc_solver,arc_decoder,starter}.py`
    - Patched paths to point at our local model + bundled eval JSONs
    - Added `local_starter.py` (single-GPU, no `mp.spawn`)
    - Patched `arc_solver.py`: `target_modules` minus embed/lm_head;
      `use_gradient_checkpointing="unsloth"`; `gradient_checkpointing=True`.
- **Result so far**:
    - Smoke 1 task (`0934a4d8`): TTT 128 steps in 130 s, decode 50 s → **0/1 (noise)**
    - **4 dev tasks (NVARC's own dev set, n=5 test inputs): 3/5 = 60.00%**
      via both `score_kgmon` and `score_full_probmul_3`. CI ±43 pp at n=5.
      Confirms voting agg + scoring all wired correctly.
    - Per-task wall ranged 192–654 s on dev set (avg 421 s). Full 120 projection: ~14 h serial.
    - Full 120 public eval: **launched 2026-04-26 ~22:10 PT** (PID 2189628,
      log `/tmp/arc2_run120.log`, outputs `arc2/data/_kaggle_inference_outputs/`).
- **Verdict**: 🟡 AMBIGUOUS — pipeline works end-to-end; awaiting full-eval number to declare
  the seed champion (target: ~24% to match NVARC's reported ARC-AGI-2 score).

## 2026-04-28 — `runner/` full-eval result and `runner_jc/` JC fork

### Earlier full run: vanilla NVARC fork (`arc2/runner/`)
- Full 120 public eval (launched Apr-26 22:10 PT) finished at 30421 s (~8.45 h on RTX 4090).
- 113/120 tasks completed (7 hit the 1200 s/task budget cap).
- `score_outputs` over 113 tasks: **51/157 inputs correct = 32.48 %**
  (51/167 ≈ 30.5 % if we count the timed-out 7 tasks as zero — the worst-case bound).
- Beats NVARC's reported 24.03 %; consistent with the 30-32 score plateau on
  the public Kaggle leaderboard.

### Kaggle leaderboard signal (Apr-28 snapshot of 506 teams)
- Top: nvbanana 39.44 (only team above 33.47).
- Multiple plateaus: 30.97 (33 teams), 29.72 (26), 30.14 (25), 30.56 (24), 31.39 (18),
  29.31 (17), 28.89 (13), 31.81 (11), 32.64 (8), 32.22 (3).
- Each plateau ≈ same notebook running on the same hidden test = identical exact score.
- Our local 32.48 % implies we'd land in the 32.64 / 32.22 / 31.81 cluster if submitted.

### `arc2/runner_jc/` — Jonathan Chan fork variant
- Forked `jonathanchan/arc26-2025-winning-solution-v1` (top-voted 150 votes).
- Diff vs vanilla NVARC: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True;
  `enable_flash_sdp(True)` + `enable_mem_efficient_sdp(True)` + math_sdp off;
  `attn_implementation="sdpa"` explicit; `optim="adamw_torch_fused"`;
  `half_precision_backend="cpu_amp"`; GradScaler no-op'd; `nll` in bf16 (vs fp32).
- Built via `arc2/runner_jc/build_solver.py` — extracts Jonathan's arc_solver.py and
  applies our 4090 patches (drop embed/lm_head from target_modules,
  use_gradient_checkpointing="unsloth", gradient_checkpointing=True, local model+output paths).
- **Smoke 1 task (0934a4d8)**: TTT 138.6 s for 128 steps, decode + score 58 s,
  total 196.6 s. **30 % faster per task than the vanilla `runner/` fork** (which was
  ~250-420 s/task on the same dev set). Memory: 17.6 GB train / 17.9 GB inference.
- **Full 120 launched 2026-04-28 ~13:42 PT** (PID 2141087, log `/tmp/jc_run120.log`,
  outputs `arc2/data/_kaggle_inference_outputs_jc/`). ETA 6.55 h.
- **Hypothesis**: Jonathan's tweaks should produce the same (or marginally better)
  accuracy as our vanilla — they're inference-side speed/stability tweaks, not
  algorithmic. If the score lands at the 32.64-cluster level, that confirms the
  wider plateau IS the NVARC-derivative score on this test.

### Kaggle JC submission status
- `sonphamorg/arc2026-jc-baseline` v1 ERROR (no GPU; `enable_gpu: false` from JC's
  metadata), v2 ERROR (no GPU even with `enable_gpu: true` + `--accelerator nvidiaTeslaT4`).
- Kaggle CLI's accelerator flag does NOT reliably pin GPU — must be set in the UI.
  User-step blocked until manual GPU swap on https://www.kaggle.com/code/sonphamorg/arc2026-jc-baseline

### `runner_jc/` full-eval result (2026-04-28 ~20:02 PT)
- **Wall: 5.96h** (21,449s) on RTX 4090 — 30% faster than vanilla `runner/`'s 8.45h.
- **Tasks completed: 113/120**, exact same coverage as vanilla runner.
- Both forks share 6 hard tasks where decode produces zero valid grids
  (`271d71e2`, `291dc1e1`, `4e34c42c`, `6e4f6532`, `6ffbe589`, `abc82100`).
  Each fork covers 1 unique task: JC has `136b0064`, vanilla has `5dbc8537`.
- **Scores (score_kgmon and score_full_probmul_3 give identical results here)**:
  - JC fork:      **46/158 = 29.11%**
  - Vanilla:      **51/157 = 32.48%**
  - On 112-task intersection: JC = 46 correct, vanilla = 51 → **JC is 5 correct fewer**.
- **Verdict**: ❌ LOSS for JC fork on accuracy. Speed gain doesn't recover correct
  answers. bf16 nll + sdpa attention + adamw_torch_fused costs ~3.37pp absolute.
- **Implication**: don't submit JC notebook as-is. **Hybrid path = JC's docker
  shell + vanilla runner's arc_solver.py** is the highest-EV next deploy.

## 2026-04-30 — Bench framework Day-1 batch

### `c00_baseline` — identity sanity ✅
- T0 (4 tasks, 27 min on 4090): 3/5 inputs correct = 60.00%
- Paired vs champion: Δ = +0.00pp (identity).
- **Verdict**: ⚖️ PARITY (expected — confirms framework reproduces champion exactly)

### `c01_more_augs` — augment(n=2 → n=3) ❌
- T1 launch crashed at task 142ca369 (3rd in T1) after ~5 min.
- Error: `torch.tensor(prefix_tokens, ...)` got variable-length sequences
  (`expected length 2788, got 2787`). Latent bug in NVARC's
  `inference_turbo_dfs` — augmented prompts tokenize to different lengths;
  `torch.tensor` requires rectangular.
- Bonus issue: NVARC's batching uses fixed offsets [0,2,4,6,8,10,12,14],
  assumes exactly 16 subkeys/test. With n=3 → 24 subkeys, the extra 8
  are silently dropped. So c01 wastes compute without realizing the
  hypothesis.
- **Verdict**: ❌ LOSS (not a clean test — bug + design flaw)
- **Fix path** (deferred): patch tokenizer to pad-to-max within a batch
  AND patch batching to enumerate all subkeys regardless of count.
  Make c01_v2 once that's fixed.

### Lessons
- Candidate patches that interact with arc_solver.py's batching/tokenization
  pipeline need more scrutiny than parameter sweeps.
- Pure-config candidates (LR, optim, n_epochs) are safe drop-ins.
- Patches touching aug count must also patch downstream batch-construction.

## 2026-04-30 — c06_seed_calib (noise floor on T1H) ⚠️ CRITICAL

**Result**: c06 (seed=11/13) scored 5/39 = 12.82% on T1H vs original champion (seed=42/2)
re-scored over the same 30-task subset = 6/39 = 15.38%. **Paired Δ = -2.56pp**.

**This is the noise floor measurement.** Pure RNG-seed changes (no algorithm
diff) produce ~±2.5pp paired Δ on the 30-task T1H subset. Therefore:

- Any candidate's paired Δ < 5pp on T1H is INSIDE the 2× noise band
- Any "improvement" claim < 5pp on T1H requires multi-seed validation OR T2 confirmation
- For Kaggle submission gate, T2 (n=157 inputs) should be the canonical signal

**Implications going forward**:
- T1H is useful for FAST FILTERING (detect catastrophic failures, sweep params)
  but not for confirming wins below ~5pp
- T2 promotion is required before crowning a champion or submitting
- A "+2pp gain" on T1H after a parameter tweak is most likely just stochastic
  drift, not a real improvement

**Verdict**: ⚖️ Calibration-only candidate (not a gain attempt). Output:
σ_noise(T1H) ≈ 2.5pp (single-pair point estimate).

## 2026-05-01 — c14 + c16 multi-seed SFT v1 results 🚨

**Both v1 (seed=42) and v1_seed43 (seed=43) trained on the same 41k pool
(re-arc + arc-agi + concept), benched on T1H paired vs champion.**

| Candidate | Seed | Paired (n=39) | Paired Δ |
|---|---|---|---|
| c14 | 42 | 6 / 6 | **+0.00pp** |
| c16 | 43 | 4 / 6 | **-5.13pp** |
| c06 | (just eval seed) | 5 / 6 | **-2.56pp** |

**Critical finding**: SFT TRAINING variance dominates eval-only variance.
Single SFT run on T1H is NOT a reliable measurement — same recipe with
different seeds gave 5.13pp spread.

**Updated noise model**:
- σ_noise from eval-side seed alone (c06): 2.56pp
- σ_noise from SFT training + eval seed combined (c14 vs c16): ~3-5pp
- Real signal threshold: **≥6-10pp** paired Δ for non-deterministic recipes

**Verdict**: ❌ SFT v1 is at best parity (mean across seeds ≈ -2.5pp), not
an improvement. The c14 +0.00 result was lucky-end-of-distribution.
Without multi-seed validation we would have falsely concluded "neutral
no harm".

**Implications**:
- v2 must clear ≥+6-10pp paired Δ to be a real win
- Multi-seed must be STANDARD for any SFT candidate, not optional
- Single-run "wins" below 6pp are not actionable

## 2026-05-01 — c17: SFT v2 with novel data (synth + handcraft) ❌ MAJOR REGRESSION

**Result**: c17 paired Δ = **-7.89pp** on T1H (n=38). WORSE than v1 (-2.5pp avg).

| Candidate | Data | T1H paired Δ |
|---|---|---|
| c14 (v1, seed=42) | NVARC's data (RE-ARC + ARC-AGI + concept) | +0.00pp |
| c16 (v1, seed=43) | same | -5.13pp |
| **c17 (v2)** | **same + 8k synth + handcraft + concept ×8 upsampled** | **-7.89pp** |

**Diagnosis**: NVARC's checkpoint is so saturated that ANY further SFT damages
it. The new data didn't help — it accelerated regression. v2 trained 600 steps
(2× v1's 300), 2× the training → 2× the damage.

**Verdict**: ❌ MAJOR LOSS. The "fine-tune on top of NVARC's base with new data"
pathway is dead. Three independent measurements all confirm.

**Strategic pivot required**:
1. ❌ Tier 2 (better SFT pipeline on top of NVARC's base): proven to regress, abandoned
2. ✅ Tier 1 inference-side improvements (PoE re-scoring, 4B+2B ensemble, multi-temp decode, self-verification) — these DO NOT touch the base, no regression risk
3. ✅ Train a NEW base from scratch on combined pool (multi-week H100 work)
4. ✅ TTT improvements (c03/c05 — longer TTT, higher LR) — orthogonal to base, never run

**Most-likely next bet**: Tier 1 inference improvements (#2). They're cheaper
than from-scratch SFT, work with the existing 32.48 % champion base, and have
a clean theoretical story (more votes → better signal).

**Key lesson**: validate carefully discipline saved us. Without c14/c16/c17
multi-seed + multi-recipe measurements, we'd have been training v3, v4, v5
on the same dead path.

## 2026-05-01 — algorithmic check: score_kgmon vs score_full_probmul_3

Re-scored champion's existing outputs with both algorithms. Result:
- score_kgmon: 51/157 = 32.48 %
- score_full_probmul_3: 51/157 = 32.48 %

**Both algos identical on existing data** → PoE-style aggregation is
already producing the same result as kgmon on our outputs.

**Critical realization**: NVARC's pipeline is ALREADY using 16-aug scoring
(I was wrong about 8 augs — `aug_queries[4:]` takes 12 items, total = 16).
The `score_full_probmul_3` algorithm IS the geometric-mean-across-augs PoE.

So `c20_poe` as a "swap the scoring algo" candidate is moot — we already
have PoE. ArcChitects' 71.6% advantage over our 32.48% must come from
elsewhere: their BASE MODEL, augmented training data composition, or
DFS sampling threshold (their default is 9 % vs NVARC's `-log(0.2)` = ~16 %).

**Real next levers** (revised):
1. 4B + 2B ensemble (NVARC ships both; we only load 4B)
2. DFS max_score threshold sweep (currently fixed at -log(0.2))
3. TTT improvements (c03 longer steps, c05 higher LR — never run)
4. Self-verification re-rank
5. (Last resort) train new base from scratch

## 2026-10-03 — first leaderboard submission: public 33.89 notebook plus scheduling additions

Notebook `markbarney/arc2-public3389-plus` version 3, built by `arc2/kaggle_kernel_public3389/build_plus.py`
from mikelou1's "ARC AGI2 LB33.89 Minimal Perfpatch". Submitted 2026-10-03 14:13 UTC (submission 56799829).

Additions: fair-share time budget per task, smallest tasks first, equal-length decode batches up to 8 wide,
a second decode pass when the budget allows, per-task crash guard, input fallback for blank attempts,
input-path discovery (API-pushed notebooks mount the competition at /kaggle/input/arc-prize-2026-arc-agi-2,
not /kaggle/input/competitions/...; version 2 died on that).

Commit run, same four evaluation puzzles as the public notebook's log:
- No task failed; peak inference memory 19.2 GB on a 24 GB L4 (baseline peak 17.1 GB).
- First pass of decoding finished well inside the old 1200 s cap on the slow two-test puzzle (899 s including
  training); the baseline ran out of time on that puzzle. All decode batches finished on all four.
- Correct: 2.5 of 4 by the submitted ranking (baseline log: 3 of 4), 3 of 4 by the other ranking. Four puzzles
  cannot separate these; the board score is the read.

Queue note: Kaggle's L4x4 machines are rationed (scoring runs first). Version 1 waited 6 h and never ran,
version 2 waited 4 h, version 3 about 2.5 h.

## 2026-10-06 — scores of the first two entries, and what they mean

- Version 3 (all additions): 30.97. Version 4 (same, second decode pass removed): 27.78. Removing the pass did
  not recover the base, so the pass was NOT the cause; the commit message of 4-Oct that suspected it is wrong.
- Public leaderboard history (arc3.huikang.dev/leaderboard/?comp=arc2, read 6-Oct) shows teams re-running this
  same NVARC-family notebook land anywhere from about 28 to 34 (e.g. one team 34.03 33.61 32.22 29.31 28.47
  28.06). The 33.89 is a lucky draw of a stochastic pipeline; our 30.97 and 27.78 are ordinary draws. Single
  submissions cannot see a change smaller than about three points.
- A public write-up by a team that did the same scheduling work (discussion 729743) reports: largest-first and
  other speedups freed time, but spending it (longer training, a second decoding round, other selection rules)
  did not move the board; their conclusion is that only a better model (more synthetic data, further training)
  moves it.
- 6-Oct: version 3 resubmitted unchanged (submission 56887141) as a second draw of the same pipeline.
- Direction from here: stop tuning this notebook. See docs/2026-10-06-arc2-direction.md.

## 6-Oct night — audit of the 27B entry before its first submission
Two faults that would have made it unscoreable (CPU machine image; wrong answer shape), plus greedy
decoding, no crash recovery and a commit run that tested nothing. All fixed; the commit run is now a
short real check that blocks submission on any failure. Details: docs/2026-10-06-arc2-direction.md.

## 2026-10-07 — research loop: X2-untrained-27b-train10
- Hypothesis: the code-agent harness (untrained 27B, 3 checker rounds) solves at least 2 of 10 ARC-AGI-2 training puzzles, so it is sound.
- Numbers: 6 of 10 solved; 6 accepted, all 6 correct; 2 puzzles timed out at 7200 s with zero tokens; about 4900 s per test input on average.
- Verdict: passes (bar was 2). The harness works and acceptance by the checker was right every time on this sample.
- Caveats: training puzzles are easier than evaluation ones; the two zero-token timeouts look like a stall at start-up, not the model. Next: X4 on evaluation puzzles.


## 2026-10-08 — Qwen reliability repair; GPU validation pending

Hypothesis: the saved check accepted zero parsed model answers, and unbounded request
lifetimes plus non-atomic writes could lose useful work. These are verified defects;
Kaggle's generic system errors do not establish which defect caused either scored failure.

Changes in `kaggle_kernel_q38/`: create a valid submission before installation; run the
GPU pipeline in a supervised process group with an external deadline; save each result
atomically; isolate per-task exceptions; strictly validate grid sizes and colours; parse
explicit false rerun flags correctly. Keep xhigh reasoning, with an explicit 65536-token
completion limit and four concurrent requests. The commit check now requires a correct
held-out transformation and at least one parsed public-task answer using those settings.
The inherited server restart watchdog is removed: the process boundary preserves answers
and records failure instead of leaving unbounded restart/request threads running.

Validation: 11 CPU tests pass, including injected crash, hang/descendant cleanup, interrupted
write, per-task failure, zero-answer rejection, and output validation across all 120 public
evaluation tasks and 240 placeholder test tasks. Six daily submission gate tests also pass.
No new GPU inference or score claim: weekly GPU quota is exhausted until 2026-10-10 00:00 UTC.
The smaller concurrency/token budget may affect solving strength and throughput; it needs
GPU measurement before promotion. This is operational repair, not evidence of improved accuracy.

Daily automation in `/Users/macmini/arc2-autosubmit/` now blocks Qwen v3, requires evidence
for exact notebook versions, checks the latest tagged submission before repeating, and
stops blind CLI retries. It selects NVARC v4, which previously completed submission 56821936.
The existing Flash-Next promotion path also uses the version gate. Previous automation files
are backed up in `backup-2026-10-08-reliability/`. This restores a previously completed entry;
it does not establish that NVARC is now immune to platform or runtime failures.

Recovery submission **56966380** accepted by Kaggle at 2026-10-08 18:20 UTC,
status PENDING. The updated daily gate correctly blocks another copy while it is pending.
The repaired Qwen notebook has not been uploaded or GPU-validated.

## 2026-10-10 06:25 EDT — Jethro ARC-2 vLLM container stopped (not removed) by the CASMI26 coordinator

The vote run on `bubba-arc2-qwen27b` ended ~02:41 EDT (vLLM idle, no clients, nothing scheduled against port 8011).
It held Jethro's card and blocked the CASMI26 reranker fold trainings, so it was stopped with `docker stop`.
To bring it back exactly as it was: on Jethro (son@100.106.31.61) run `docker start bubba-arc2-qwen27b`.
Details: `datacomps/casmi26/docs/2026-10-10-6am-coordinator-report.md` §3.

## 2026-10-11 — long-think result, server stop, and the free NVARC + Qwen overlap check (Boss go 21:50 UTC)

- Long-think run on Jethro (27B 4-bit, no thinking cap, one sample per puzzle, 24 h) finished at 19:08 UTC: 96 of 120
  practice puzzles reached, 22.83/120 = **19.0%**. Answers that finished thinking on their own were right 30% of the
  time; right ones needed a median of about 61k thinking tokens against about 89k for wrong ones.
- Idle container `bubba-arc2-qwen27b` stopped on Jethro at 21:50 UTC (to undo, run `docker start bubba-arc2-qwen27b`).
  CASMI26 fold f0_s2 started on the card at 21:52.
- **Free check** (offline, our own outputs; script and data in the session scratchpad): the 2025 and 2026 practice sets
  share 114 identical puzzles. April NVARC (32.2%) against Qwen long-think on the 88 identical puzzles Qwen reached:
  NVARC 28.67 pts, Qwen 22.83, union 40.83 (**+12.2 over NVARC**); NVARC-only 18, Qwen-only 13, both 13. Qwen's right
  grids were absent from NVARC's own candidates in 14 of 15 outputs. NVARC's per-puzzle verdict is steady across runs
  (47 of 48 agree, April 4090 against Jethro).
- **Merge replay** (attempt 1 = NVARC top; attempt 2 = Qwen's self-finished answer where NVARC is blank or its top
  answer has under 30% of its samples; that threshold was fixed in advance from the separation check, where NVARC is
  right only 18% of the time below it): +1.7 to +2.8 points at today's speed in the time NVARC leaves, about +3 at 2x,
  +5.5 to +6 at 4x, with a ceiling near +7. The "blank only" rule needs no tuning and gives +1.1. A 0.5 threshold fit
  on the same data reaches +9.5; it is not counted on.
- The Kaggle 27B notebook already runs an 8-bit attention cache (Triton backend), and it caps concurrency at four
  requests. Jethro's server logs give about 38.7 KB of pool per token. 4-bit weights (public GPTQ, 19.4 GB against
  31 GB) would add about 300k tokens of pool on four L4s, about twice the answers in flight.
- NVARC submit-to-score times from the public monitor: v3 at most 11 h 54 m, v4 at most 10 h 23 m. The second decode
  pass costs about 1.5 h and buys nothing, so that time can go to Qwen.
- Verdict: **go** on the hybrid, with the speed work built in. Ideas ranked in `docs/2026-10-11-arc2-status-and-plan.md` §7.

## 2026-10-12 — speed first, Jethro for accuracy, bigger speed budget (the Boss, 01:00-01:40 UTC)
- **Built, not pushed:**
  - `arc2/synth`: the program-writing solver. Six test groups pass, and on the real 27B it verified two easy
    puzzles in round 1.
  - `arc2/kaggle_kernel_hybrid2`: the NVARC + Qwen time-safe notebook. Five of five fake end-to-end tests pass,
    and so does the full notebook simulation.
- **Program synthesis parked** on the Boss's call: speed is the priority.
- **Speed budget.** The markbarney reserve went from 24 h to 14 h (14.1 h spendable), and Bubba's Kaggle speed loop
  stays on markbarney only.
- **Jethro.** Bubba's helper's speed sweep there was stopped; Jethro now does accuracy checks of lossy speed tricks.
- **Long-think data (Jethro, 4-bit 27B).** Two-thirds of natural answers ran past 65k tokens. By length, natural
  answers were right 57% of the time under 40k, 39% at 40-66k, 33% at 66-90k and 8% at 90-131k. Hence a 90k cap.
- Plan: doc section 10.

## 2026-10-12 (02:00-03:30 UTC) — the 4-bit options, measured for real (doc section 11)
- **Kaggle's vLLM is the stock 0.19.0 wheel**, checked by its hash. It has no 4-bit KV cache.
  - `int4_per_token_head` exists in vLLM 0.26 and later: Triton backend, any GPU. Its code is byte-identical in 0.26,
    0.31 and Jethro's build.
  - Kaggle refuses internet on 4xL4 for this competition, so vLLM 0.31.0 comes from an offline wheelhouse built by a
    no-GPU notebook (markbarney/arc2-vllm031-wheelhouse: 199 wheels, 3.9 GB, offline resolve OK).
- **Bench4 running on Kaggle (03:10 UTC; markbarney/arc2-tps-bench4).** All on vLLM 0.31, at 16 and 32 lanes, about 20k
  context:
  - FP8 with fp8 KV;
  - int4 KV;
  - GPTQ W4A16 with int4 KV.
- **Bench5 (DFlash2 drafter against MTP) is built and held** until bench4's numbers are read.
- **Accuracy on Jethro.** A 24-puzzle trace corpus is generating (90k cap, token-exact), and the drift screen is armed
  behind it, with Son's metrics and a gate written in advance. The long-think notebook builder
  (`arc2/kaggle_kernel_longthink`) is built and tested.
- **The Boss: ARC first, Bubba stands down.** The knee and molecule automations are off, the molecule queue on Jethro
  is killed, and Bubba's speed loop is disabled. Kaggle speed runs are Dr. Opus's.

## 2026-10-12 (05:00-16:30 UTC) — DFlash2 is the shippable gain; communication is the wall; Friday's runs built
- **Measured on Kaggle 4xL4, vLLM 0.31, 16k depth (ledger in bubba-workspace docs/arc2-tps-autoresearch):**
  - MTP6 + FP8 (bench5): 283 tok/s at 8 lanes, 381 at 16. Each added lane costs about 7-8 ms a step, so lanes alone
    level off near 550 tok/s.
  - GPTQ W4A16 weights (bench7): +6-7%. Dropped on speed; drift BORDERLINE (~0.06, as for NVFP4).
  - **DFlash2 (z-lab block drafter, k=7), lossless:** 379 / 474 on W4A16 (bench8), **334 / 471 on the official FP8
    weights (bench9) = +18% / +24% over MTP6. The shippable setting.**
  - int4 KV: drift PASS (0.036) but 15% slower a step; not wanted.
- **Profile (bench8, 16 lanes, ~155 ms of kernels a step):** NCCL all-reduce 62 ms, Marlin 26, GDN 19, attention 18,
  logits all-gather 11, lm_head 6. Communication is about half. No NCCL setting tried helped (PHB, ~4.4 GB/s).
  (Correction 15:50 UTC: an earlier "gathers 21 ms" counted vllm::all_gather's own CUDA time on top of the NCCL
  kernel it launches.)
- **Posted to Son in #arc-2 (15:45 UTC, the Boss's go):** results, a correction of the shared account's 05:27
  "23 lanes" answer, and a question whether arc3-speed has a quantized all-reduce or sharded-sampling path.
- **Found in vLLM 0.31's source:**
  - `--enable-batch-sharded-sampling` already exists (V2 runner, which DFlash2 uses; Qwen3.5 implements
    compute_logits_local): an all-to-all of the logits replaces the full-vocab all-gather. Expected about 8 ms of
    ~155 at 16 lanes. No patch needed.
  - **Memory at depth caps DFlash2, not the step.** The model's config keeps the GDN state in fp32, and each lane
    holds 1 + k = 8 copies: about 0.3 GiB a card, the size of ~37k attention tokens. DFlash2's pool is 8.61 GiB a
    card against MTP6's 10.69, so at ~45k average depth it fits about 13 lanes against MTP6's ~17. vLLM's own log
    says 9.53 GiB would "fully utilize" the card.
  - Adaptive verification is dspark-only. RecoverSSM (one GDN state page plus replay records in place of 1 + k
    copies, ~1.6x the lanes at depth) is coming to Qwen GDN upstream in vLLM PR #58863 (open, against main, not 0.31):
    watch for the release that carries it. The DFlash2 drafter's KV is already fp8 and sliding-window (2048), so it
    costs little.
- **Built and held for the Fri 16-Oct 20:00 EDT quota refresh (nothing pushed):**
  - bench10 (`b10-v031-sharded`): NCCL sweep (copy-engine shared memory, channels, two card pairs for TP2 x DP2),
    then at 16 lanes A = bench9, S = + sharded sampling, W = A on INT8 W8A8 weights, M = S + a 9.2 GiB explicit pool
    with 16 seqs. Cap 90 min. W measures the step only; its pool matches A's, so it cannot show lanes at depth.
  - Full-pipeline evalbench notebooks: `lt-v031-dflash-fp8` (12 lanes, bench9's proven flags) and
    `lt-v031-dflash-fp8-tuned` (14 lanes, sharded sampling, 9.2 GiB pool; used only if bench10's S and M pass).
    Each five-minute window now records preemptions, drafter acceptance, waiting lanes and prefill load.
- **Son's "wawa" ask (16:00 UTC): INT8 weights with INT8 activations (W8A8).** RukaRat's imatrix INT8 W8A8 build
  (every large linear layer, GDN projections included, 31.2 GB) is downloading to Jethro for the drift screen
  (queued, gate as before), and is being staged on Kaggle by two CPU notebooks (20 GiB output limit). bench10 gained
  config W (A on these weights) for the speed side on Friday.
- **Verdict:** 🟡 DFlash2 + FP8 is the best lossless setting at 16k; its real-depth number is Friday's run.

## 2026-10-12 (17:00-18:15 UTC) — wawa drift, scoring is free, tests moved up
- **Wawa (RukaRat INT8 W8A8) drift on Jethro: 0.078, top-1 95.55%, logprob -0.018 -> BORDERLINE**, the largest of
  anything tried, flat across depth. It ran on Triton INT8 because GB10 (sm_121) has no CUTLASS INT8.
- **Scoring reruns don't bill the weekly GPU quota** (six 4xL4 ARC-2 entries scored in one 30 h week; the quota stayed
  flat during knee scoring). Tracker reserves cut to the version run (markbarney 2 h, sonphamorg 6 h), freeing
  ~12 h; the tracker's stale page is fixed (Railway token).
- **Pushed 17:58-17:59 UTC:** markbarney/arc2-tps-bench10 (A/S/W/M at 16 lanes + the NCCL sweep) and
  markbarney/arc2-longthink (real-depth dress rehearsal, DFlash2 + FP8, 12 lanes, 75-min evalbench).
- **Built:** `--admit-kv` (Son's pass plan: new tries start only below a KV-use fraction; tested on the fake server) and
  the sweep notebooks (int4 KV 16 lanes; W4A16 + int4 KV 20 lanes; the same at 22 with admission at 0.85).
- **Verdict:** 🟡 pending bench10, the rehearsal, and the josephayanda W4A16 drift screen on Jethro.

## 2026-10-12 (18:15 UTC) to 2026-10-13 (12:00 UTC) — real-depth reads, int4 + DFlash2 blocker, program-writing test
- **Dress rehearsal (DFlash2 + FP8 + fp8 KV, 12 lanes): ~235 tok/s mean, ~220 at depth.** It misses v3's 260 (MTP6,
  16 lanes). It's ~13% faster a lane but fields only 12 lanes, and acceptance falls from 3.8 to 3.3 with depth. Not
  submitted.
- **int4 KV cannot run with DFlash2** (vLLM 0.31 asserts "INT4_PER_TOKEN_HEAD only supports causal attention"; the
  drafter is non-causal within its block). The int4 fallback died at start, and the W4A16 + int4 22-lane notebook
  was not pushed. josephayanda W4A16 drift: 0.066, BORDERLINE.
- **MTP6 + Son's stagger (vLLM 0.31, up to 20 lanes, admission at 0.85): equal to v3 depth band by depth band, and
  worse at the deepest stretch** (kv 0.99, preemptions). Not submitted (the Boss: submit only if faster). Step time
  binds at depth: more lanes and the newer vLLM add nothing.
- **bench10 hung from the first second** and ran 2 h 15 min before it was cancelled (the Boss: never waste GPU hours
  like that). New rule: check every run's live log within 15 min and arm an overtime alarm.
- **Vocab census:** the 12 xhigh traces use 5,396 of 248,320 output ids. Next speed lever: an MTP-head-only vocab
  trim (lossless).
- **Program-writing test (arc2/synth, Jethro, 45 hard-but-solvable practice puzzles):** solved 7, 2 of them new
  against Qwen direct (union 14/45). Verified precision 6/8. A verified solve takes a median of ~33k tokens; a
  failure burns the 60k cap. runner.py gained --request-timeout/--retries after the first launch timed out.
- **Verdict:** 🟡 Speed tuning has plateaued at depth. The next bets are per-step cost (vocab trim, all-reduce) and the
  hybrid's budget: a ~30k program pass, then direct thinking.

## 2026-10-15 — symbolic guards on NVARC selection (Claude Opus 5.5 Medium, for Bubba)
- **Hypothesis**: Kajetan Schweighofer's guards (transductARC) lift NVARC's top-2 by removing candidates that break
  demo-wide regularities (~+1% for him on ARC-AGI-1). NVARC already does augmented likelihood rescoring.
- **What**: arc2/replay/nvarc_guard_replay.py on saved pools (April 4090, 113 tasks; Jethro, 49 tasks, mostly the
  same puzzles). Guard set fixed on the training set: dropped-colour guard off (truth breaks it 5.0%; others <=1.9%).
- **Result**: April 38.67 -> 39.67, Jethro 11.83 -> 12.83: the same single puzzle, 28a6681f. No right answer
  demoted. Pool ceiling 44.67 on April; the 8 missed-but-present answers sit at ranks 3-11.
- **Verdict**: 🟡 near-free, near-lossless, too small to see on the board. Baked into arc2-public3389-guard.ipynb;
  not submitted on its own. Details: docs/2026-10-15-nvarc-guards-and-next-levers.md.

## 2026-10-16 — plan for the last seventeen days (Claude Fable 5.1 Low)
- Board: 680th of 2,939 at 30.97; bronze 31.81, silver 32.5. Hybrid v2 (14-Oct) scored 29.03, inside the rerun spread.
- Public evidence read 16-Oct: Qwen 3.8 27B alone reaches 36-40 on the board for one competitor (mikelou1, no NVARC,
  CV projected 60); plain Qwen 21.5-26.8 for two others; a public NVARC fine-tune (342k examples, 69 A100 h) moved
  nothing. Our own data: Qwen's right answers are absent from NVARC's pools, programs that pass the examples are right
  6 of 8, and coverage per hour is the bottleneck.
- Decision: Qwen-first notebook, judged by right answers per hour on the practice set under the real clock. Tonight's
  expiring hours run two dress rehearsals (program-first then direct on Ronen's account; direct-only control on
  Son's). Ronen's account is the rehearsal account for the rest of the contest; markbarney submits every two days;
  no fine-tuning before 2-Nov. Plan: `docs/2026-10-16-arc2-plan-for-son-and-ronens-hours.md`.

## 2026-10-16 (04:30-06:00 UTC) — the two dress rehearsals built and tested (Claude Fable 5.1 Medium)
- **Built:** the `qwen_only` plan in `kaggle_kernel_hybrid2/hybrid_driver.py` (program pass, then direct thinking,
  one vLLM 0.31 server, no NVARC) with a Scorer that marks every answer against the public solutions as it lands
  (`timeline.jsonl`; a snapshot every five minutes in the live log; per-phase right answers per hour, tokens per
  right answer, verified-program precision). `build_hybrid.py --rehearsal` turns the commit run into the measurement
  on all 120 public tasks; the first cell stops unless four GPUs are present. `build_longthink.py` scores
  evalbench samples as they land and keeps the watchdog up.
- **Rehearsal A, Ronen's account:** `scizical/arc2-qwen-rehearsal` — program pass (30k cap: 18k thinking then 6k a
  round, four rounds, one attempt) over all 120 smallest first until 3.5 h, then direct (90k cap, two samples,
  natural-first votes) until 5.9 h, hard stop 6.0 h; 16 lanes; same runtimes and wheelhouse as the 14-Oct hybrid.
- **Rehearsal B, the control (built for Son, not pushed):** `arc2-direct-control` from `build_longthink.py` — fp8
  weights, vLLM 0.19, fp8 KV, MTP 6, 16 lanes, 90k cap, up to two samples, 300-minute evalbench. Staged under
  markbarney on the SSD (`longthink/ctrl-direct-v019-mtp6-16`); it goes to `sonphamorg` only on Son's yes.
- **Tests:** `test_hybrid.py` 10/10 (rehearsal end to end, GPU guard, the old eight); `test_longthink.py` passes
  with the timeline checks. No GPU time spent.
- **04:54 UTC: rehearsal A pushed** (`scizical/arc2-qwen-rehearsal` v1). Live log via `kaggle kernels logs -f`: four L4s,
  NVARC runtime unpacked in 128 s, vLLM 0.31 installed in 4 min, server up by ~13 min; the program pass verified its
  first programs at 19, 25, 34 and 35 min (8k, 15k, 22k, 22k tokens; two of the four were the Jethro tune-set
  solves, 7b5033c1 included, which was WRONG on the test there despite verifying).
- **05:36 UTC: Son said yes to the control in #arc-2.** Bubba's Discord side read the same "Yes" as a go for an NVARC
  guard rerun with a submission on Son's account; corrected in the channel (does not fit 13.3 h, not in the plan,
  no entry from Son's account). **05:40 UTC: rehearsal B pushed** (`sonphamorg/arc2-direct-control` v1, built as
  `longthink/ctrl-direct-v019-mtp6-16-son`), RUNNING at 05:41.
- **05:41-05:45 UTC: Son's account overbooked.** Bubba's helper pushed `sonphamorg/arc2-public3389-guard` (a full NVARC
  run, ~20 h of quota) one minute after the control; the tracker showed 19.1 h left and 23.9 h held by the two live
  sessions, so neither could finish and the 6 h ARC-3 reserve would go too. The guard run cannot finish even alone.
  Asked Son in #arc-2 (05:43 UTC) to cancel the guard run from his browser; the API cancel needs a session id the
  API does not expose (403 on the kernel id), and the CLI has no cancel. Told Bubba's helper to stand down.
- **05:59-06:01 UTC: Son: "cancel, I still need quota to submit."** Bubba deleted both new notebooks on sonphamorg (the
  guard run and the control); his quota is back to 17.9 h with nothing held. **The direct-only control did not run.**
  Tonight's only read is Ronen's program-first rehearsal; the control stays built (`longthink/ctrl-direct-v019-mtp6-16`)
  for Ronen's account next week.
- 06:25 UTC rehearsal A snapshot (85 min in, program pass 72 min old): 36 tasks tried, 10 verified, 5.5 points;
  982k tokens. Verified programs are right on the test well under the 6-of-8 seen on the 45-puzzle set so far.

## 2026-10-16 (11:05 UTC) — rehearsal A read: program-first then direct, 120 public tasks, 4xL4, 5.9 h (Claude Fable 5.1 Medium)
Run: `scizical/arc2-qwen-rehearsal` v1 (00:55-06:50 EDT), outputs on the SSD at `hybrid/output-arc2-qwen-rehearsal-v1`
(timeline.jsonl, hybrid_summary.json, synth/tasks, qwen/votes, logs). Startup 13 min (unpack 2, vLLM install 4, load 7).
- **Program pass (13 → 210 min, 3.28 h, 3.02M tokens, ~255 tok/s):** 107 of 120 tasks tried, smallest first (the 13
  biggest never reached). 18 verified programs; **12 of the 18 right by task (16 of 24 outputs, precision 0.67)**, one
  more task right from a partial. **12.5 points = 3.8 points an hour.** Mean 28k tokens a task; a verified solve
  cost a median 21k, a failure 31k (69 hit the 30k cap, 14 ran out of rounds, 6 the stage deadline). 242k tokens
  per point.
- **Direct phase (210 → 354 min, 2.4 h, 1.87M tokens):** 34 tasks sampled once each from the leftovers (smallest
  first; the program pass had already taken the easy ones). 13 finished naturally (4 right), 21 were forced at the
  shrinking cap (2 right). **8 tasks right, 7.0 points = 2.9 points an hour**; right natural samples cost a median
  52k tokens, wrong ones 65k. 267k tokens per point.
- **Union: 19.5 points of 120 (16.3%) in 5.9 h; 0 preemptions.** The two phases overlap nowhere (every direct solve
  was a task the program pass failed).
- **Against NVARC** (~38.7 points on this set in ~9.5 h, about 3.9 an hour; our board draw 31): the program pass
  matches NVARC's rate, direct thinking runs below it, and the Qwen-first shape as a whole (3.3 an hour) does
  not beat NVARC. Projected onto a full 11.4 h clock it lands near NVARC's 31-37, not above it; on the hidden set
  (240 tasks, half the time each) it would score about what plain Qwen already scored (16-19).
- **Verdict:** 🟡 **NVARC stays first.** Between the two Qwen shapes, the program pass wins: more right answers an
  hour, cheaper per solve, and verified (two of three verified programs are right), so it is the better Qwen tail for
  the hybrid and the better partner for the two-card split. The direct-only control is still unmeasured (cancelled on
  Son's account at his ask); it goes on Ronen's account after the Friday refresh if the split rehearsal leaves room.
- **Next:** rebuild the hybrid as NVARC first with the program pass (not direct) on the tasks NVARC leaves blank or
  unsure, replay the split (NVARC on two cards for the whole clock, the program pass on the other two) offline from
  these outputs and the saved NVARC pools, then rehearse the better of the two on Ronen's account.

## 2026-10-16 (17:30 UTC) — NVARC-first with the program-pass tail built; the split replayed offline and dead (Claude Opus 5.5 Medium)
- **Built:** `build_hybrid.py --plan nvarc_first --tail synth` (the program pass with the rehearsal's caps as NVARC's
  tail), and `--rehearsal --hours 5.7 --nvarc-hours 5.0` for its dress rehearsal on the public set: hybrid_driver's
  Scorer now scores NVARC's answers as they land too, and a rehearsal gives Qwen only NVARC's blank or unsure tasks,
  as a real run does. Two driver changes from the replay below: **a partial program (one that fails an example) no
  longer displaces an unsure NVARC's second answer** (it only fills an empty slot), and **the program tail takes
  NVARC's weak tasks smallest first**. `test_hybrid.py` 14/14.
- **Replay** (`arc2/replay/split_replay.py`, no GPU; output `replay/split_replay.json` on the SSD): NVARC's April pool,
  the 16-Oct rehearsal's program records and direct answers, merged by the driver's own `merge()`, on the 109 public
  tasks where the pool is valid (7 are missing from it and 4 gained test outputs since the 2025 version the pool was
  made on; the guard replay's 38.67 counted those 4 against the old answers: **NVARC on these 109 is 36.67**). Budgets
  at hidden-set parity (each public task gets the per-task share of an 11.4 h, 240-task run).
- **Most of Qwen's right answers are puzzles NVARC already solves.** Program pass: 13 right tasks, 9 of them NVARC's.
  Direct thinking: 7 right, 2 of them NVARC's (more complementary, but twice the tokens a task).
- **The old merge threw the program pass's gain away.** All its answers on top of NVARC: +1.66 points under the
  13-Oct merge, of which partial programs displacing NVARC's right second answer cost 2.0 (3 tasks) and won nothing.
  With partials kept out: **+3.66 points for 2.68M tokens (1.4 a million)**, against direct thinking's +1.0 for 1.69M
  (0.6 a million).
- **Sequential (NVARC on four cards, then the program pass on its blank or unsure tasks), fixed merge:** with 1, 2 or
  3 hours left after NVARC on the hidden run, +0.0 / +1.5 / +2.2 points in blank-first order and +0.0 / +2.7 / +2.7
  smallest first (the order the driver now uses). One draw of program samples; a task or two either way.
- **Split (NVARC on two cards, the program pass on the other two) loses at every setting, −0.3 to −16.8.** The
  argument that needs no timing model: NVARC on the smallest 70% of tasks scores 31.67 against 36.67 on all 109, so
  the largest 30% carry 5 points, and the best two-card program pass wins back at most 4.7 of them. A second,
  independent reason is memory: on two L4s the FP8 27B leaves 3.2 GiB a card for the cache, about four program-pass
  lanes (a lane used 0.41 GiB a card at TP4, median of 1,123 log windows, so 0.82 at TP2): 50-80 tok/s. Only the
  four-bit W4A16 weights (drift borderline) give about ten lanes, and that is where the −0.3 comes from. NVARC on two
  cards fits 50% of the tasks for certain and 70% only under the time model fitted to the 13-Oct L4 commit run and
  v4's 10 h 23 m bound.
- **Correction to the 11:05 UTC entry:** "NVARC about 3.9 points an hour" mixed an April RTX 4090 pool (38.67, now
  36.67 on the valid tasks) with a Kaggle submit-to-score bound. It is an estimate, not a 4xL4 measurement.
- **Verdict:** ❌ the split. 🟢 NVARC first with the program-pass tail and the fixed merge: about +2 to +3 points on the
  public set if NVARC leaves two or more hours, nothing if it leaves one. NVARC's real leftover on 4xL4 is the number
  that decides it, and nobody has measured it (v4's 10 h 23 m includes queue). Ronen's 5.2 h before tonight's refresh
  are not spent: a full rehearsal needs about 11 h of quota.
- **Next:** (1) the NVARC-first + program-tail notebook is ready to ride along with the next markbarney entry (no
  downside in the replay; that call belongs to the two-day rhythm); its log gives NVARC's real 4xL4 time. (2) After
  the refresh, one rehearsal on Ronen's account (`--plan nvarc_first --tail synth --rehearsal --hours 5.7`) measures
  NVARC's time and the tail together. (3) Free: the concise-thinking prompt and the round cap on the hard 45, for
  tokens per verified program.
