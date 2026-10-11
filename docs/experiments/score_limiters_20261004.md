# Fundamental limiters to our score (first principles), 2026-10-04

Living document: re-rank daily as measurements arrive. Score ≈ Σ over ~240 hidden tasks of P(solved within
12 h on L4×4). Our best public is 32.36; recent draws 28–30. Top: 83.6; the 27B-only band: 42–60.

## The budget equation

- **Token budget** B = aggregate decode tok/s × 43,200 s (minus startup ~10 min, NVARC time).
- **27B direct cost** ≈ 85k completion tokens per xhigh attempt (median 77–84k; 32% hit the 98k cap); ARC
  Prize's 42.4% used 2 attempts per task ≈ 170k tokens per task ≈ **41M tokens for 240 tasks**.
- **Our current B for the 27B** ≈ 300 tok/s × ~4 h residual ≈ 4M tokens → ~10% coverage of what 42.4% needs.
  Even a full 12 h at 300 tok/s is 13M tokens (~32% coverage).
- Measured server-side today: a TP=2 pair does 307–324 tok/s at 16 running (vast 2×L4, vLLM 0.27.1); vLLM 0.29
  adds ~17% → two pairs ≈ 700–760 tok/s, ~2.4× the Kaggle TP=4 c16 figure, if KV capacity allows.
- **So the 42–46 band = the 27B getting (almost) the whole clock at ~1,000 tok/s.** That is a throughput +
  allocation problem, not a model problem.

## Limiters, ranked by score at stake

| # | limiter | where we are | first-principles target | points at stake |
|---|---|---|---|---:|
| 1 | Decode throughput × clock given to the 27B | ~300 tok/s × ~4 h (or ×0 when NVARC saturates) | ~900–1,000 tok/s × ~10 h | 10–20 |
| 2 | Clock allocation NVARC vs 27B | NVARC 8–11.5 h first | union-optimal split; NVARC fast pass (~1.5 h) + 27B | 5–10 |
| 3 | Per-attempt solve rate of the 27B | ~22–25% per attempt (holdout30) | prompt/representation tuning; second-attempt diversity | 3–8 |
| 4 | Selection among candidates | first-come into attempt 2 | vote/judge across NVARC + 27B candidates (holistic judging: +7 of ~180 over majority vote) | 2–5 |
| 5 | Wasted tokens / caps | 98k cap cost ~25% of 27B solves (uncapped 24/50 vs 18–20 for +9% tokens) — fixed in builders 10-04 | uncapped + deadline-aware caps; early abort of looping traces | 2–4 (cap part done) |
| 6 | Reliability | lost days: deleted dataset, untested variant threw (v7), queue jams | canary every new variant; never submit an un-run variant | days |
| 7 | Method ceiling beyond direct prompting | none | code evolution with train-pair verification (Imbue: Kimi K2.5 12%→34%, Gemini Flash 34%→61%) | 10–30 (long) |

## Research notes behind the table

- **Serving** (`serving_study_20261004.md`): per-stream speed is at the L4 bandwidth ceiling (~34 tok/s);
  aggregate scales with running requests until the KV/state pool fills; TP=2 pairs beat TP=4 at equal load;
  W4A16 +5–10% speed and ~20% more KV; vLLM 0.29 +17%; capacity levers in 0.29 (no prefix-cache state copies,
  fp8/int8 KV, fp16 SSM state) under test; DFlash2/MTP-3 under test.
- **Selection** (arXiv 2606.31543, "Modality-Driven Search with Holistic Trace Judging"): with frontier
  models, 86% of instances had ≥1 correct candidate among up to 29, but majority vote loses correct minority
  answers; a judge reading full traces recovered +7 instances. Applicable idea for us: when NVARC and the 27B
  disagree, decide attempt order by a cheap judge or by agreement across 27B attempts rather than by fixed
  priority.
- **Code evolution** (Imbue, Feb 2026): population of Python programs, fitness = train-pair cell accuracy
  (90%) + transfer (7%) + simplicity (3%), ≤16 iterations, stop at two distinct passing programs. Open-weight
  Kimi K2.5: 12.1% → 34.0% at $2.67/task. The jump from 55 → 77 by a solo entrant overnight (Yi-Chia Chen)
  fits a method change of this kind on top of the 27B. Cost on our hardware is the obstacle (~250k+ tokens
  per task); viable only for tasks the direct attempt fails, with short non-thinking code mutations.

## Plan (big gains first)

1. Throughput package (limiter 1): TP=4 (pool 2.2× two TP=2 pairs for long attempts), W4A16 if accuracy holds
   (GH200 arm running), vLLM 0.30 wheels (own copy uploading), fp16 SSM state + prefix caching off, ~30 running.
   Measure on Kaggle with one timing canary. (DFlash2, MTP-3, fp8 KV, 2×TP=2 closed on 10-04 by measurement.)
2. Allocation (limiter 2): direct-primary notebook (NVARC fast pass, 27B for the rest) as a submission once the
   throughput package lands; compare with NVARC-first by public score over ≥2 draws each.
3. Selection (limiter 4): use 27B attempt agreement and NVARC KGMon score to order attempt 1/2.
4. Code evolution (limiter 7): prototype on the GH200 for direct-failed holdout30 tasks; measure solves per
   million tokens against direct xhigh.

### 2026-10-04 16:20 addendum — throughput sub-levers ranked
1. lm_head traffic (~43% of per-step bytes at TP=4 with MTP-2): int8/int4 lm_head or FR-Spec drafts (16–32%).
2. vLLM 0.30 (+~17%/step measured on 0.29), W4A16 (+5–10%, more pool), streams ≈ pool limit.
3. Lossy spec acceptance (ARC-3 sibling: +8–11% live) — needs a rejection-sampler patch and a solves check.

### 2026-10-04 19:10 addendum — speculative acceptance
- Block verification (`rejection_sample_method: "block"`, lossless) — test in the next ARC-2 GH200 block.
- Relaxed acceptance (ARC-3: +11% live at 0.7, ~+18% at 0.3 on replay) needs a vLLM rejection-sampler patch and
  a holdout30 solves check; candidate after the lm_head result.

### 2026-10-04 19:00 corrections
- W4A16 rejected (17/50 vs NVFP4 24/50 on the same uncapped protocol). NVFP4 stays.
- lm_head is already FP8 in our NVFP4 checkpoint; the lm_head sub-lever shrinks to int4/FR-Spec (smaller).
- Throughput levers left: vLLM 0.30 (+~17%), streams ≈ pool limit, block verification (lossless), relaxed
  acceptance (patch + solves check), fp16 SSM state / no prefix cache (+~10% pool).

### 2026-10-05 00:00 addendum — R-SWA (from the 3090 session)
Bounded attention window on generated tokens (GDN keeps full history) makes KV per stream constant: flat
~245 tok/s at 7 streams on one 3090 at any depth. If holdout30 solves hold (result ~07:00 CT), it removes the KV
limit on concurrent xhigh attempts → likely the largest throughput lever (2×+ streams on L4×4). Also lossless
memory patches (embed in host RAM, MTP head sharing) → more pool. Integrate both after quality check.

### 2026-10-05 02:30 addendum — pass@k and selection (holdout30, uncapped xhigh)
pass@1 18, pass@2 24 (replicated), pass@4 29, oracle over 6 attempts 33/50, majority vote of 6 → 26/50.
Selection now looks like a real limiter once throughput allows >2 attempts per task: up to +7/50 above voting.

### 2026-10-05 07:30 — closed overnight
R-SWA (lengthens traces; solves/hour even), W4A16 RedHat and AutoRound (lose ~1/3 of solves), int8 lm_head
(ours already FP8). Noise reference: one attempt on holdout30 has SD ≈ 4 solves per 50 — compare arms with ≥2
attempts or replicates.

### 2026-10-05 08:40 — selection measured: vote with a PoE tie-break
NVARC-93k (clean on holdout30) scored every distinct 27B candidate under 16 augmented views (`scripts/poe_select.py`).
Pure PoE ranking is worse than voting (top-2 23/50 vs vote 26). Votes first with PoE breaking ties is much better.
It gives 31/50 at 6 attempts, against 26.6 expected for a random tie-break and an oracle of 33.
Averaged over attempt subsets:

| 27B attempts | first two | vote | vote + PoE tie-break | oracle |
|---|---|---|---|---|
| 2 | 22.4 | 22.4 | 22.4 | 22.4 |
| 3 | 21.9 | 22.2 | 24.4 | 26.6 |
| 4 | 21.9 | 23.2 | 26.3 | 29.3 |
| 6 | 24.0 | 26.0 | 31.0 | 33.0 |

Reading: the tie-break recovers most of the oracle gap once there are ≥3 candidates per output. On Kaggle the pool is
NVARC's candidates plus 2 27B attempts, so the next test scores that mixed pool (3090, 10-05).
Cost: about 5 min for 216 candidates × 16 views with a 4B model on one GPU.

### 2026-10-05 10:05 — budget forcing closed
vLLM `thinking_token_budget` = 49,152 (forced end of thinking, answer budget +12,288), xhigh, 2 attempts,
holdout30, NVFP4 on the GH200: **10/50** (5 at attempt 1) with 4.92M tokens, 93/100 parsed. Uncapped is 24/50
with 8.54M tokens. Tokens per solve rose from 356k to 492k, so forced commits mostly produce wrong answers.
The 65,536 arm was stopped early: correct uncapped answers have a median of 66k tokens, so it cannot beat uncapped
per token. Long thinking is where this model's solves come from; keep attempts uncapped and spend
throughput work on making tokens cheaper rather than fewer.

### 2026-10-05 10:20 — mixed pool: NVARC candidates + 27B attempts (holdout30)
Pool = NVARC-93k t16 top-2 (holdout30 TTT run) + 27B uncapped attempts. Scorer = NVARC-93k PoE, 16 views.
- With all six 27B attempts plus NVARC's two: vote + PoE tie-break 27/50 (31 without NVARC), PoE top-2 14, vote
  26, oracle 33 (NVARC adds no correct answer beyond the six 27B attempts). **The NVARC scorer favours its own
  generations**, so PoE with an NVARC model is unusable once NVARC candidates are in the pool.
- Realistic Kaggle pool (NVARC top-2 + two 27B attempts, mean over the 15 attempt pairs):

| merge rule | solved / 50 |
|---|---:|
| NVARC first, 27B fills gaps (≈ our notebooks' rule) | 11.0 |
| 27B first, NVARC fills gaps | 23.1 |
| 27B a1, NVARC a1, then the rest | 18.8 |
| vote, 27B breaks ties | 23.1 |
| vote, PoE breaks ties | 17.9 |
| oracle | 25.4 |

Caveat: on holdout30 NVARC-93k is far weaker than the 27B (11 vs ~22 at two attempts). On the hidden set
NVARC-only scored 28–32 and pure 27B public entries score low 30s, so the two are closer there. Decision on
slot order waits for tonight's score of the NVARC 5 h + 27B 7 h submission. If the 27B carried its share,
tomorrow's candidate is "27B first where it answered, NVARC fills the rest".
PoE tie-breaking only pays with ≥3 candidates from the same generator (27B-only: +2.5 at 3 attempts, +3.1 at 4).

### 2026-10-05 14:30 — DeepConf measured (uncapped xhigh ×2, seed 5, top-20 logprobs, holdout30)
- Run: pass@2 **21/50** (replicates 24 and 21 so far), 8.71M tokens in 14,217 s. Logprobs cost little throughput:
  ~720 tok/s under load vs ~635 overall for the 10-04 run without logprobs.
- Predicting a correct attempt (AUC over 100 attempts): shorter attempt 0.77, mean confidence 0.66,
  lowest-window confidence 0.62, bottom-10% 0.61, tail 0.46. Length beats DeepConf's signals here.
- Choosing one of the two 27B attempts: highest mean confidence gives pass@1 **18** vs 12 by attempt order
  (pass@2 21).
- Slot rules with NVARC-93k top-2 on this replicate: NVARC-first 19, **27B-first 23**, best-27B-by-confidence +
  NVARC a1 23, oracle 26. That repeats the earlier 18.8 vs 23.1. Confidence adds nothing once both 27B answers
  can take the slots.
- Online abort on 4–8 block windows saves 3–5% of tokens with no correct attempt lost (10% saved costs 2–3
  correct). Too small to justify notebook changes now.
- Verdict: the direct-first merge is confirmed. DeepConf is parked. Its use would be choosing between more
  than two 27B candidates, which the Kaggle clock does not allow.

### 2026-10-05 17:05 — train-pair commit gate measured on our ARCsmith run (holdout30, 27B, c15, 3 h)
`arcsmith_q27_c15_3h_h30_v1`: 38 outputs had a program passing all train pairs and an answer, and **16 were correct
(42% precision)**. Merges averaged over four 2-attempt direct replicates plus NVARC-93k top-2:
- direct-first: 23.75
- verified code first, then direct, then NVARC: 23.5
- direct a1, then verified code, then the rest: 23.5
- union oracle: 29.25

Code answers do add unique correct answers (oracle +3.5), but passing the train pairs does not identify them on
ARC-AGI-2 eval tasks: stock-27B programs often fit the train pairs and miss the test rule. The commit gate the
top teams use is not a selection signal for us without a better generator (their trained models). Keep
direct-first; a code channel is worth Kaggle tokens only with a better precision signal (e.g. agreement between
Checked: when the code answer equals a direct attempt it is right 80% of the time (12.75/16 per run) but direct already has those; when they disagree, code is right 3.25 vs direct 6.0 per run.
code and direct answers).

### 2026-10-06 00:15 — gap found: fp16 SSM state never validated for solves/length
Lead from the ARC-3 session. The Nemotron 3 Super paper (arXiv 2604.12374 §4.3) found that an FP16 Mamba-2 state with
round-to-nearest kept accuracy but produced 37% more tokens; stochastic rounding fixed it. The Qwen3.8-27B config
sets `mamba_ssm_dtype: float32`, so every GH200 holdout30 result here used fp32 state. The Kaggle notebooks
(33.61 on 10-05 and the 27B-first submission of 10-06) pass `--mamba-ssm-cache-dtype float16`, measured only for KV pool
(+~10%). If fp16 lengthens 85k-token attempts, it costs more than it frees. A/B queued on the GH200 after the
overnight trace run: `direct_xhigh_uncapped_a2_ssmfp16_gh200_20261006`, same seeds as the fp32 24/50 run.

### 2026-10-06 06:10 — fp16 SSM state closed: switch Kaggle back to fp32
`direct_xhigh_uncapped_a2_ssmfp16_gh200_20261006` (holdout30, same seeds as the fp32 10-04 run):

| SSM state | pass@2 | tokens | mean / median per attempt |
|---|---:|---:|---:|
| fp16 | 20/50 | 9.33M | 93.3k / 88.4k |
| fp32 (10-04, same seeds) | 24/50 | 8.54M | 85.4k / 83.8k |
| fp32 (seed 5) | 21/50 | 8.71M | 87.1k / 89.7k |

Paired by attempt: fp16/fp32 token ratio **1.092 (95% CI 1.033–1.152)**; fp32-vs-fp32 control 1.02 (0.96–1.08). fp16
lengthens attempts ~9% (the Nemotron effect, smaller here) and costs ~20% tokens per solve, which outweighs its ~10% KV
gain. Next submission: `nvarc-orig4b-direct-first-fp32ssm-v030` (default fp32 state); canary pushed 06:05 CT.

### 2026-10-06 06:10 — on-policy traces collected (ARC-AGI-2 training, xhigh uncapped, 1 attempt)
1,076 attempts in 30,678 s (29.2M tokens, ~950 tok/s on the GH200): **893 correct (83%)**. Correct traces mean 21.7k,
median 15.4k tokens; wrong ones 53.9k / 47.1k. 687 correct under 32k tokens. Saved with top-5 logprob summaries at
`runs/rft_traces_arc2train_xhigh_a1_gh200_20261005/traces`. Caveat for rejection-sampling fine-tuning: these tasks are
much easier than the eval panel (83% vs ~44% per output), so the data is mostly short, easy solves; training on it
alone risks teaching early stopping, the failure budget forcing showed.

### 2026-10-06 07:20 — 27B-first scored 33.19 (= rerun noise); why, and the allocation model
- **Direct-first was a no-op on Kaggle.** ~7 h × ~700 tok/s ÷ ~88k tokens ≈ 170–200 27B attempts for ~330 outputs,
  run first-attempts-first, so almost no output gets a second 27B attempt. With one 27B answer, the old rule
  ({NVARC a1, 27B a1}) and the new rule ({27B a1, NVARC a1}) publish the same set. 33.19 vs 33.61 is rerun noise.
  The holdout simulation (23 vs 19) assumed two 27B attempts per output; **always simulate at Kaggle's attempt
  count**.
- **Allocation model (holdout rates per output):** NVARC fast pass 0.22, 27B first attempt ≈0.30 (15/50 and 12/50 at
  attempt 1), NVARC ∪ one 27B attempt 0.384. Current split (NVARC 5 h, 27B ~172 attempts):
  172×0.384 + 158×0.22 ≈ 101/330 ≈ 30.5% (actual 33.4 avg). Pure 27B (~315 attempts): 315×0.30 ≈ 28.6%.
  NVARC's fast pass is cheap coverage of every output, so the split is about right.
  **The lever is 27B attempts per hour** (throughput, shorter attempts) **and per-attempt accuracy**, not slot order or
  the split. Each extra 27B first attempt on an uncovered output adds ~0.164 solves.
- Today's entry: `nvarc-orig4b-direct-first-fp32ssm-v030` (fp32 state, ~9% shorter attempts → ~+15 attempts ≈ +0.7
  points expected; small but measured).

### 2026-10-06 12:00 — 27B attempt order simulated at Kaggle-like budgets (holdout30): no change
`scripts/order_policy_sim.py`: six 27B first-attempt samples per output (3 runs × 2 attempts), NVARC-93k top-2 +
KGMon score, the notebook's merge (27B replaces NVARC attempt 2, fills holes). Mean solved / 50:

| order | 30% budget | 42% | 55% |
|---|---:|---:|---:|
| current: NVARC holes first, then smallest task | 16.7 | 17.8 | 18.2 |
| smallest task only | 16.5 | 18.0 | 18.2 |
| defer NVARC-confident (top 30% KGMon) | 17.0 | 17.5 | 18.0 |
| expected solves per token (leave-one-task-out) | 14.7 | 16.7 | 17.5 |

NVARC alone 11. All within scenario noise (±1–3); the learned expected-value order is worse (estimates too noisy on
30 tasks). Keep the current order. Remaining levers: tokens per output (joint multi-output prompts, arm queued on the
GH200) and throughput.

### 2026-10-06 12:30 — gap found: sampling differs between GH200 tests and Kaggle
GH200 holdout runs start vLLM with `--generation-config vllm`, so they sample at temperature 1.0 with **no top-k/top-p**.
The Kaggle notebook omits the flag, so it uses the model's `generation_config.json`: **temperature 1.0, top-k 20,
top-p 0.95**. All GH200 accuracy and length numbers so far were taken under untruncated sampling. A/B queued after
the joint arm: `direct_xhigh_uncapped_a2_modelsampling_gh200_20261006` (per-output, same seeds, model sampling). The
joint arm keeps the baseline sampling so it stays comparable to the three per-output runs.

### 2026-10-06 13:00 — grid format: JSON costs 3 tokens per cell (user's point; ARCsmith used digit rows)
Qwen3.8 tokenizer on holdout30 grids (68,789 cells): JSON with spaces **3.0 tokens/cell** (digit, ",", " " are separate
tokens), compact JSON 2.0, **digit rows ("000\n010") 1.05**. Prompts would shrink ~65% (~5k → ~2k tokens per
attempt, also ~90k tokens of KV freed at 30 streams). In the 27B's own reasoning, grid rows are only ~6% of tokens
(25 traces, 2.04M tokens; it mostly writes compact `[1,0,0]` rows in prose), so decode savings are ~4% unless the
format also changes how it reasons. `direct_arm.py --grid-format digits` added (prompt rendering plus a digit-row
answer parser with JSON fallback). A/B queued after the sampling arm: `direct_xhigh_uncapped_a2_digits_modelsampling`,
compared against the model-sampling JSON arm. Accuracy could move either way: ARC Prize's 42.4% used JSON, while NVARC
and ARCsmith use digit rows.

GH200 queue (2026-10-06): eval90 traces → joint prompts (baseline sampling) → model sampling (Kaggle's) → digit rows +
model sampling.

### 2026-10-06 17:30 — joint multi-output prompts closed; eval90 baseline
**Joint prompts** (`direct_xhigh_uncapped_a2_joint_gh200_20261006`, holdout30, baseline sampling, default seeds): pass@2
**15/50**, 5.81M tokens (388k per solve). On the 18 multi-input tasks (38 outputs): **9/38 solved with 3.60M tokens**,
against 20, 18, 16 /38 with 6.44, 6.33, 6.92M for the three per-output runs. That is 44% fewer tokens but half the
solves; tokens per solve on those tasks 400k vs 322–432k. Consistency did not improve: all outputs correct in 1 of 10
tasks with any correct (per-output: 4/21, 5/15, 4/18). 34/36 joint requests parsed fully. Single-input tasks, an
identical protocol, scored 6/12 vs 3–4/12 (noise). Verdict: per-output reasoning is worth its tokens; closed.

**eval90 baseline** (`direct_xhigh_uncapped_a2_eval90_traces_gh200_20261006`, the 90 ARC-AGI-2 eval tasks outside
holdout30, xhigh uncapped ×2, baseline sampling): **52/122 outputs (42.6%) at pass@2**, pass@1 32/122, 37/90 tasks fully
solved, 18.76M tokens (361k per solve), 30,159 s on the GH200. This matches ARC Prize's 42.4% and holdout30's 42–48%.
With holdout30 we now have a 120-task / 172-output panel (all 120 public eval tasks) for decisions; traces saved for
fine-tuning.

### 2026-10-06 18:30 — joint prompts investigated (user asked): legit, no bug; chained variant queued
- **No parse or slot bug.** All 36 joint replies had the "Test Output k" labels. A correct grid never appeared in a
  reply without being parsed into its slot (0 cases), none in reasoning only, and no answers were swapped between
  test inputs. Of 63 wrong parsed answers: 46 right shape / wrong cells, 13 other wrong shape, 4 the shape of another
  test output.
- **Both positions drop, the second more:** joint first input 6/36 (17%), second 3/36 (8%). Per-output runs on the same
  outputs: first input 29/108 (27%), second 36/108 (33%). Attempt level on the 38 outputs: joint 11/76 vs 21–26/76.
- **Mechanism:** a joint request averaged 99.9k tokens (median 101k), only 18% more than one per-output attempt
  (84.8k), for ~2.1 outputs. The 27B thinks for roughly a fixed amount per request, so each output gets about half the
  reasoning. Much of an xhigh trace executes the rule cell by cell on the test grid, and that does not share.
- **Better design, queued:** `direct_arm.py --chain-tests` solves test 1 normally, then asks for each further test input
  in the same conversation. The Qwen3.8 template keeps earlier reasoning (`preserve_thinking` unset = true), so the
  model sees how it found the rule. One full reasoning pass per output, with the rule available; whether later passes
  get shorter is the question. Arm `direct_xhigh_uncapped_a2_chain_modelsampling_gh200_20261006` (model sampling, JSON,
  default seeds), after the digits arm, so test-1 requests match the model-sampling arm. Kaggle caveat: prefix
  caching is off there, so each chained request re-prefills ~90k tokens of history (tens of seconds of L4 prefill);
  count that in any gain.
- **Rule transfer (user's idea), queued after the chain arm:** `--rule-transfer`. Test 1's prompt also asks for a
  short written rule (≤6 sentences, no grids) "for another solver". Each further test input gets a fresh request
  (no reasoning history, so no 90k re-prefill on Kaggle) with the rule as a hint ("may contain mistakes; check it
  against the training examples"). Arm `direct_xhigh_uncapped_a2_ruletransfer_modelsampling_gh200_20261006`, same
  seeds and sampling as the model-sampling and chain arms. Tests whether a cheap hint shortens later passes and keeps
  accuracy, and whether asking for a rule changes test-1 accuracy.
- **Chain-effect check on the joint arm (user question):** P(2nd right | 1st right) / P(2nd right | 1st wrong): joint 1/6
  (0.17) / 2/30 (0.07); separate per-output requests 14/29 (0.48) / 22/79 (0.28). A propagated wrong rule would make
  the joint outcomes move together; instead the 2nd output is usually wrong even when the 1st is right, and the 1st
  also drops (17% vs 27%). Reading: under-executed second grids (fixed thinking per request), not a wrong rule
  carried over (small sample: 6 joint requests with the 1st right). For the chain and rule-transfer arms, compute
  the same table. If P(2nd | 1st wrong) falls well below the independent 0.28, the transferred rule is poisoning
  later outputs; then transfer only when the 1st answer looks reliable (e.g. agrees with NVARC).

### 2026-10-06 20:00 — ARCsmith vs direct token cost; prefix-caching correction
- holdout30 multi-input tasks (18 tasks, 38 outputs): ARCsmith 3 h run generated **272k tokens per task** (4.90M) plus
  17.9M input tokens, solved 12 → **2.4 solves per 1M generated**. Direct, one attempt per output (mean of 6): 182k
  per task (3.28M), 11.7 solved → **3.6**. Single-input tasks: 2.4 vs 2.5. ARCsmith is not cheaper on multi-input
  tasks despite one run per task. Per-output accuracy is similar (pooled interaction −0.01, 95% CI −0.19…+0.18; 12
  single-input tasks are too few to detect less than ~0.2).
- **Correction:** ARCsmith ran with prefix caching on (52–55% hits on GH200 and L4; misses come from OpenCode compaction,
  37% of its generation; see `arcsmith_prefix_cache_audit_20261001.md`). Only the direct notebooks turn caching off
  (<1% hits for single-turn requests; it costs ~3.5% of the KV pool on 2×L4). Kaggle was never measured as worse with
  caching. Any multi-turn mode (chain, agent) must turn prefix caching on.
- Implication: if code helps, it is a lean "reason to the rule, then one program for all test inputs" mode, not the
  ARCsmith agent loop.

### 2026-10-06 20:00 — sampling A/B: Kaggle's sampling is shorter, accuracy equal
`direct_xhigh_uncapped_a2_modelsampling_gh200_20261006` (model generation_config: temp 1.0, top-k 20, top-p 0.95, as on
Kaggle; holdout30, default seeds, fp32 state): **21/50, 7.34M tokens, mean 73.4k per attempt, 349k per solve**.
Untruncated (`--generation-config vllm`) runs: 24/50 (8.54M, 85.4k, 356k) and 21/50 (8.71M, 87.1k, 415k). Paired
token ratio model/untruncated **0.859 (95% CI 0.816–0.903)**; solves within noise. The Kaggle notebook already uses
this sampling, so no change is needed there. GH200 baselines overstated Kaggle attempt length ~14%: revise the
Kaggle attempt estimate from ~140 to ~160 per submission. **All further GH200 arms use model sampling** (the digits,
chain and rule-transfer arms already do). The fp16-vs-fp32 result was measured under untruncated sampling; the fp32
choice stands.

### 2026-10-07 06:15 — overnight arms (holdout30, model sampling, default seeds; baseline 21/50, 7.34M)
| arm | pass@2 | tokens | paired token ratio | parsed |
|---|---:|---:|---:|---:|
| digit-row grids | 14/50 | 9.58M | 1.306 | 100/100 |
| chained conversation | 12/50 (invalid) | 4.74M | 0.646 | 63/100 |
| rule transfer | 20/50 | 6.81M | 0.928 | 98/100 |

- **Digit rows: closed.** The model reasons longer (+31% tokens) and solves fewer with digit rows. JSON stays.
- **Chain arm invalid (client bug):** 36 of 40 follow-ups returned HTTP 400, because history (~90k) + max_tokens 245,760 >
  the 262,144 context. Fixed (`--chain-max-tokens`, default 131,072, applied to follow-ups); rerun
  `direct_xhigh_uncapped_a2_chain2_modelsampling_gh200_20261007` queued after the eval90 baseline.
- **Rule transfer: no win.** Later test inputs took 59k tokens (base 73k) but solved 9/40 (base 16/40); first inputs 8/36
  (base 12/36, with the rule request in the prompt). Chain-effect table: 2nd right given 1st right 4/8 (base 8/12),
  given 1st wrong 4/28 (base 4/24). Not adopted.
- **Noise caveat:** first-input solve rates for identical prompts and seeds range 5–12/36 across arms, so single
  holdout30 arms cannot resolve effects below ~±5/50. Decisions from now on use the 120-task panel (eval90 Kaggle-sampling
  baseline running 05:45–~12:45).
- **Process failure:** no waiters were set for these arms and nothing was queued after rule transfer, so the GH200 sat
  idle 03:54–05:45. Fixed by a standing "queue empty" watcher, re-armed after every queue change.

### 2026-10-07 14:30 — LoRA path for the 27B: serve dynamically, never merge
- RFT data: 662 correct xhigh traces (≤30k tokens) on 627 ARC-AGI-2 *training* tasks → 684 rows ≤32k tokens, 7.8M
  trained tokens (`runs/rft_sft_data_20261007/rows_32k.jsonl`). The 120 public eval tasks stay clean for evaluation.
- Trainer `scripts/rft/train_trace_lora.py` (PEFT LoRA on all attention/linear-attention/MLP projections, gradient
  checkpointing, LM-head CE chunked over trained positions). Smoke-tested on the GH200 with Qwen3.5-0.8B (3.7 GB, 7 s/step).
- **Merging is not viable:** the 08-29 audit found BF16 merging rounds ~93% of a small LoRA delta to zero (here the
  merged-vs-PEFT argmax agreement was 98.6%), and NVFP4 quantization is coarser still.
- **vLLM dynamic LoRA works on this architecture, but only with checkpoint naming:** with PEFT's
  `model.layers.*` keys, vLLM loads the adapter and applies nothing (identical prompt logprobs). Renamed to
  `model.language_model.layers.*`, it applies (0.8B probe: summed logprob −679.7 → −459.1 on a trained row).
  `scripts/rft/rename_adapter_for_vllm.py`.
- Queue `scripts/rft/rft_lora_queue_20261007.sh` (after the conciseness arm): probe NVFP4 + null adapter with MTP,
  else without; train r32/α64, lr 1e-5, 2 epochs; rename; evaluate NVFP4+LoRA on all 120 eval tasks (attempt 1, model
  sampling) against the existing NVFP4 baselines. Kaggle deployment would be NVFP4 + `--enable-lora`.

### 2026-10-07 11:50 — eval90 under Kaggle sampling (the 120-task reference)
`direct_xhigh_uncapped_a2_eval90_modelsampling_gh200_20261007`: **57/122 (46.7%) pass@2**, 16.27M tokens, 66.7k per
attempt, 285k per solve, vs untruncated 52/122, 18.76M, 76.9k, 361k. Paired token ratio 0.867 (95% CI 0.831–0.904),
which replicates holdout30's 0.859. **120-task reference under Kaggle sampling: holdout30 21/50 + eval90 57/122 =
78/172 (45.3%) pass@2.** The conciseness and LoRA arms compare attempt 1 against these two arms.

### 2026-10-07 16:00 — conciseness instruction closed; NVFP4 + LoRA + MTP serves
- `direct_xhigh_uncapped_a2_concise_eval120_modelsampling_gh200_20261007` ("Solve concisely, avoid unnecessary steps."),
  all 120 eval tasks, attempt 1, vs the Kaggle-sampling arms: **54 vs 61 /172** (paired −7, 95% CI −19…+5); tokens
  11.47M vs 11.86M, **ratio 0.967 (CI 0.926–1.010)**; tokens per solve 212k vs 194k. At xhigh the 27B barely shortens on
  request, so the prompt is closed. The OPSDC teacher would hardly be more concise than the student; that route is
  closed too.
- RFT queue probe: NVFP4 base + null LoRA adapter **serves with MTP-2** (`probe mode=mtp`), so a trained adapter can
  deploy on Kaggle as NVFP4 + `--enable-lora` + MTP. Training started 15:49: 217.6M trainable parameters (r32, 0.8%),
  660 train / 24 eval rows, 165 steps.
- 16:30 — RFT LoRA training runs after three OOM fixes: (1) the chunked CE kept every chunk's logits for backward →
  each chunk now under activation checkpointing; (2) transformers fell back to the pure-PyTorch gated delta rule →
  installed `flash-linear-attention` 0.5.2 + `causal-conv1d` in the training venv; (3) 32k-token rows still did not
  fit beside the 54 GB of BF16 weights → saved activations offloaded to host RAM (`--offload-activations`,
  `torch.autograd.graph.save_on_cpu`). Peak 72.5 GB, ~100 s per step (8 rows), 165 steps ≈ 4.6 h. Loss 0.54/0.52/0.69/0.53
  for steps 1–4; held-out loss at step 0 was 0.644.

### 2026-10-07 17:00 — token length across test inputs, deferral, caps (user question; Kaggle-sampling arms, 120 tasks)
- Within multi-input tasks, tokens on input 1 vs input 2 correlate (Spearman **0.69**, 98 pairs). Later inputs after a
  long first input (>67k median): 22% correct, 88k tokens (~2.5 solves per 1M); after a short one: 51%, 51k (~10).
  After a correct first: 73% / 49k; after a wrong one: 19% / 81k.
- P(correct) by attempt length: <42k 0.59, 42–67k 0.48, 67–93k 0.29, **>93k 0.01 (1/86)**. Max correct attempt 99k.
- Simulated at 30/42/55% token budgets (attempt 1 and 2 as scenarios): **deferring later inputs after a long first
  input never helps** (42%: 37.5 vs 40.5/172), because size-ordering already captures it. Caps (516 attempts): 112k
  saves 2.1% of tokens and loses 0 solves; 96k saves 5.1% and loses 1/172; 80k saves 11.6% and loses 13. Add a ~100k cap
  to the next notebook. (The old "98k cap costs 25%" was measured under untruncated sampling, where traces ran longer.)
- The waste sits in 67–93k wrong attempts (29% correct). Next simulation: online abort from length and confidence
  signals (length AUC 0.77) using the logprob-summary runs.
- 17:20 — **online-abort simulation done** (334 attempts with per-1k-token confidence series: the holdout30 DeepConf run
  and the eval90 traces run, untruncated sampling; 98 correct, 27.5M tokens, base 3.57 solves per 1M). Caps: 96k
  3.71 (−9.8% tokens, −6 correct), 112k 3.62, 88k 3.62, 80k 3.24, 72k 3.28. Confidence-gated aborts (last 8 blocks
  below a quantile): best 3.75–3.76 (after 48k, q10: −16.5% tokens, −12 correct; after 64k, q20: −15.9%, −11);
  cap 96k + conf after 48k q10: 3.77. **About +5% solves per token at best, the same as a plain 96k cap**; low
  confidence also occurs in attempts that succeed. Decision: a ~100k cap in the next notebook; no confidence abort.
- 20:05 — **RFT LoRA lr 1e-5 learned almost nothing:** held-out loss 0.6445 → 0.6436 (step 40) → 0.6435 (80/120/165). On-policy
  traces start near the loss floor, and 1e-5 is a full-fine-tune rate (LoRA usually needs ~1e-4). Its NVFP4+LoRA eval
  was stopped after 11 min to save ~5 GPU hours. Retraining at **lr 1e-4** (`rft_lora_r32_lr1e4_20261007`, same
  data/rank/epochs; probe result reused), then the same eval; chain2 after it.
- Submissions: the 10-07 00:02 UTC entry has been pending in Kaggle's queue for 20 h (Kaggle staff, discussion 746520:
  queue delays; queue time does not count toward the 12 h runtime, separate queue limit). A hedge copy of the same
  fp32 notebook went in at 10-08 01:03 UTC (20:03 CT) on the new daily slot.

### 2026-10-07 21:45 — fp32 SSM state scored 36.94 (best; rank 17/2,556)
Same notebook as the 33.19/33.61 entries except the model's default fp32 SSM state (no `--mamba-ssm-cache-dtype float16`).
+3.3 to +3.8, far above the ~+0.7 expected from 9% shorter attempts alone. Either fp16 state also cost accuracy (holdout30
hint: 20 vs 24/21) or part is rerun noise (±2). The hedge copy (10-08 01:03 UTC, same notebook) is a direct replicate.
**Lesson: settings validated only on capacity can cost accuracy; validate every serving change for solves and length.**
- 21:55 — ARC-3 (Arcturus): its Flash-Next QLoRA run 1 (2×H100, Axolotl, fla 0.5.2) lowered held-out loss 0.729 → 0.604,
  so fla's gradient error does not stop learning. Our flat held-out loss (0.6445 → 0.6435) is more likely the data:
  on-policy, easy training-task traces near the model's own distribution. That matches the user's call to train on
  eval90 correct traces and NVARC puzzles instead. Parity result promised to ARC-3 when it runs (after ~23:35).
  Caveat from ARC-3 (Arcturus): their loss drop came almost entirely in the first 40 of 207 steps and was uniform across
  the 10 held-out games (−15 to −20%), which suggests learning the harness's conventions rather than better play. Their
  targets are also off-policy-selected segments (median-or-better actions per level) with multi-turn context. Treat it as
  weak evidence until their 4×25 result (~01:15 CT).

### 2026-10-07 23:45 — gradient parity settled; lr 1e-4 LoRA also null on held-out loss
Qwen3.5-0.8B, LoRA r8, 1,536 tokens, 512-token segments, BF16, transformers 5.16.0.dev0 / torch 2.7, GH200. Linear-attention
LoRA gradients vs the exact PyTorch reference (fla + causal_conv1d blocked, unsegmented; repeat cosine 1.00):
segmented torch (`train_trace_lora.py --kernel-profile torch_segmented`) **cosine 1.001, rel diff 0.024**, 6.6 GB;
native fla 0.5.2 **cosine 0.973, rel diff 0.241**, 6.3 GB; reference 12.0 GB. Use torch_segmented for all future training.
lr 1e-4 run (on fla): held-out loss 0.6445 → 0.6443 (40) → 0.6437 (80) → 0.6447 (120) → 0.6445 (final). No generalizable
change on held-out own traces; its NVFP4+LoRA eval runs overnight per the user (also measures LoRA serving overhead).

### 2026-10-08 05:00 — RFT LoRA (lr 1e-4, fla gradients, easy training-task traces): closed
`direct_xhigh_a1_eval120_nvfp4_rftr32lr1e4_mtp_gh200_20261007` (NVFP4 + LoRA served dynamically with MTP, 120 eval tasks,
attempt 1, Kaggle sampling): **55 vs 61 /172** (paired −6, 95% CI −19…+7); tokens ratio 1.012 (0.965–1.057); 218k vs 194k per
solve; server ~645 tok/s with LoRA. No gain. Next attempt changes both known faults: exact gradients
(`--kernel-profile torch_segmented`) and harder data (eval-task traces, per the user), with a task-level split of eval90
so evaluation stays clean.
- 06:40 — **Caveat (user): the lr 1e-4 eval above is unverified.** The serving probe used a null adapter (B = 0), so it showed
  only that NVFP4 + `--enable-lora` + MTP loads and answers, not that a trained adapter changes the quantized model.
  Application was verified only on the BF16 0.8B. The rft2 queue now serves both adapters next to the base and
  compares prompt logprobs on a training row before evaluating; it aborts if the new adapter matches the base. The
  same check reports whether the lr 1e-4 adapter was applied at all.

### 2026-10-08 07:30 — chain rerun (holdout30, Kaggle sampling, same seeds as the baseline)
`direct_xhigh_uncapped_a2_chain2_modelsampling_gh200_20261007`: **pass@2 20/50 with 5.18M tokens (259k per solve)** vs baseline
21/50 with 7.34M (350k). First inputs 13/36 at 74k (baseline 12/36, 76k); **later inputs 12/40 at 21k tokens** (baseline 16/40
at 73k). Chain effect: 2nd right | 1st right 8/13 (base 8/12); 2nd right | 1st wrong 2/23 (base 4/24), so a wrong first
answer does poison follow-ups somewhat. Attempt level: always chain 29/100 solves at 5.60 per 1M tokens; chain only if
the first input ≤85k 32 at 5.09; ≤67k 32 at 4.99; never 36 at 4.91. About +14% solves per token, fewer absolute solves.
4 follow-ups still hit HTTP 400 (3-input tasks: two turns of history + the 131k cap > context), which understates the
chain; fixed: follow-up caps track the actual history (`--context-tokens`), with a fresh request when there is no room.
Decision run: chain on all 120 eval tasks (×2) after rft2, vs the 78/172 Kaggle-sampling baseline. On Kaggle, chaining needs
prefix caching ON.

### 2026-10-08 11:45 — chaining confirmed on 120 tasks; submitted
`direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008` (attempt 1, Kaggle sampling) vs the Kaggle-sampling
attempt-1 baseline on the same 172 outputs: **64 vs 61 solves with 9.29M vs 11.86M tokens: 6.89 vs 5.14 solves per 1M
(×1.339, task-bootstrap 95% CI 1.066–1.679)**. First inputs 49 vs 41 at 66k vs 68k (same protocol: run noise); **later inputs
15 vs 20 at 26k vs 71k tokens** (~2× solves per token; some poisoning from wrong first answers). 5 errors were prompt +
245,760 > context overflows on large tasks (same cap as the baseline; the Kaggle notebook caps at 100k). Submitted
`nvarc-orig4b-direct-chain-v030` v1 at 11:43 CT (the errored hedge did not use the slot).

### 2026-10-08 12:05 — memory hole on the GH200: KV plateau confirmed (arm a, W16k/K8k, vLLM 0.30 + lab patches)
Single request (446ef5d2_0, 65,536 tokens generated, prompt 4,253) with CUDA graphs, MTP-2 and Triton attention:
`kv_cache_usage_perc` 2.21% → 2.60 → 3.12 → 3.38 → **3.64% at minute 5, then flat through minute 14**. Eviction works,
including the MTP drafter. Per-request KV is bounded at about prompt + head + window, so on Kaggle's ~1.26M-token pool many
more concurrent long attempts fit than with full attention. Accuracy runs (eval120 attempt 1) follow: W16k/K8k, W24k/K0,
full attention on the same build, W32k/K8k.
- 12:30 — 3090 lab matched-budget control (24 small outputs, W4A16): W16k+K8k 11/24 and W24k+K0 11/24 (discordant 3 vs 3);
  full attention 13/24; W32k+K8k 10/24; W16k+K0 8/24. Visible budget (~24k) matters, not the head. If GH200 arm (b) W24k/K0
  matches arm (a) on 172 outputs, drop the head: stock R-SWA + patches 3–11 is simpler to port to Kaggle.

### 2026-10-08 18:10 — why the memory-hole arm runs slower (user question)
Arm (a) W16k/K8k on the GH200 (vLLM 0.30, TRITON_ATTN, MTP-2, 16 streams): generation throughput 697 tok/s (server-log mean,
2,424 samples) vs ~760–780 for full-attention arms (tokens ÷ wall); MTP acceptance 2.37 (higher). **Attempts are 43%
longer: 100.6k vs 70.3k mean tokens on the same 164 finished outputs** (the 3090 lab saw +26% tokens per solve; the earlier
R-SWA runs also lengthened traces). With the middle of its reasoning hidden, the model re-derives. On the GH200 KV is not
binding at 16 streams, so this run shows only the costs. Kaggle verdict = solves per token (accuracy pending) × the
concurrency gain on L4. That gain needs a measurement: long attempts at 16 vs ~48 streams with the window, aggregate tok/s.
Run it if solves per token is within ~30% of full attention.
- 18:30 — **The lengthening is uniform across attempt lengths:** memory-hole/full ratio 1.50 (<30k, n=13), 1.40 (30–60k, 53), 1.48
  (60–90k, 53), 1.40 (>90k, 45). It is just as large on items that finish within the 24,576 visible budget, where nothing is
  hidden. Likely cause: the build (vLLM 0.30 vs the 0.29 baseline, TRITON_ATTN, or the patched Triton kernels), a numeric effect
  like fp16 SSM. **This matters for Kaggle too (our notebook runs vLLM 0.30, default backend).** GH200 queue v2 runs controls
  first: (d) full attention 0.30 + TRITON_ATTN, (e) full attention 0.30 + default backend (the Kaggle build), then W24k/K0 and
  W32k/K8k.
- 19:20 — **Arm (a) W16k/K8k final:** 56/172 vs 61 (paired −5, task-bootstrap 95% CI −20…+9); **17.12M vs 11.86M tokens, 306k vs 194k
  per solve**; 5 prompt-overflow errors, 4 capped; KV max 69.2% / mean 51.8% at 14 mean running. Whether the +44% tokens is the
  window or vLLM 0.30 is decided by arm (e) (0.30 default backend, full attention; started 19:13).

## 2026-10-08 19:50 CT — second answer per output (user: not 2 separate draws)

- **Mining the trace for free candidates fails.** In wrong attempt-1 traces, the gold grid appears among the reasoning's drafted grids in 1/76 (eval90, 0.29 model sampling) and 0/103 (chain eval120). Parser check: gold is found drafted in 19/41 and 23/64 correct traces (~40% recall), so the true rate is still ~2/76. When the 27B is wrong it had the wrong rule throughout; the alternative grids in its thinking are drafts of the same rule. Tagging candidates in the trace would not help unless the model is made to compute a different rule.
- **Bar to beat:** an independent 2nd draw adds 16/122 (eval90) + 1/50 (holdout30) new solves for 11.75M tokens = ~690k tokens per new solve (first attempts on unreached outputs: ~145k per solve with chaining).
- **Running:** `scripts/second_guess/replay_second_guess.py` replays the 167 chain eval120 attempt-1 conversations (reasoning kept) with a follow-up asking for a different interpretation and a different grid, capped at 16k, on the 0.30 Kaggle-build server (sharing arm (e)'s server, 4 requests). Scored by `score_second_guess.py`. Run dir `runs/second_guess_alt16k_chain3_eval120_vllm030_gh200_20261008`.

## 2026-10-09 01:10 CT — second guess result; vLLM 0.30 is not slower

- **Second-guess follow-up (full replay, 167 chain eval120 conversations):** 161 asked, 0 errors; 133 parsed, none equal to the first answer, 28 hit the 16k cap. **10 new solves of 97 wrong-with-answer** (136b0064/0, 247ef758/1, 291dc1e1/0, 53fb4810/0, 62593bfd/1, 88e364bc/0, 9385bd28/0, dd6b8c4b/0, e376de54/0, f931b4a8/1) for 1.30M follow-up tokens = **130k per new solve (task bootstrap 95% CI 80–275k)**. Cap is flat: 4k 4 solves/145k, 8k 7/134k, 12k 9/129k, 16k 10/130k.
- Comparison, eval120 chain first attempts by task size in Kaggle (smallest-first) order: smallest third 85k per solve, middle 159k, largest third 264k; independent 2nd draw ~690k. The follow-up beats first attempts on the outputs Kaggle does not reach.
- Implemented `--second-guess` / `--second-guess-max-tokens` (default 16384) in `scripts/direct_arm.py` (chain and single paths; fills attempt_2 only when it differs and the slot is empty or [[0]]; chain history excludes the follow-up). Mock-server test passed.
- **Arm (e), vLLM 0.30 default backend, full attention (the Kaggle build):** 61/172 vs 61/172 on 0.29, 11.98M vs 11.86M tokens, paired token ratio 1.010 (95% CI 0.966–1.060). **The 0.30 build is not slower.** The 1.44× longer attempts in the W16k/K8k memory-hole arm come from the memory-hole configuration (Triton backend or the window); arm (d), Triton full attention, separates the two. No version sweep needed for attempt length.
- Chain notebook (10-08 16:43 UTC) scored 36.94, equal to the fp32-SSM notebook.

## 2026-10-09 06:00 CT — arm (d): Triton full attention is normal length; submission

- **Arm (d)** (vLLM 0.30 + patches, TRITON_ATTN, no rswa_window, full attention), stopped by hand at 89/172 outputs:
  paired token ratio vs 0.29 **1.036 (95% CI 0.962–1.110)**; arm (e) on the same 89 outputs 1.038. (Its "−23 solves"
  counts the 83 unfinished outputs as unsolved; ignore.) <30k bucket 1.48 on n=12 (arm e: 1.34 on n=13): small-n.
  **The 1.4–1.5x lengthening of the memory-hole arm is in the R-SWA path**, not vLLM 0.30 or Triton. Exactness gate
  (A full / B W262k K0 / C eager / A12 vs D W16k-K8k) started 05:55 CT; window arms held until it is reviewed.
- **Submitted** the second-guess notebook 2026-10-09 08:57 UTC (03:58 CT) in the unused 10-09 UTC slot; canary
  03:16–03:56 CT passed all 8 checks (5 + 5 follow-ups, all distinct, all in the final submission; prefix cache 42.7%).

## 2026-10-09 06:45 CT — R-SWA exactness gate 1

- Trace 0934a4d8_0_a1; prefill = prompt + 30k reasoning (43,992 tokens); greedy 4096 tokens x2 per server. Greedy
  run-to-run identical on every server (4096/4096).
- **A (full) vs B (rswa_window 262144, K0): bit-identical** (prefill mean |d| 0.0000, max 0.000; greedy 4096/4096).
  **A12 vs D (W16k/K8k, prompt + 12k, nothing hidden): bit-identical.** The R-SWA kernel path (incl. MTP-2 decode)
  is exact when nothing is evicted.
- C (B + --enforce-eager): prompt-region logprobs badly off (mean |d| 0.35, max 26; reasoning part 0.015), greedy
  diverges at token 166: eager-only bug (rswa-cudagraph prefix-lens path); production uses CUDA graphs.
- **Correction:** the earlier "1.4x even on <24k outputs" was regression to the mean (arm e shows 1.34 in the same
  baseline-<30k bucket with no window). Against the mean of both full-attention runs, arm (a)/arm (e) = 1.21 (<24k,
  n=7), 1.16 (24-48k), 1.45 (48-80k), 1.47 (>80k). The lengthening sits where eviction happens.
- Next (queued after the second-guess replicate): gate 2, decode/prefill self-consistency past eviction (40k greedy,
  SA full / SD W16k-K8k MTP / SDn no MTP), then the two-answers eval120 arm. Window arms (W24k/W40k) stay held.

## 2026-10-09 08:45 CT — R-SWA gate 2: decode and prefill disagree after eviction

- Self-consistency (trace 0934a4d8 prompt → greedy 40k tokens → teacher-forced prompt_logprobs of the same ids),
  MTP-2 throughout (user: keep the speculative setting of every compared run), single stream:
  - SA (full attention): mean |decode − prefill| 0.007–0.021 in every 8k bucket, 2–4 tokens > 0.5.
  - SD (W16k/K8k): identical to SA through 24k (same tokens; nothing hidden before head 8k + window 16k). Then
    24–32k 0.019 (28 tokens > 0.5), 32–40k **0.070, p99 0.97, 165 tokens > 0.5, sum −888 decode vs −1192 prefill**.
- The divergence starts exactly where eviction starts and grows: after eviction, decode sees a different context than
  the prefill mask defines (definitional block rounding or a real misread). Consistent with arm (a)'s lengthening
  sitting where eviction happens and with the 3090 (int8 KV, ALIGN16) not lengthening.
- Loaded passes (15 filler streams) inconclusive: the batched greedy path fell into a repetition loop by ~16k.
- Sent to the lab session with candidates (block rounding vs exact-W mask; block reuse after eviction; chunked
  prefill eviction) and a request for the same selfcheck on the 3090 config. W24k/W40k arms stay held.
- GH200 now: two-answers eval120 arm (started 08:36 CT).

## 2026-10-09 08:50 CT — second-guess replicate (seed 2000)

- Same 167 chain conversations, same prompt and 16k cap, Kaggle build (0.30 default backend): 161 asked, 133 parsed,
  0 equal to the first answer, 27 at the cap; **6 new solves** (136b0064/0, 247ef758/1, 291dc1e1/0, 53fb4810/0,
  9385bd28/0, dd6b8c4b/0), all among seed 1000's 10; 1.32M tokens = 220k per new solve.
- Two-seed mean: **8 new solves per ~1.31M follow-up tokens ≈ 164k per new solve**: about equal to first attempts on
  the middle third of tasks (159k) and better than the largest third (264k, the ones Kaggle does not reach). Smaller
  than the first run suggested; still positive for the 10-09 submission. 6 outputs are fixed reliably, 4 were luck.

## 2026-10-09 09:05 CT — CORRECTION to gates 1 and 2 (lab)

- R-SWA protects each request's whole prompt (prefix lens = prompt_len). Every teacher-forced re-score in
  rswa_exactness.py sends prompt + reasoning/generated ids as the *prompt*, so it is **full attention by construction**.
  - Gate 1 "A vs B / A12 vs D prefill bit-identical": full attention vs full attention. Only gate 1's greedy-decode
    probe tested the R-SWA path, and with nothing hidden (4096 tokens < head+window): that part stands.
  - Gate 2 "SD decode/prefill disagree after 24k": R-SWA decode vs full-attention scoring of the same tokens, which
    must diverge once tokens are hidden. **Not evidence of a bug.** Withdrawn.
- Fix (lab's `scripts/lab/patch_rswa_prefix_max.py`, test-only): ARC_RSWA_PREFIX_MAX=N clamps the protected prefix to
  min(prompt_len, N) in both the KV manager and the Triton mask. Gate 2b (SDc: W16k/K8k, MTP-2, N=13,992 = this
  trace's prompt) queued after the two-answers arm; the lab runs the same check on the 3090 (int8/ALIGN16).
- Open question unchanged: is arm (a)'s 1.45x lengthening an eviction bug or the model's response to the hidden middle.

## 2026-10-09 12:30 CT — gate 2b: R-SWA is self-consistent; two-answers closed

- **Gate 2b** (SDc: W16k/K8k, MTP-2, ARC_RSWA_PREFIX_MAX=13,992 so the re-score masks as the decode did): decode vs
  clamped prefill past eviction = full-attention noise: 24–32k mean |d| 0.0122 (SA 0.0107), 2 tokens > 0.5 (SA 2);
  32–40k 0.0174 (SA 0.0206), 3 (SA 4). Same generated tokens as SD; the clamp was active (SD's unclamped re-score sum
  −789.7 vs SDc −764.8). **The R-SWA decode path is consistent with an independently masked prefill: no eviction bug
  on the GH200.** Arm (a)'s 1.43x is the model's response to the hidden middle (bf16, NVFP4). The 3090 selfcheck
  (int8, ALIGN16) is running in the lab; its W16k/K8k length ratio was 1.07 [0.89, 1.29] on 24 items.
- Consequence: the memory hole pays only if concurrency gains exceed the lengthening at equal accuracy. W16k/K8k:
  1.43x tokens, 56 vs 61 solves. Larger windows (lab: W40k/K0 best on the 3090) should lengthen less; the held
  W40k arm is now a fair measurement.
- **Two hypotheses up front (`--two-answers`), eval120, chain, 0.29 build:** attempt 1 **47**/172 (chain3 64), Answer 2
  adds 3 → 50 pass@2 at 9.22M tokens (184k per solve) vs chain3 + second-guess 74 (64 + 10) at 10.59M (143k per solve).
  Parsing checked: 166/167 responses labelled both answers; the gold grid appears anywhere in only 50 responses.
  Asking for two hypotheses before committing hurts the first answer. **Closed**; the post-hoc follow-up stays.

## 2026-10-09 14:45 CT — Kaggle L4x4 short bench (production server flags, 32 xhigh requests in flight)

- `jcole75/l4-memhole-concurrency-bench` v1 (12:50–14:40 CT, 1.81 h). **P2P is available** on Kaggle's 4x L4 (all
  pairs). tok/s per 10-min window, mean running:
  - full attention, default backend (= submission): 391 / 520 / 464; running 27 / 32 / 30; max KV 99.8%, up to 27
    waiting, 5 preemptions.
  - same with custom all-reduce on: 413 / 511 / 467 — **no gain; closed.**
  - memory hole W16k/K8k (Triton), 25 min: 362 / 476; KV 99.4% — too short to evict (eviction starts after 24k
    generated), so it behaves like full attention here.
- **The submission's server config fills the real KV pool by ~24k generated per stream at 32 in flight** (~0.9–1.0M
  live tokens vs the reported 1,263,057). Late in a hidden run (attempts 60–100k deep) only ~10–15 streams can be
  running; the rest wait or are preempted. This is the regime the memory hole targets.
- Full bench after the 00:00 UTC quota reset, rebuilt: 90 min full vs 90 min W16k/K8k at 32 in flight, plus full
  attention at 20 in flight (less preemption) for 75 min.
- 14:50 CT, lab (3090, int8 per-token-head KV, ALIGN16, SM86): R-SWA also self-consistent past eviction (sampled
  decode, clamped re-score: W16k/K8k 0.0115 / 0.0114 mean |d| at 24–32k / 32–40k vs full 0.0135 / 0.0209; greedy
  looped there too). Kernel and eviction cleared on both machines; the W16k/K8k length gap (3090 ~1.0x on 24 items,
  GH200 1.43x on 167) is model/quantization/noise.

## 2026-10-09 18:15 CT — W40k/K0 arm (GH200): no lengthening

- W40k/K0 (0.30 + patches, Triton, MTP-2, c16, eval120 attempt 1), stopped at 18:10 CT for ARC-3 with 159/172 outputs
  done (13 unfinished). Paired token ratio vs arm (e) **0.983** (vs base 0.996). By full-attention reference length:
  <48k 1.17 (n=40; W16k/K8k 1.16), 48–80k **0.99** (W16k/K8k 1.45), >80k **0.94** (W16k/K8k 1.46). Solves on the
  same outputs 57 vs 60 (noise). No KV waiting or preemption at 16 streams.
- Matches the 3090 (W40k/K0 median 0.87). **W40k/K0 is the L4 candidate**: ~45k KV per request vs 60–100k with full
  attention at depth, no length penalty. The full L4 bench tonight is now full vs W40k/K0 at 32 in flight, 150 min each.

## 2026-10-09 23:15 CT — GH200 memory-hole arms rescored at the production cap (102,400)

Lab request (its user's point): production caps completion at 102,400, so uncapped token ratios count tokens never
spent. Rescored on the 159 outputs all three arms share (tokens = min(len, cap); solved only if correct and ≤ cap):

| arm | uncapped tokens | capped tokens | capped ratio | solved uncapped | solved at cap | outputs over cap |
|---|---:|---:|---:|---:|---:|---:|
| full attention (e) | 11.18M | 10.61M | 1.000 | 60 | 60 | 27 |
| W16k/K8k (a) | 15.89M | 12.05M | 1.135 | 54 | **44** | **70** |
| W40k/K0 | 10.99M | 10.52M | 0.991 | 57 | 57 | 19 |

- At the cap W16k/K8k's cost moves from tokens (1.43× → 1.135×) to **lost solves (44 vs 60)**: 70/159 outputs run past
  102k, and 10 correct answers are among them. Its L4 break-even stays ≈ 1.135 × 60/44 ≈ 1.55× aggregate tok/s.
  Capped ratio by full-attention length: <48k 1.29, 48–80k 1.26, >80k 1.02 (the cap binds there).
- **W40k/K0 is clean at the cap**: 0.991× tokens, 57 vs 60 solves, fewer cap-outs than full attention (19 vs 27).
  Break-even ≈ 1.0× aggregate tok/s. It stays the L4 candidate; the fixed-concurrency bench (full n12 / W40k n20 /
  W16k-K8k n26) decides.
- Differs from the 3090 (where W16k/K8k at 102.4k lost ~1–2 extra cap-outs on 24 items): on the GH200 the
  lengthening is concentrated in 48–100k attempts, which is where the cap bites.
- 23:35 CT, panel subset (lab's 24 smallest-task outputs, cap 102,400): full 49.9k mean / 15 solved / 0 cap-outs;
  W16k/K8k 60.2k (1.075×) / 8 / 3; W40k 48.6k (0.965×) / 11 / 1. The GH200's 1.43× (uncapped) and 1.135× (capped)
  on all 120 tasks come from the larger tasks (48–100k attempts); on small tasks the lengthening matches the 3090.
  Item mix, not hardware. Panel solves are single-attempt n=24 noise beyond "W16k/K8k loses some".
- 2026-10-10 00:10 CT, lab 3090 second seed (24 items × 2 seeds, W16k/K8k vs full): paired token ratio 1.04
  [0.91, 1.18]; at the 102,400 cap 20/48 vs 23/48 solved, 7 vs 3 cap-outs. Matches the GH200 panel subset
  (1.075×, 3 vs 0 cap-outs). **Closed: the memory-hole lengthening grows with task size; both machines agree.**

## 2026-10-10 05:00 CT — Kaggle L4x4 full bench: the production config thrashes from ~20 min

`jcole75/l4-memhole-concurrency-bench` v2 (19:05–03:47 CT), production flags, 32 xhigh requests in flight, 150 min
per config, same prompt order. Per-10-min generated tok/s (mean running; preemptions in the window):

| window | full attention (= submission) | W40k/K0 (Triton) | full + 32 GB host KV tier |
|---|---|---|---|
| 10–20 | 524 (32; 0) | 484 (32; 0) | 521 (32; 0) |
| 20–30 | 363 (30; 7) | 444 (31; 4) | 420 (30; 7) |
| 40–50 | 231 (24; 42) | 277 (23; 4) | 318 (22; 4) |
| 60–70 | 158 (19; 10) | 235 (21; 3) | 262 (18; 6) |
| 90–100 | 167 (17; 123) | 344 (24; 4) | 275 (18; 15) |
| 120–130 | 244 (20; 66) | 365 (29; 12) | 365 (25; 25) |
| 140–150 | 316 (26; 133) | 419 (32; 3) | 371 (26; 17) |
| **total 150 min** | **2.38M tokens, 575 preemptions, 28 done** | **2.99M (+26%), 102, 36 done** | **2.95M (+24%), 156, 34 done** |

- Full attention at c32 reaches 100% KV at ~20 min (real pool ~0.95M tokens) and spends the remaining 130 min
  preempting and recomputing; mean running falls to 15–19 and tok/s to 160–240. **This is what every submission since
  v030 has been doing for most of its 27B phase.** Median finished attempt 64.8k tokens.
- W40k/K0 bounds per-request KV at ~45k, so after the dip (40–60 min, before the window binds) it recovers to 300–420
  tok/s with ~5–12 preemptions per window. W16k/K8k was not run (cap-out cost; see 10-09).
- The native host-RAM KV tier (vLLM 0.30 `--kv-offloading-size 32 --kv-offloading-backend native`; Kaggle has 188 GB
  RAM) turns recompute into reloads: +24% tokens, 156 vs 575 preemptions. Two server flags, no model change.
- Clean windows (0 preemptions, no recompute): only 10–20 min, where nothing binds yet: 524 / 484 / 521 (Triton ~8%
  slower at shallow depth). The lab's fixed-concurrency bench (full n12 / W40k n20 / W16k-K8k n26) runs after today's
  canaries and will show whether simply running fewer streams beats both.
- Custom all-reduce: no gain (10-09 short bench). P2P available. Kaggle RAM 188 GB.
- Action: tonight's submission candidate is the long-27B notebook + the host tier (`server_extra_args`), canary chained
  after the long-27B canary v2 (v1 failed on the NVARC repair-specification dict; fixed). W40k needs the patch scripts
  inline in the notebook; built next if the fixed bench confirms it.

## 2026-10-10 08:40 CT — Kaggle queue: official cause and new rules (discussion 747515)

- Staff: "very high submission volume using L4s"; capacity added, demand still exceeds it. Submissions now run in a
  separate larger pool from save/interactive runs (why canaries start at once while submissions queue 15–30 h).
- Runs that queued >15 h were wrongly marked "Kaggle Error" and have been re-scored automatically (our 10-08 01:03 UTC
  entry: ERROR → 38.61). **Never resubmit on error.** Watchers made observe-only.
- **One pending submission per team at a time.** A >24 h queue can cost a day's slot by itself. Our 10-09 08:57 UTC
  entry (second guess) is at 27 h pending; the 10-10 11:56 UTC entry (long 27B + host tier) was accepted behind it.
- User's hypothesis: a change in L4x4 quota accounting (this cycle bills ~1 quota-h per kernel wall-hour, not 4) would
  multiply everyone's L4x4 allowance and could be part of the demand spike; the 10-01 ARC Prize Qwen3.8 post (every
  team moving to 12 h 27B runs) is the other obvious driver. Kaggle has said nothing about quota.

## 2026-10-10 08:50 CT — Kaggle quota: fixed bench cancelled; next candidate from GH200 evidence

- Quota (user's Session-options panel + ARC-3's `kaggle quota`): 34:14 used at 08:12 CT, 35:27 at 08:40, with my L4x4
  bench and ARC-3's single-GPU kernel running. Combined burn 2.2–2.6 quota-h per wall-hour across three windows; the
  L4x4 multiplier is therefore between 1× and 4× (≈1.5× if ARC-3's kernel is 1×). The user, who has long seen 4×,
  says the meter may lag; left unresolved until a single-kernel window is read. **The 60 h must last 7 days.**
- **Fixed-concurrency bench cancelled by the user at 08:46 CT** (1.9 h in; outputs lost by design). My two benches since
  the reset cost roughly 25–30 quota-h; that was the wrong spend under a weekly budget. From here: one submission
  canary per day on Kaggle, nothing else; ARC-3 likewise trims to ~0.7 h/day plus at most one 4x25.
- vast.ai: no 4×L4 offers at all (one 2×L4 at $0.67/h); credit $9.30. So no off-Kaggle L4x4 throughput bench either.
- **Candidate for 10-11 built without a new bench:** long-27B + host tier with `max_num_seqs` and `direct_concurrency`
  32 → 16 (`...-offload-n16-v030`). Evidence: Kaggle c32 fills the real pool at ~20 min and thrashes; GH200 arm (e)
  (full attention, 43 GB KV ≈ Kaggle's 47 GB) ran 16 streams at 60–100k depth with 0 preemptions; vLLM admits to the
  ceiling at shallow depth. Early loss (fewer than 32 streams in the first ~20 min) is small; the tier covers residual
  preemption. Canary ~0.7 h tomorrow morning, submit once today's entry finishes (one pending per team).
- 08:55 CT: the cancelled fixed bench's first config survived in the kernel log. **Full attention, n=12 (in-flight =
  max-num-seqs), 90 min:** 300–328 tok/s in every 10-min window, 12 running throughout, 0 preemptions, max KV 64%,
  17 attempts finished (11.3/h). Versus the c32 shared-ceiling arms (150 min): full 264 tok/s avg / 11.2 finished per h;
  full + tier 328 / 13.6; W40k 332 / 14.4. So n=12 removes the thrash but under-uses the pool (KV 64%); the optimum is
  above 12, which supports the n=16 + tier candidate. Results saved under
  `/media/jcole75/8T/arc2026-runs/kernels/l4_memhole_bench_20261009/out_fixed_cancelled/`.
- 09:05 CT, lab's L4x4 throughput model from the two clean points (n=12 deep 308 tok/s; c32 shallow 524): aggregate ≈
  n / (0.0256 + 0.0011 n) → n=16 ~370 (+20%, KV ~85%), n=18 ~395 (+28%, KV ~96%), n=20 ~420 (KV ~107%, tier-dependent).
  Decision: n=16 + tier for 10-11 (safe, above the c32 tier/W40k averages); n=18 + tier is the next step if 10-11 runs
  clean (0 preemptions in the hidden run would show in the receipts).

## 2026-10-10 09:30 CT — OPSD feedback screen, 3090 pass 1 (lab)

- Replay of the 97 wrong first answers from the chain3 eval120 run with privileged feedback (which cells are wrong),
  16k cap, W4A16 on the 3090: 21 histories did not fit 140k; of 76 answered, **19 fixed (25%)**; 49 hit the cap, and
  19 of the 27 that finished were fixed (70%). 13.4k tokens per follow-up, 54k per new solve. 7 of the 19 overlap the
  unguided second guess's 10 (seed 1000), so feedback adds ~12 at this cap.
- Pass 2 at 65,536 on the 70 capped/errored items runs on the 3090 (~10 h); the GH200 replay (65k cap, queued after the
  temperature arm) covers the 21 long histories.
- Reading (Tufa's predictive law, arXiv 2605.30070): a large plain-vs-privileged gap predicts a self-distillation/RL
  gain. This is a large gap. Fine-tuning stays deprioritized (user, 10-08) pending the full-cap numbers.

## 2026-10-10 09:50 CT — W32k/K0 arm: no lengthening, but accuracy drops. Memory hole: 40k is the floor

W32k/K0 (0.30 + patches, Triton, MTP-2, c16, eval120 attempt 1, 167/172 outputs in 5.5 h). Paired with arm (e):
token ratio **1.015** (by full-attention length: <48k 1.20, 48–80k 1.02, >80k 0.98); **solves 47 vs 61** (−14, outside
the ±13 one-run band). At the 102,400 cap on the 159 outputs shared by all four arms:

| arm | capped tokens | ratio | solved | over cap | solves per M tokens |
|---|---:|---:|---:|---:|---:|
| full attention (e) | 10.61M | 1.000 | 60 | 27 | 5.65 |
| W40k/K0 | 10.52M | 0.991 | 57 | 19 | 5.42 |
| W32k/K0 | 10.77M | 1.015 | **47** | 26 | 4.36 |
| W16k/K8k | 12.05M | 1.135 | 44 | 70 | 3.65 |

- Accuracy falls with the visible budget (24k: 44, 32k: 47, 40k: 57, full: 60); W16k/K8k additionally lengthens. 40k is
  the smallest window that holds accuracy, and even it is −3 (noise, but not a gain).
- Solves/hour on Kaggle (lab's throughput model): full n16 + tier ≈ 370 tok/s × 5.65 ≈ 7.5/h; W40k at its fit (n≈20,
  ~420 tok/s, unverified) × 5.42 ≈ 8.2/h. **At most ~+10%, within the accuracy noise, and it needs the patch stack inlined
  in the notebook plus a Kaggle throughput check we have no quota for.** Decision: park the memory hole for Kaggle;
  n16 + tier is the production path. Re-open only if quota allows a W40k n20 Kaggle check and a second W40k seed.
- Lab (10:00 CT): no config artifact in the W32k arm (same script and variant maker as W40k). Nuance: 47 vs 57 (W32k vs
  W40k) is inside the ±13 one-run band; the robust reading is the monotone trend 44 / 47 / 57 / 60 with the visible
  budget, W16k/K8k clearly worse, W40k ≈ full within noise. Only a W40k second seed would say whether 57 was lucky.
  Both sides closed the memory hole for Kaggle this week.

## 2026-10-10 16:25 CT — temperature 0.6 closed; feedback screen (GH200, full read)

- **Temperature 0.6** (chain eval120 attempt 1, 0.29 build, otherwise chain3's settings): 52/172 at 9.38M tokens
  (180k per solve) vs chain3's 64/172 at 9.29M (145k). Worse at equal tokens; the model's default (1.0, top-k 20,
  top-p 0.95) stays. Closed.
- **OPSD feedback screen, GH200** (Kaggle build, 65k cap, 16 streams, all 161 histories): 97 asked (1 error), 90 parsed;
  **44 of 96 wrong first answers fixed (46%)**; 2.06M follow-up tokens, 21.5k per follow-up, **47k per new solve**; 6 hit
  the 65k cap. With the first attempts that is 64 → 108/172 when told which cells are wrong. The 3090's 16k pass found
  19/76 (70% of those that finished); the gap is large and robust across machines.
- Next experiment (queued for the GH200 after ARC-3's reservation): self-verification follow-ups that use the feedback
  we do have on hidden data, the training pairs: apply the rule to each training input, compare with the given output,
  fix the rule if any differ, else give the best alternative. Replayed on the saved conversations at a 32k cap, against
  the current second guess (8/97 two-seed mean at 16k).
- 17:30 CT, lab 3090 final (W4A16, cell-level feedback, all passes): **37/97 fixed (38%; 58% of the 64 that finished)**,
  ~24k tokens per follow-up; 33 could not finish on the 3090 (65k cap or 140k context). Consistent with the GH200's
  44/96 at full context. Lab fixed a token-counting bug in replay_second_guess.py (/tokenize drops assistant
  reasoning_content); new optional --context-tokens flag. Verification variants (verify / verify_alt / alt at 32k) run
  on the GH200 after ARC-3's reservation.

## 2026-10-10 20:10 CT — prompt-optimization fork ("prompt opt" session): no 27B change

See docs/experiments/prompt_opt_20261010.md. An "efficient" prompt paragraph cut proxy-model tokens 26–58% at equal
solves (Codex gpt-6.1-sol low, Haiku 5.5), but the 27B at xhigh ignores it: on 36 eval tasks / 51 outputs, efficient 20
solves at 2.66M vs chain3 24 at 2.76M (the 16:11 GH200 run). Offline simulation over chain3 + both second-guess
replays: every cap or gate saving >10% loses solves (96k + SG 8k: 69 vs 74 at −8.8%; 64k: 59 at −22.6%); early exit
at the first final grid saves ~2%. Formats: digit rows, compact JSON and grid-only answers all lose on proxies; spaced
JSON stays. Chaining (−21.7%) remains the only 27B token cut past 20%. **Keep chain + second guess; no prompt change.**

## 2026-10-10 23:00 CT — learned selector (Codex task C2): NO-GO

Label-free slot scorer trained on the GH200 runs (features from records/traces; NVARC KGMon where present), nested
task-level CV: 72.5/172 solves vs 74/172 for the current direct-first rule, −0.87 pp, 95% CI [−3.49, +1.72].
NVARC evidence covers only 30/120 tasks. Report: docs/experiments/task_c2_selector_20261010.md (commits 02278b9f,
8525ca36). Closed: with two slots and two 27B candidates there is nothing to reorder; a selector only matters when a
third candidate exists, and the data does not show it beating direct-first.

## 2026-10-10 23:15 CT — teacher pilot (Codex task C5): 44/50 verified targets

Codex (gpt-6.1-sol) solved 50 ARC-AGI-2 training tasks the 27B had failed: standalone explanation + Python program +
predicted grid, host-graded (program reproduces every training pair; grid matches the training-split solution).
**44/50 verified (88%)** at ~2,550 generated tokens per target, ~40 minutes. Report
docs/experiments/teacher_pilot_20261010.md; targets under /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/
(not in git). Expansion to the remaining 112 eligible tasks launched (C5b). These are the SFT/OPSD targets for C1:
hard tasks (the 27B failed them) with verified solutions, which the 10-05/10-07 LoRA attempts never had.
- 23:40 CT, C5b: **103/112** more verified targets → **147 merged** (all_verified_targets.jsonl + manifest with row
  hashes under /media/jcole75/8T/arc2026-runs/teacher_pilot_20261010/), 236k generated tokens, 15 failures listed in
  docs/experiments/teacher_expand_C5b_20261010.md. Next: C1 trains on these (teacher distillation) alongside the
  OPSD self-corrections; the adapter proof-of-effect check gates everything.

## 2026-10-11 01:10 CT — second-guess entry scored 34.03: the follow-up displaced NVARC from slot 2

- 10-09 08:57 UTC entry (chain + second guess, direct_attempts 1): **34.03**, vs 36.94 and 38.61 for the fp32/chain
  notebooks (same 27B settings, NVARC's top answer in slot 2). Rerun noise is ~±2; this is a 3–4.6 point drop.
- Cause (most likely): the direct-first merge orders [27B answers..., NVARC answers...] and keeps the first two
  distinct grids. With `--second-guess`, the 27B's attempt_2 is the follow-up grid, so slot 2 = follow-up and NVARC's
  top answer is dropped on every output the 27B answered. The eval120 replay measured the follow-up (+8/97 of wrong
  first answers) against *nothing*, never against NVARC's answer, which is right on more of those outputs (NVARC alone
  scores ~28–30 on the hidden set). Secondary: direct_attempts 2 → 1 removed late second draws, if any ran.
- Fix: slot order [27B first answer, NVARC top answer (if distinct), 27B follow-up, NVARC second]; the follow-up fills
  only holes and duplicates. Applied to the 10-11 candidate (rebuilt, canary re-queued). The pending 10-10 entry
  (long 27B + tier) still carries the displacement, so its score will read low by the same amount.
- Lesson: every slot-2 change must be measured against what it displaces (NVARC's answer), not against an empty slot.

## 2026-10-11 06:50 CT — fp8 KV cache holds accuracy (H100 arm)

Kaggle build (vLLM 0.30 + patches), `--kv-cache-dtype fp8 --attention-backend TRITON_ATTN`, MTP-2, fp32 SSM state, c16,
eval120 attempt 1 on the 1x H100 SXM (147/172 outputs within the 30,000 s deadline; the H100 + Triton + fp8 decode ran
at about half the GH200's pace). Paired with arm (e) on the 147 outputs: **tokens 1.004× (capped 1.003×), solves 55 vs
57, cap-outs 23 vs 24.** No accuracy or length cost. Reported KV pool with fp8: 1,050,091 tokens on 36 GB (vs ~580k
bf16-equivalent), i.e. about 2× capacity. **GO** for the 10-12 candidate: 24 streams + fp8 KV (drafter pinned via the
speculative config) + host tier + slot-2 fix; canary pushes now, submission on the 10-12 UTC day if clean.

## 2026-10-11 08:10 CT — verify_alt on the 3090 (lab): no better than the plain second guess, far costlier

W4A16, 32k cap, seed 3000, the 97 wrong-first conversations (83 fit the 140k context): **8 new solves**, 46 hit the 32k
cap, 37 finished (8 right, 1 repeat). 23.3k tokens per follow-up, **242k per new solve**, vs the plain second guess's
10 / 6 at 16k (~130–220k per new solve). Training-pair verification does not help the 27B at xhigh: the cap binds
before the check completes. With NVARC's top answer as the slot-2 bar, no follow-up variant earns tokens; the H100's
32k replays (verify / verify_alt / alt) will confirm with full context. Lab's low-effort panel arm started 08:03 CT.

## 2026-10-11 10:15 CT — direct low effort, eval120 (GH200): closed

Kaggle build, --effort low, uncapped, c16, 167 outputs in 3,839 s: **13/167 solved alone** (ARC Prize: 19/120 tasks at
low), **union with xhigh 63 vs 61** (low-only 2), 4.93M tokens = 29.5k per output ("low" is not short on this model),
**2.47M tokens per low-only solve**. A fresh low-effort pass adds almost nothing on top of xhigh; the 8-task gap in
ARC Prize's per-task data was run-to-run variance. Closed. The 27B's second-answer options are now all measured
against NVARC's slot-2 bar: none earns tokens; slot 2 stays NVARC's with the follow-up as hole-filler. GH200 handed to
ARC-3 at 10:09 with no idle gap.
- 10:40 CT caveat (lab's check): in the low-effort arm **109/167 outputs ended with finish=stop and empty content** (EOS
  inside the think block, no answer); only 56 produced a grid (13 right, 23% of answered, in line with ARC Prize's
  22.8% at low). Recovering the last grid from the truncated reasoning adds 0 correct. So "low alone = 13/167"
  understates low, but the union (+2 over xhigh) and the closure stand. Low effort on this model/serving stack is
  partly broken (EOS mid-think), not just weak; keep xhigh everywhere. The lab's low-draft + xhigh verify_alt idea gave
  0 new solves: closed.

## 2026-10-11 13:15 CT — H100 follow-up replays at 32k (full context): all follow-up variants closed

Chain3 eval120 conversations, Kaggle build on the H100, 32k cap, seed 3000, 97 wrong first answers:
- plain second guess ("alt") at 32k: **7 new**, 9.2k tokens per follow-up, 211k per new solve (16k: 10 / 6 at
  ~130–220k). The cap does not matter for the plain follow-up (3 cap hits at 32k).
- verify_alt (training-pair check, else alternative): **7 new**, 22.3k per follow-up, 513k per new solve, 45 cap hits.
- verify (check and repeat if consistent; 61 traces before it was cut): 0 new, repeated the first answer 44/44 times.
Same picture as the 3090. **Closed:** the second guess stays as the hole-filler at 16k; no verification wording helps.
C1b's gate 1 (two-row overfit + adapter proof) completed on the H100 at 13:09 CT; training follows.
- 2026-10-11 16:00 CT — **C1b LoRA gate 4: 0/172 solves, diagnosed as a target-format artifact, not a model failure.**
  Rows were `<think>{teacher's explanation paragraph}</think>{grid}`; the served adapter produced 72–140 completion
  tokens per output and a parseable grid on 141/172, all wrong. Lesson: conclusion-only think blocks teach the 27B to
  skip reasoning. C1c now builds hint-distilled targets (own reasoning written with the explanation as a hint, hint
  removed from the training prompt) and reruns the gates with a completion-length pre-check. H100, launched 15:58 CT.
