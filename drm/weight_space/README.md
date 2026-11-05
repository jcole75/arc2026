# Weight-space programming experiments (2026-11-03)

Prompt: the OfficeChai write-up of an MIT CSAIL "weight-space programming" post
(a frontier model reads, writes and repairs network weights directly instead of
training them). The article gives no method details, code or paper link. Two
questions were tested on the RTX 3090:

1. Can a minimal ARC solver be **written** directly in weights, with no training?
2. Can the trained width-2048 DRM be **improved** by editing its weights without gradients?

Run artifacts: `/media/jcole75/8T/arc2026-runs/wsp_weight_space_20261103/`.

## 1. Hand-written transformer (`handwritten_arc_transformer.py`)

The file is a plain residual transformer: embedding, then 6 blocks (multi-head softmax attention plus ReLU MLP),
then a linear readout. Every weight is set analytically, and nothing is trained. The forward pass has
no task logic. In context, the model:

- block 1: looks up, for 41 index-map rules (8 D4, 15 tilings, 15 up-scalings, 3 mirror
  tilings), which input cell each output cell comes from, and what output size the rule predicts;
- block 2: one attention head per rule copies that source cell's color (a null token absorbs
  out-of-range cells);
- block 3: one head per rule estimates the color map P(out color | source color) from demo cells;
  the MLP scores per-cell disagreement and output-size mismatch;
- block 4: global attention averages each rule's error over all demo output cells;
- blocks 5–6: the first rule with zero error wins. The model then writes the mapped color, keeps the
  color when it never appeared in the demos, and writes pad outside the predicted grid.

Size: 152.6M dense weights, of which **97,350 are nonzero**. Residual width is 6,362.

| Set | Items | Answered | Correct |
|---|---:|---:|---:|
| ARC-AGI-2 evaluation | 172 | 0 | **0** |
| ARC-AGI-1 evaluation | 419 | 1 | 1 |
| ARC-AGI-2 training | 1076 | 23 | 22 |

These numbers equal those of the plain-Python reference checker in `family_ceiling.py`, so the
weights implement that program exactly. The ceiling is set by the rule library, not by the
weights: no ARC-AGI-2 evaluation task is an index-map + color-map rule. Writing weights by hand
works, but it only reaches rules simple enough to write down, and ARC-AGI-2 evaluation tasks are not.

## 2. Gradient-free edits of the trained width-2048 DRM (`build_edit_arms.py`)

- Source: holdout30 TTT-5k model `drm_w2048_ttt5k_20260808/step_5000` (103.4M params).
- TTT base: `w2048_edit_elastic_anchored_headtohead_20260801/step_1600000.ckpt`.
- The local eval reproduces the documented AIRV-32 score exactly: **pass@2 0.1722** (9/50 queries).

What TTT changed in the weights: the recurrent-block matrices moved by 13–18% in relative norm. The
change is **not** low rank: 90% of delta energy needs 300–520 of 2,048 singular directions, which is
close to the base weights' own spectrum.

Diagnosis before editing: the voted top-1 output shape is right on 44/50 queries, and all 6 misses
are on shape-changing tasks. Failures are therefore in content, and there is no single
loop-like failure mode for a targeted direction edit.

### Arms

- `alphaXXX`: base + α·Δ_TTT, with α = 0.5, 1.25 or 1.5
- `deltarankR`: Δ truncated to rank R = 64 or 256 in each block matrix
- `deltatop20`: top 20% of Δ entries by magnitude
- `laser_l1down_r256`: rank-256 LASER on the layer-1 MLP down-projection
- `soup_mc50`: 50/50 average with the separate full-eval TTT run (`w2048_post_ttt_20260810/matched_control/step_6250`)

Holdout30 has 50 queries. Scores are the evaluator's task-weighted pass@k.

| Arm | 1-view exact (/50) | AIRV-8 pass@1 | AIRV-8 pass@2 | AIRV-8 pass@9 |
|---|---:|---:|---:|---:|
| **control (unedited)** | **4** | **0.156** | **0.156** | **0.172** |
| deltarank256 | 4 | 0.106 | 0.139 | 0.172 |
| soup_mc50 | 2 | 0.111 | 0.111 | 0.128 |
| alpha125 | 3 | 0.078 | 0.106 | 0.122 |
| laser_l1down_r256 | 3 | 0.028 | 0.056 | 0.156 |
| alpha050 | 1 | – | – | – |
| alpha150 | 1 | – | – | – |
| deltarank64 | 1 | – | – | – |
| deltatop20 | 2 | – | – | – |

**No gradient-free edit beat the unedited model.**

- The TTT direction is sharply tuned: α = 1 beats 0.5, 1.25 and 1.5.
- Rank-256 compression of the TTT update (about 1/8 of full rank) keeps the AIRV-8 coverage
  (pass@9 is the same) but loses ranking (pass@2 0.139 vs 0.156). It is a storage option, not
  an improvement.
- The soup with an independent TTT run has the highest cell accuracy (0.855 vs 0.843) but fewer
  exact grids. Averaging two TTT solutions blurs them.
- The evidence is one fixed AIRV seed on 50 queries. Differences of one or two queries are
  within noise. The direction, though, is consistent: every arm is at or below the control.

## The primary source, and how these runs compare

The OfficeChai article covers **"Sparks of Weight-Space Programming"** by Rikiya Takehi, Jayden Teoh,
Alex Zhang and Omar Khattab (MIT CSAIL), published 2026-11-02 as a blog report, not a paper:

- report: <https://rikiyat.github.io/blog/weight-space-programming/>
- prompts, logs and weight diffs: <https://github.com/RikiyaT/lm_understand-logs>
- edited Qwen checkpoint: <https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming>

There is no arXiv ID; the alphaXiv page reposts the blog.

Their method: GPT-6 Astra runs through `codex exec` with every built-in tool off. Small networks
(up to 172k weights) are pasted as text. For larger ones (Go, 1.48M; Qwen3.5-0.8B), Astra gets a
sandboxed Python kernel with `load(name)` / `save_edit(name, tensor)` plus a fixed budget of
forward passes (10/25/50), each returning graded generations and optionally activations. It
iterates hypothesis → edit → paired measurement, and the prompt says to keep an edit only when the
gain clearly beats its standard error on problems not used to choose it.

| Their experiment | Closest run here | Match |
|---|---|---|
| Exp 5/6: write MinAtar / Go policies from rules, starting from zero weights (Go: one 336-line Python script, layer by layer) | Section 1: hand-written ARC transformer | Same idea: rules compiled into weights by a script. On ARC-AGI-2 eval no simple rule applies, so the result is 0. |
| Exp 8: diagnose Qwen's reasoning loop, then remove one direction in the `mlp.down_proj` of layers 15 and 19 (131k weights, 0.016%) with a 50-pass budget | Section 2 | **Not a reproduction.** Section 2 swept fixed recipes (task-vector scaling, rank truncation, LASER, soup). It did not run an iterative agent with a forward-pass budget that hunts for a failure direction. |

Their own limits fit what we see on the DRM. The 10- and 25-pass Qwen runs barely moved the
token-limit rate, and Gemma 3 270M did not improve at any budget. In their words, editing "could
remove an obstacle that hid an ability, but it could not add an ability the model lacked." The
DRM's holdout30 limit is coverage: the correct grid is among the AIRV-32 candidates for 10/50
queries, and ranking costs only one query (pass@2 0.172 vs pass@32 0.183). Output size is right
on 44/50 queries, and the DRM has no looping analogue. A faithful Exp-8-style attempt would need
an obstacle like that to remove first.

## Diagnosis first, as in their Exp 8 (`trajectory_diagnosis.py`)

Their Qwen edit worked because it targeted one diagnosed obstacle that hid an existing ability.
Before writing any further edit, I looked for an obstacle like that in the DRM. Every view's
prediction at each of the 16 denoising steps was saved (`eval_trajectory_mode=all`, AIRV-8).

| | holdout30, TTT-5k | full ARC-2 eval (120 tasks), full-eval TTT (`matched_control`) |
|---|---:|---:|
| pass@2 / pass@9 | 0.156 / 0.172 | 0.008 / 0.036 |
| correct views at step 1 → step 16 | 30 → 31 (of 480) | 15 → 13 (of 1,632) |
| views correct at some step but not the final one | 10 | 12 |
| tasks with a correct view: final step / any step | 7 / 7 | 6 / 10 |
| AUC for view correctness: `q_head` confidence / token probability | 0.82 / 0.50 | 0.89 / 0.80 |

- **No loop or drift.** The number of correct views is flat across the 16 steps, so later steps
  do not destroy answers the model found. Views that lose a correct grid are balanced by views
  that gain one. On holdout30, intermediate steps add no task. On full-120 they add 4 tasks at
  the oracle level, but an earlier study (RESULTS_2026_WRITEUP, "harvesting every intermediate
  denoising grid") found that ranking such candidates is the hard part.
- **Ranking is not broken.** The 2×2048 `q_head` used to break vote ties already separates
  correct views well (AUC 0.82–0.89). No single direction in it is obviously miscalibrated.
- **Output size is not the problem.** The holdout30 top-1 output size is right on 44/50 queries.
- The limit is **coverage**: correct grids appear in only 7/30 holdout30 tasks and 4–10/120 full-eval
  tasks. The paper's Gemma 3 270M follow-up was in the same regime (no hidden ability, no
  gain from 50-pass editing), so I did not spend a forward-pass budget on blind edits.

Note: the full-eval model scores 0.8% pass@2 at AIRV-8 versus a documented 4.03% at AIRV-32. Its
pass@9 is 3.6%, so most of the gap is vote ranking with only 9 views, not a configuration
error. The holdout30 model reproduces its documented AIRV-32 score exactly.

## Follow-up: fewer denoising steps, more views (speed, not a weight edit)

The flat trajectories suggest that most of the 16 denoising steps add no accuracy. This was
tested with the denoising step count reduced and the saved compute spent on more AIRV views
(`arch.diffusion_num_inference_steps=S`, same checkpoints, same seed, RTX 3090, batch 96).

holdout30, TTT-5k model (50 queries; evaluator task-weighted pass@k):

| steps × views | step-views per query | pass@1 | pass@2 | best pass@k | wall time |
|---|---:|---:|---:|---:|---:|
| 16 × 9 | 144 | 0.156 | 0.156 | 0.172 | ~10 min |
| 16 × 33 (documented protocol) | 528 | 0.172 | **0.172** | 0.183 | ~35 min est. (50 min while sharing the GPU) |
| 4 × 33 | 132 | 0.172 | **0.172** | 0.183 | 8.0 min |
| 2 × 65 | 130 | 0.172 | **0.172** | 0.183 | 7.7 min |
| 1 × 129 | 129 | 0.128 | 0.161 | 0.172 | 7.6 min |

Full ARC-AGI-2 evaluation (120 tasks, 172 queries) with the full-eval TTT model
`w2048_post_ttt_20260810/matched_control/step_6250`. That model was adapted on all 120 ARC-2 eval
tasks plus ARC-1.5 hard100, about 450 support examples per task versus about 2,700 for holdout30
TTT-5k, which is why it is weaker. Wall times are measured on the 3090 at batch 96:

| steps × views | pass@2 (task-weighted) | queries correct in top 2 (/172) | queries with a correct candidate | wall time |
|---|---:|---:|---:|---:|
| 16 × 9 | 0.83% | 1 | 6 | ~40 min |
| 16 × 33 (local, same suite) | 4.44% | 7 | 10 | 103.6 min |
| 4 × 33 | 3.61% | 6 | 11 | 26.8 min |
| 2 × 65 | **4.86%** | **8** | **12** | 26.7 min |

The documented 16 × 33 run on a combined ARC-1.5 + ARC-2 suite scored 4.03% pass@2 and 5.69% pass@32.

- The speedup is not a batch-size effect. Every run used batch 96, and wall time tracks
  batches × denoising steps at about 6–7 s per batch-step, plus about one minute of model load.
- With equal views, the denoising steps beyond the first two add little: 16 × 33 and 4 × 33 give
  the same coverage. Spending the same compute on more views raises coverage (holdout30 9 → 10
  queries; full-120 6 → 12 versus 16 × 9).
- At about 1/4 of the wall time, 2 × 65 matches or beats 16 × 33: one more top-2 query and two more
  covered queries on full-120, and a tie on holdout30. These are one-seed counts, so a difference
  of one or two queries is within noise.
- One step is worse at ranking (holdout30 pass@1 0.128 versus 0.172), so 2 steps is the safe floor.

## TTT cohort size × fast inference (W1280 step-1.6M, 2026-11-03/04)

The goal was the best end-to-end top-2 from the DRM. The model is W1280 `w1280_eos1_switchback/step_1600000`.
Saved per-cohort TTT checkpoints were re-inferred with `cohort_fast_inference.py`, which builds
an N-view suite of each cohort's own tasks and evaluates the cohort's final checkpoint with
`arch.diffusion_num_inference_steps=S`. TTT weights are therefore identical across the inference
arms in each block. The metric is exact test outputs in the top 2.

holdout30 (50 queries):

| TTT | inference | top-2 /50 | correct grid in pool |
|---|---|---:|---:|
| 3-task cohorts × ≤1,750 steps, batch 12 (drm569 recipe; original run scored 10/50) | 16 × 9 (re-run, new seed) | 8 | 10 |
| same checkpoints | 2 × 65 | 8 | 12 |
| same checkpoints | 2 × 129 | 8 | 15 |
| one 30-task cohort × 3,500 steps, batch 12 (new run, 43 min) | 16 × 9 | 3 | 4 |
| same checkpoint | 2 × 65 | 4 | 5 |
| same checkpoint | 2 × 129 | 4 | 6 |
| votes pooled: 3-task 2 × 65 + 30-task 2 × 65 | | 9 | 12 |
| votes pooled: 3-task 2 × 129 + 30-task 2 × 129 | | 9 | 15 |
| 3-task cohorts, same recipe, TTT seed 1 (new run, 3.5 h) | 16 × 9 / 2 × 65 / 2 × 129 | 10 / 10 / 10 | 12 / 11 / 11 |
| **votes pooled: 3-task seed 0 + seed 1, both 2 × 65** | | **11** | 12 |
| votes pooled: 3-task seed 0 + seed 1, both 2 × 129 | | 11 | 15 |
| votes pooled: 3-task seed 0 + seed 1 + 30-task, all 2 × 129 | | 11 | 15 |

Pooling (`pool_votes.py`) sums each run's per-query votes after normalizing them to 1.

Full ARC-2 eval (172 queries), 30-task cohorts × 3,500 steps at batch 8 × accumulation 8 = 64
(`drm_w1280_g30_s3500_logical64_airv32_fulleval172_20261026`, about 15 h of TTT on the 3090):

| inference | top-2 /172 | correct grid in pool |
|---|---:|---:|
| 16 × 33 (original run) | 19 | n/a (no labels in that run) |
| 2 × 65 | 23 | 29 |
| 2 × 129 | **25** | 32 |

- The same seed-0 3-task checkpoints give 8/50 or 10/50 depending only on the inference seed,
  so single-run differences of about ±2 on holdout30 are noise.
- With 3-task cohorts, more views raise the pool's coverage (10 → 15) but not the top 2. The
  newly found grids hold only 1–4 of 129 votes. No tested ranking rule (votes, confidence,
  votes×confidence, log-votes plus confidence) beat plain votes on any of the 11 saved runs.
- For 30-task cohorts, effective batch matters: batch 12 is weak on holdout30 (4/50), while
  batch 64 reaches 19–25/172 on the full eval. On the full eval, more views do convert into
  top-2 hits (+6/172 with no new TTT).
- Pooling votes across *independent* TTT runs adds about 1 query on holdout30. Two 3-task seeds
  pooled give 11/50, the best holdout30 top-2 recorded so far (single runs: 8 and 10). Pooling
  different inference runs of the *same* weights adds nothing.

Full ARC-2 eval (172 queries), 3-task cohorts on all 120 tasks (`wsp_ttt_g3_full120_20261104`,
drm569 recipe, seed 0, 52,188 TTT steps, 9 h 58 min on the 3090), compared with the 30-task batch-64 run:

| TTT | inference | top-2 /172 | correct grid in pool |
|---|---|---:|---:|
| 30-task × 3,500, batch 64 | 16 × 33 (original) | 19 | n/a |
| 3-task × ≤1,750, batch 12 | 16 × 9 (runner's own AIRV) | 22 | n/a |
| 30-task × 3,500, batch 64 | 2 × 129 | 25 | 32 |
| 3-task × ≤1,750, batch 12 | 2 × 129 | 28 | 36 |
| **3-task × ≤1,750, batch 12** | **2 × 65** | **31 (18.0%)** | 36 |
| votes pooled: 3-task + 30-task, both 2 × 65 | | 31 | 39 |
| **votes pooled: 3-task + 30-task, both 2 × 129** | | **32 (18.6%)** | 40 |

- On the full eval, the same 3-task TTT weights go from 22 to 31/172 top-2 by switching
  inference from 16 steps × 9 views to 2 steps × 65 views. Inference cost stays about the same
  (2 × 65 ≈ 16 × 9 in step-views).
- 3-task cohorts beat 30-task cohorts on the full eval as well (31 vs 25 with fast inference),
  even though the 30-task run used a 5× larger effective batch and more total TTT compute.
- Pooling the two models adds at most one query (32) while raising the pool's coverage to
  40/172. Selection, not generation, now limits the gain from pooling.
- 2 × 129 is not better than 2 × 65 for the 3-task model (28 vs 31), so 65 views is enough.
- Against the inference of the 15.69 Kaggle notebook (16 steps × 129 views) on the same 3-task
  weights: **30/172** top-2 in 212 min of inference, versus **31/172** for 2 × 65 in about 20 min.

### Kaggle v5 (submitted 2026-11-05)

Pushed as `jcole75/drm-g3-1750-pool0-fast2step-v64` version 1. The visible run finished in
about 9 min (structural check passed, 240 placeholder tasks). It was submitted to
`arc-prize-2026-arc-agi-2` at 13:37 UTC with status PENDING. The receipt and visible verification
are in `eval_out/drm_v5_fast2step_20261105/` (gitignored).

Build notes:

`dist/kaggle-kernels/drm-g3-1750-pool0-fast2step-v64/` is the 15.69 notebook
(`jcole75/drm-g3-1750-pool0-airv128-audited` v4) with one settings line changed:
`arch.diffusion_num_inference_steps=2` is added to `DRM_HYDRA_OVERRIDES`, and AIRV views go from
128 to 64. TTT, code dataset, checkpoint and seeds are unchanged. The shipped runtime reads the
inference step count only in evaluation, so TTT is unaffected.

- Local end-to-end smoke on the notebook's own runtime (`dist/drm-verified-runtime-20260907/drm.zip`)
  with its full settings (compile, deterministic flash SDPA, cleanup, fail-on-partial), one 3-task
  cohort, output on the NVMe (`~/arc2026-local-runs/wsp_v5_smoke_0907`): exit 0, 1,750 TTT
  steps in 17m14s, then 260 views of AIRV in 1m07s. The eval metrics record
  `diffusion_num_inference_steps: 2`, a submission was written, and cleanup left 57 MB. An
  earlier attempt with output on the 8T drive stalled for minutes at the step-500 recovery
  checkpoint: `ntfs-3g` was writing at about 0.3 MB/s on the 99%-full volume.
- The visible (public) run no longer trains. v4's visible branch ran TTT + AIRV on 12 eval tasks
  (about 32 min of L4×4). v5 sets `VISIBLE_STRUCTURAL_ONLY = True`, so the visible run checks
  the code-dataset hashes, wheels, checkpoint SHA-256 and runner import, writes a copy-input
  placeholder submission, and exits. The hidden rerun path is unchanged.
- On Kaggle L4, v4 spent about 22.5 min of TTT and 7.2 min of 16-step AIRV-128 per cohort. v5
  should cut the inference share to about 1 min per cohort, roughly 20% off a run that took
  about 9 h.
- `torch.compile` gave TTT a 1.33× speedup on the 3090 (16m03s → 12m05s for 1,356 steps). v4
  already had it on.
- Inference batch size: one cohort's 2 × 129 inference took 39.5 s at batch 96 and 43.7 s at
  batch 192, and ran out of memory at 384. Process startup dominates, and peak memory during
  inference is far above the idle reading.

## Takeaways

- Writing weights directly is real and exact for rules that can be stated, but on ARC-AGI-2
  evaluation it reaches 0%. The article's wins (Atari, Go, removing a reasoning loop) are domains
  with simple, known structure or one identifiable failure direction. The DRM on ARC-AGI-2 has
  neither.
- For the trained DRM, the TTT update is already a high-rank, finely balanced solution. Scaling,
  sparsifying, compressing or averaging it all cost accuracy.
