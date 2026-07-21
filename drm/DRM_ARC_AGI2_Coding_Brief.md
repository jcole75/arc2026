# Coding brief: low-compute DRM route toward ARC-AGI-2 55%

## Objective

Build a **neural-only**, notebook-compatible ARC-AGI-2 system around Denoising Recursion Models (DRM). Do not generate or execute programs. Improve four things in this order:

1. candidate coverage from a moderately larger DRM;
2. free candidate harvesting from intermediate denoising states;
3. output-structure prediction and calibrated candidate reranking;
4. augmentation and task-embedding efficiency.

Primary upstream: <https://github.com/wwwwwwwwz/DenoisingRecursionModels>

Companion starter code: `drm_feature_reranker_starter.zip`.

---

# 1. What the 24.9% DRM result does and does not establish

The DRM paper's strongest ARC-AGI-2 number was **24.9% pass@2** for a nominal 14M model pretrained on NVARC. The directly comparable results were:

| Model | NVARC pretraining | ARC2-Eval pass@2 |
|---|---:|---:|
| 7M TRM | 47K task families × about 24 examples | 12.5% |
| 7M DRM | same | 16.7% |
| 14M TRM | same | 21.8% |
| 14M DRM | same | **24.9%** |

Important qualifications:

- The 14M configuration did not change parameter count alone. It changed hidden size **512 → 768**, heads **8 → 12**, and recurrent gradient loops **4 → 6**.
- Dense core compute therefore rose by roughly `(768/512)^2 × (6/4) ≈ 3.4×`, even though the nominal parameter count only doubled.
- The result used a heavy transductive protocol: NVARC/reARC pretraining, **300K finetuning epochs** on ARC2 training tasks plus public-evaluation demonstrations, **1,000 augmentations**, multiple checkpoints, and vote aggregation.
- It is not a measured 24.9% Kaggle-notebook result under the current 12-hour limit.

Treat 24.9% as evidence that DRM scales with both data and capacity, not as a drop-in competition baseline.

## Parameter-only extrapolation

There are only two NVARC DRM size points, so any extrapolation is highly uncertain. Two simple curves bracket the optimistic range:

| Nominal params | Constant +8.2 points per doubling | Constant error-ratio improvement |
|---:|---:|---:|
| 7M | 16.7% measured | 16.7% measured |
| 14M | 24.9% measured | 24.9% measured |
| 28M | 33.1% | 32.3% |
| 56M | 41.3% | 39.0% |
| 112M | 49.5% | 45.0% |
| 224M | 57.7% | 50.4% |
| 448M | 65.9% | 55.3% |

Conclusion: **parameter scaling alone points to roughly 224–448M parameters for 55%, under the paper's expensive protocol**. That is not a credible 12-hour notebook strategy once recurrent depth, TTT, and candidate views are included.

Use **28–56M** as the practical capacity range. The path to 55 must come from better data use, cheaper augmentation, candidate coverage, and selection—not width alone.

A reasonable research forecast, before measuring new points, is:

| Practical model | Expected range under comparable data/protocol | Interpretation |
|---|---:|---|
| 28–32M | 29–34% | likely worthwhile |
| 50–70M | 35–42% | plausible upper notebook model |
| 100–140M | 40–50% | probably too expensive with current recurrence/TTT |

These are projections, not reported results.

---

# 2. Core system design

## 2.1 Generator

Start from official `drm_14m.yaml` and preserve its denoising objective. Add larger width points while initially holding recurrent loops fixed:

- **Baseline:** hidden 768, heads 12, `L_cycles=6`.
- **Width A:** hidden 1024, heads 16, `L_cycles=6`.
- **Width B:** hidden 1280, heads 20, `L_cycles=6`.
- **Recursion ablation:** hidden 768, heads 12, `L_cycles=8`.
- **Combined only after ablation:** hidden 1024, heads 16, `L_cycles=8`.

Always print and log exact dense parameters, sparse task-state parameters, FLOPs/step, and wall clock. Do not name models by approximate parameter count without measuring.

## 2.2 Candidate pool

Replace 1,000-view brute force with a smaller but richer pool.

Initial budget:

```text
8 D4 views
× 4 stochastic remasking seeds
× 1 checkpoint
= 32 DRM trajectories
```

Persist the argmax output at **all 16 denoising steps before remasking**, inverse-transform it, and deduplicate. This creates up to 512 raw grids without another model forward. Increase to 64 or 128 trajectories only when oracle coverage still rises enough to justify runtime.

Keep metadata for each candidate:

```text
checkpoint
D4 transform
seed
inference step
mean token log probability
halt/Q values
vote count
change from previous step
fixed-point/stability indicators
```

## 2.3 Feature critic and reranker

Use the six deterministic feature families in the supplied design:

1. output dimensions;
2. palette, color mass, and color count;
3. same-size edit mask and color-transition matrix;
4. row/column color projections;
5. per-color 4/8-connected components, top areas, and holes;
6. symmetry mismatch and repetition statistics.

Use them in two ways:

- **Auxiliary training heads:** regularize the generator toward global output structure.
- **Candidate likelihoods:** rerank exact candidate grids after generation.

The critic is not a replacement generator. It cannot recover a correct output absent from the candidate pool.

### Critical leakage rule

The feature predictor must consume only:

- demonstration/task state;
- query input;
- valid-cell mask.

It must **not** consume the corrupted target, `_embed_labels`, the DRM decode state after it has attended to corrupted labels, or any gold-derived intermediate. Otherwise feature performance will look excellent during training and fail at inference.

For the MVP, use a small 2-D convolutional context branch conditioned on the raw puzzle embedding. Later, replace the puzzle embedding with a support-set encoder without changing the feature heads.

### Filtering policy

- Initially hard-filter only output dimensions.
- Use the smallest set of `(height, width)` pairs containing 99.5% joint predicted mass.
- Keep all other features soft.
- Log the fraction of correct generated candidates removed by every filter. Required dimension retention: **≥99.5%** on held-out families.

### Top-2 policy

- First output: highest calibrated score.
- Second output: highest score with a small diversity bonus relative to output 1.
- Never return an exact duplicate.
- Tune diversity on held-out task families, not public-evaluation feedback.

---

# 3. Code changes in the DRM repository

## PR 1 — reproducible baseline and candidate diagnostics

Files:

```text
configs/arch/drm_14m.yaml
pretrain.py
evaluate_checkpoint.py
evaluate_checkpoint_ensemble.py
evaluators/
```

Tasks:

1. Reproduce official 14M behavior on a small dataset.
2. Save every denoising-step output before remasking.
3. Inverse-transform and deduplicate candidates.
4. Report pass@1, pass@2, and oracle pass@K for K = 1, 2, 4, 8, 16, 32, 64, 128.
5. Record generation metadata and wall-clock cost.

Acceptance:

- Existing final-step/voting score is unchanged within seed noise.
- Intermediate candidate logging adds less than 5% runtime.
- A per-task diagnostic file identifies whether the correct grid appeared, at which step/source, and why it was not selected.

## PR 2 — deterministic feature extractor

Add the supplied `arc_features.py` and unit tests.

Tasks:

1. Cache targets during dataset preparation.
2. Use the exact same extractor for true outputs and candidates.
3. Version the target cache by extractor hash.
4. Validate no background assumption and all grid sizes 1–30.

Acceptance:

- Unit tests pass.
- Transition matrices and color masses sum to 1 where applicable.
- 4/8 connectivity and hole conventions are documented and stable.

## PR 3 — target-independent feature heads

Files:

```text
models/recursive_reasoning/rm.py
models/losses.py
models/grid_features/*
```

Tasks:

1. Add the cheap input/task context encoder.
2. Add all feature heads.
3. Add feature losses to `ACTLossHeadV2`.
4. Ramp global auxiliary weight from 0 to **0.15** over the first 10% of training.
5. Add a test that randomizing labels does not change feature logits when query input/task state are unchanged.

Acceptance:

- Feature branch is target-independent by construction and test.
- Additional dense parameters are reported; target is under roughly 2M for the MVP.
- Main grid loss does not regress materially in a short baseline run.

## PR 4 — calibrated reranker

Files:

```text
evaluators/candidate_reranker.py
scripts/build_candidate_pool.py
scripts/fit_reranker.py
scripts/evaluate_reranker.py
```

Tasks:

1. Generate candidate pools on held-out synthetic task families.
2. Fit temperatures/scales for every feature family.
3. Start with the explicit likelihood formula in the starter code.
4. Then compare a small pairwise or listwise MLP using:
   - feature likelihoods;
   - generator confidence;
   - vote count;
   - denoising step;
   - transform/seed agreement;
   - stability metadata.
5. Select top 2 jointly with diversity.

Acceptance:

- Report conditional top-2 recall: `P(correct selected | correct exists in pool)`.
- Reranker improves pass@2 by at least 2 absolute points on a locked family-held-out set before it is merged.
- No use of public-evaluation outputs for tuning.

## PR 5 — width and recursion scaling

Add configs from the starter package.

Run both:

- **compute-matched:** same total training FLOPs;
- **data-matched:** same examples/optimizer steps.

This distinguishes a truly better model from one that merely consumed more compute.

Stop scaling if the 1024-width model adds fewer than 4 absolute points at convergence or if candidate oracle coverage does not improve.

## PR 6 — augmentation/task-state efficiency

First transplant only the necessary symbol-equivariant ideas from SE-RRM; do not rewrite the entire model.

Experiments:

1. Existing 1,000-view IDs.
2. Eight D4 views plus ordinary color augmentation sampled on the fly.
3. Symbol-equivariant color axis, eight D4 views only.
4. One base-task embedding + transform code + a **small 16–32D view residual**.
5. Base task embedding + transform code + hashed residual table.

Do not use a rigid base-plus-transform factorization without a residual; prior experiments found that too restrictive.

---

# 4. Pretraining plan

## 4.1 Data sources

Use these primary repositories:

- Official ARC-AGI-2: <https://github.com/arcprize/ARC-AGI-2>
- NVARC synthetic data and TRM scripts: <https://github.com/1ytic/NVARC>
- reARC generators: <https://github.com/michaelhodel/re-arc>
- ARC-GEN: <https://github.com/google/ARC-GEN>
- ConceptARC: <https://github.com/victorvikram/conceptarc>

Keep two evaluation tracks:

### Clean research track

- Hold out complete generator/task families.
- Never train on outputs of the locked evaluation tasks.
- Exclude synthetic generators derived from the held-out task IDs.
- Use this track for architecture decisions and scaling claims.

### Competition track

- Use all external data permitted by competition rules.
- Never use hidden outputs.
- Label transductive use of public demonstrations clearly.

## 4.2 Sampling

Sample **task family first, example second**. Otherwise reARC's 1,000 examples per task overwhelms NVARC's broader 47K-family diversity.

Initial mixture by training episode:

```text
50% NVARC family-uniform
20% reARC family-uniform
20% ARC-GEN family-uniform
10% official ARC2-train + ConceptARC, oversampled for domain fidelity
```

Tune after measuring held-out family performance. Avoid selecting a tiny “hard” subset and repeating it excessively; broad family diversity has been more useful than extreme epochs on a small subset.

## 4.3 Augmentation

MVP:

- random D4 transform;
- translation within 30×30 padding;
- limited on-the-fly color permutations;
- no pre-materialized 1,000 augmentation files.

Phase 2:

- symbol-equivariant color handling;
- only eight D4 spatial views;
- transformations used as consistency probes rather than unique permanent task IDs.

## 4.4 Training stages

### Stage A — reproduce

- Official 14M config.
- Small ARC2/reARC slice.
- Confirm loss, memory, inference trajectories, and candidate evaluator.

### Stage B — critic pretraining

- Freeze DRM trunk initially.
- Train feature branch from true outputs for a short run.
- Unfreeze and train jointly with auxiliary weight ramping to 0.15.
- Use leave-one-demonstration-out support/query episodes where the data pipeline supports them.

### Stage C — broad pretraining

- 14M and 1024-width model on the same family-balanced stream.
- Compare at equal examples and equal FLOPs.
- Save validation snapshots but limit final competition ensemble to 1–3 checkpoints.

### Stage D — larger model

Train 1280 width only if:

- the 1024 model has a clear scaling slope;
- oracle pass@64 rises, not merely token accuracy;
- projected 12-hour inference/TTT budget remains feasible.

### Stage E — search-heavy supplement

DRM is weaker than carry-based TRM on some long-search tasks. Add an ablation that uses one or two carried recurrent windows for uncertain examples. Route extra recursion only when:

- candidate entropy is high;
- trajectories fail to settle;
- feature and generator scores disagree;
- the candidate pool has low diversity.

Do not make this the default until it shows complementary solves.

---

# 5. Test-time training and inference budget

The current Kaggle competition permits at most a 12-hour GPU notebook, no internet.

## TTT sweep

Benchmark these global adaptation budgets, batched across all test tasks:

```text
256, 512, 1,024, 2,048, 4,096 optimizer steps
```

Schedule:

1. First 10–25%: task embeddings and feature adapters only.
2. Remaining steps: full trunk or the final recurrent block plus output heads.
3. Stop early when leave-one-demonstration-out loss and candidate consistency stop improving.

Embedding-only adaptation is not expected to suffice, but a short embedding warm-up can stabilize full adaptation.

## Suggested wall-clock allocation

```text
TTT/adaptation:        35–45%
candidate generation: 35–45%
reranking/serialization: <5%
safety margin:        15–20%
```

The feature critic should be evaluated once per query; candidate feature extraction is CPU-cheap for 30×30 grids.

---

# 6. Experiment matrix

## A. Establish the selection gap

| ID | Change | Required output |
|---|---|---|
| A0 | Official 14M final-step voting | pass@1/2 |
| A1 | Save all denoising steps | oracle pass@K curve |
| A2 | 16, 32, 64, 128 trajectories | coverage versus time |
| A3 | 1 versus 2 versus 3 checkpoints | marginal coverage per minute |

Decision: if oracle pass@64 is less than pass@2 + 5 points, candidate reranking is not the primary bottleneck.

## B. Feature ablation

```text
generator/vote baseline
+ dimensions
+ palette and color mass
+ aligned edit signature
+ row/column projections
+ components and topology
+ regularity
+ learned listwise reranker
+ diversity-aware top-2
```

Report correct-candidate retention after every stage.

## C. Capacity versus recurrence

| ID | Hidden | Heads | L cycles | Purpose |
|---|---:|---:|---:|---|
| C0 | 768 | 12 | 6 | official 14M baseline |
| C1 | 1024 | 16 | 6 | width only |
| C2 | 1280 | 20 | 6 | larger width only |
| C3 | 768 | 12 | 8 | recursion only |
| C4 | 1024 | 16 | 8 | combined, only after C1/C3 |

## D. Data scale

```text
official ARC2 train + ConceptARC
+ reARC
+ 10K NVARC families
+ 47K NVARC families
+ full permitted NVARC/ARC-GEN stream
```

At every scale, validate on unseen generator families.

## E. Task-state scale

```text
per-task-per-view IDs
base-task ID + transform code
base-task ID + transform code + 16D residual
hashed view residual
support-set encoder + residual
```

Track dense parameters separately from sparse task-state memory.

---

# 7. Go/no-go thresholds for a 55% attempt

The final score can be approximated as:

```text
pass@2 ≈ oracle candidate coverage × conditional top-2 recall
```

A plausible 55% operating point is:

```text
oracle pass@64 or pass@128 ≥ 65%
conditional top-2 recall ≥ 85%
0.65 × 0.85 = 55.25%
```

Required gates:

| Metric | Gate |
|---|---:|
| Oracle pass@64/128 | ≥65% for a credible 55% attempt |
| Conditional top-2 recall | ≥85% |
| Correct candidate retention after dimensions | ≥99.5% |
| Feature reranker gain on locked set | ≥2 points |
| 1024-width gain over 768 | ≥4 points or clear oracle-coverage gain |
| Runtime | ≤10 hours in dry run, leaving safety margin |
| Public-to-locked generalization gap | monitored and reported |

Failure interpretation:

- **Low oracle coverage:** improve generator, data diversity, width, recurrence, or stochastic trajectories.
- **High oracle coverage, low selector recall:** improve feature calibration and listwise ranking.
- **Correct outputs appear at intermediate steps only:** change stopping/selection, not model capacity.
- **Width improves token accuracy but not exact oracle coverage:** stop scaling width.
- **Many failures are long-search tasks:** add selective carried recurrence/TRM hybrid.

---

# 8. Relevant upstream code

## Required

1. **Official DRM** — base fork, model, configs, losses, evaluator  
   <https://github.com/wwwwwwz/DenoisingRecursionModels>

2. **SE-RRM** — symbol-equivariant layers and D4-only ARC data builder  
   <https://github.com/ml-jku/SE-RRM>

3. **NVARC** — 103K synthetic tasks, augmented data, TRM/Kaggle scripts  
   <https://github.com/1ytic/NVARC>

4. **reARC** — 400 procedural ARC-AGI-1 generators and dataset generation  
   <https://github.com/michaelhodel/re-arc>

5. **ARC-GEN** — procedural generator code; supports ARC-AGI-1 and additional ARC-AGI-2 tasks  
   <https://github.com/google/ARC-GEN>

6. **Official ARC-AGI-2 data**  
   <https://github.com/arcprize/ARC-AGI-2>

## Useful references

7. **Original TRM** — original evaluator/data assumptions; archived but useful  
   <https://github.com/SamsungSAILMontreal/TinyRecursiveModels>

8. **Trelis ARC-AGI-2025** — TTT/post-training scripts and experiments  
   <https://github.com/TrelisResearch/arc-agi-2025>

9. **ConceptARC** — concept-grouped diagnostic tasks  
   <https://github.com/victorvikram/conceptarc>

---

# 9. Compact instruction to give a coding agent

> Fork `wwwwwwwwz/DenoisingRecursionModels`. First reproduce the 14M DRM evaluator and modify inference to save every intermediate denoising output before remasking, inverse-transform, deduplicate, and report pass@1/2 plus oracle pass@K. Then integrate the supplied deterministic feature extractor. Add a separate target-independent 2-D context encoder that reads only the padded query input, valid mask, and raw puzzle/support vector; it must never read corrupted labels or decode latent. Add the six feature heads and losses with a global auxiliary weight ramping 0→0.15. Build candidate pools on generator-family-held-out tasks, calibrate feature likelihoods, and implement top-2 ranking with a diversity term. Hard-filter only dimension pairs covering 99.5% predicted mass. Next run the width/recursion matrix: 768/L6, 1024/L6, 1280/L6, 768/L8, then 1024/L8 only if justified. Compare equal-FLOP and equal-example runs. Pretrain with family-uniform sampling across NVARC, reARC, ARC-GEN, official ARC2 train, and ConceptARC. Track oracle coverage, conditional selector recall, correct-candidate retention, exact pass@2, wall clock, and sparse task-state memory. Do not proceed to a 55% submission attempt unless oracle pass@64/128 is at least 65%, selector recall is at least 85%, and a full notebook dry run finishes in at most 10 hours.
