# Future DRM Post-Training Experiments

**Status:** Deferred until full global pretraining is complete
**Priority:** High after checkpoint selection
**Added:** 2026-07-20
**Dependency:** Select and freeze the best fully pretrained DRM checkpoint

## Decision

Do not use the current partial-pretraining checkpoints to choose a definitive
post-training method. Finish full global pretraining first, select one canonical
pretrained checkpoint, run one canonical task-specific TTT stage, and fork all
post-training arms from that exact immutable TTT artifact.

The intended lineage is:

```text
fully pretrained DRM checkpoint
  -> one canonical TTT run
      -> unchanged control
      -> mask-aware RL
      -> verifier/reranker
      -> actor-critic RL
      -> learned remasking or compute controller
```

Do not rerun TTT independently for each arm. That changes the parent weights and
confounds post-training effects with TTT variation. Record checkpoint hashes,
dataset paths, optimizer-step counts, seeds, and inference settings in every
report.

## Non-Negotiable Evaluation Protocol

- Train post-training components only on synthetic tasks or leave-one-out
  support examples from the evaluation tasks.
- Never expose hidden query labels to RL, verifier, value-head, or controller
  training.
- Use the same canonical TTT checkpoint as the parent for every arm.
- Preserve an unchanged no-post-training control.
- Use explicit identical evaluation seeds; do not rely on the default
  checkpoint-step-dependent DRM seed.
- Evaluate random and confidence remasking separately.
- Use identical AIRV views, aggregation, candidate limits, and voting for all
  matched arms.
- Report pass@1/2/5/10/100/1000, oracle pass@K, cell accuracy, candidate
  uniqueness, runtime, and peak memory.
- Inspect tasks gained and lost rather than relying only on aggregate scores.
- Report generation gains separately from reranking gains.

## Experiment 1: Terminal Correctness Verifier

Train a dedicated verifier head to estimate whether a completed grid is
correct. This is supervised post-training, not RL, and should be the first
experiment because it leaves generation unchanged.

### Training data

Generate stochastic DRM trajectories on synthetic tasks and leave-one-out
support examples. For each completed grid, retain:

- exact correctness;
- valid output dimensions;
- cell accuracy over the valid region;
- invalid-region emissions;
- final token entropy and probability margins;
- agreement across denoising steps;
- AIRV vote metadata when available; and
- the support/task representation.

Balance exact-positive and negative examples. Split by generator family or
parent ARC task, not by transformed view, to prevent augmentation leakage.

### Head and losses

Add a separate `verifier_head`; do not reuse the existing halt `q_head`.
Train it jointly on:

1. binary exact-correctness classification;
2. cell-accuracy regression;
3. dimension-validity classification; and
4. calibration, measured with Brier score and expected calibration error.

### Inference use

First test verifier-only AIRV reranking:

\[
s(x) = \alpha\,s_{\rm vote}(x)
     + \beta\,s_{\rm verifier}(x)
     + \gamma\,s_{\rm likelihood}(x).
\]

Compare against simple baselines using only vote share, entropy, likelihood,
and trajectory agreement. The learned verifier is worthwhile only if it
improves held-out pass@1/pass@2 beyond those baselines without reducing oracle
candidate coverage.

## Experiment 2: Intermediate Value Head and Actor-Critic RL

Extend the verifier into a value function `V(s_t)` over intermediate denoising
states. Train it to predict terminal shaped reward and exact success from each
retained trajectory boundary.

Use the value head as a baseline:

\[
A_t = R_{\rm terminal} - V(s_t),
\]

or use multi-step returns if meaningful intermediate rewards are introduced.
Compare actor-critic training with the existing group-relative REINFORCE pilot
under the same rollout count and optimizer budget.

Success requires lower gradient variance or better sample efficiency plus an
actual held-out pass@1/pass@2 improvement. A lower training loss alone is not
sufficient.

## Experiment 3: Mask-Aware Policy Optimization

Continue the existing proposal in
`mask_aware_rl_for_drm.md` after full pretraining. Optimize both parts of each
denoising action:

- the token/color selected for each unresolved cell; and
- the positions committed versus remasked.

Required ablations:

- token policy only;
- position policy only;
- joint token and position policy;
- group-relative REINFORCE versus actor-critic;
- shaped reward versus exact-only reward;
- random versus confidence remasking at inference; and
- four, eight, and all retained gradient boundaries.

The primary comparison is the unchanged canonical-TTT checkpoint versus the RL
checkpoint under matched confidence-remasking AIRV. Random-remasking AIRV is a
secondary test of general weight improvement.

## Experiment 4: Learned Remasking Controller

Train a small policy head that explicitly decides which positions remain
committed. Inputs may include token confidence, entropy, probability margin,
diffusion timestep, recent token changes, support representation, and local
spatial context.

Compare it with:

- released random remasking;
- deterministic confidence remasking;
- probabilistic Plackett-Luce remasking; and
- a non-learned spatial heuristic.

Penalize premature commitment and candidate collapse. Keep the token generator
frozen initially so any gain can be attributed to the controller.

## Experiment 5: Adaptive Halting, Restart, and Compute Allocation

Use the value/verifier signal to allocate inference compute rather than always
running a fixed policy:

- halt a trajectory early when expected correctness is high;
- restart trajectories whose predicted recovery probability is low;
- allocate additional AIRV views to uncertain tasks;
- stop AIRV early when candidate rankings are stable; and
- choose denoising-step budgets per task.

Optimize a reward that includes exact correctness and a measured compute cost.
Report the complete accuracy-versus-NFE and accuracy-versus-wall-clock frontier,
not one operating point.

## Experiment 6: Candidate and Submission Policy

Train a policy or reranker to select two complementary submission candidates.
The objective should reward coverage by either slot, not merely selection of
the two most similar high-vote grids.

Candidate features may include whole-grid vote share, transformation-family
coverage, verifier score, likelihood, grid dimensions, trajectory stability,
and pairwise diversity. Compare learned selection with majority vote and the
existing deterministic rerankers.

## Experiment 7: Preference and Reward-Weighted Alternatives

Before scaling online RL, compare lower-complexity offline alternatives:

- reward-weighted behavioral cloning of successful trajectories;
- best-of-group supervised fine-tuning;
- pairwise preference optimization over successful and failed grids; and
- conservative policy updates constrained to the canonical TTT model.

These methods may capture most of the benefit when exact-positive rollouts are
available, with less variance and operational complexity than online RL.

## Recommended Order

1. Finish full global pretraining and select the canonical checkpoint.
2. Run and freeze one canonical TTT artifact.
3. Establish fixed-seed random- and confidence-remasking AIRV controls.
4. Train the terminal verifier and test reranking only.
5. Run mask-aware RL from the same TTT checkpoint.
6. Add the intermediate value head and compare actor-critic RL.
7. Test learned remasking and adaptive compute policies.
8. Test two-slot candidate selection after generation quality is stable.

## Promotion Criteria

Promote a post-training method only if it satisfies all of the following on
held-out families:

1. pass@1 or pass@2 improves beyond seed variation;
2. oracle pass@K does not materially regress;
3. candidate uniqueness does not collapse by more than 20%;
4. verifier/value calibration transfers to held-out parent tasks;
5. gains persist under both the primary inference policy and at least one
   robustness setting;
6. no query-label leakage or transformed-view leakage is present; and
7. runtime and memory costs are justified by measured accuracy gains.

## Lessons From the Initial Pilot

- A fresh 2k TTT stage is not a continuation of a completed 20k TTT stage.
- When an appropriate TTT checkpoint already exists on the same dataset, fork
  it directly and perform zero additional TTT updates.
- Random-remasking evaluation seeds depend on checkpoint step unless
  `eval_seed` is explicitly fixed.
- Confidence-remasking evaluation is necessary to expose benefits from a
  learned position/commitment policy.
- AIRV is an outer augmentation-and-voting layer; it is distinct from the
  denoising policy optimized by RL.
- Pilot evidence is useful for validating mechanics, but method selection must
  wait for the final pretrained base and canonical TTT lineage.

## CodeT5 Post-TTT GRPO Transfer Pilot, 2026-07-22

A separate CodeT5-small experiment provides useful design evidence for the
future DRM study. Support-only leave-one-out GRPO was run for 2,000 updates with
checkpoints at 250, 500, 1,000, and 2,000. Under matched 100-task, fixed-seed,
10,000-item AIRV evaluation, the unchanged control scored `47/100` Top-1,
`52/100` Top-2, and `72/100` Top-max. The checkpoints scored:

| GRPO steps | Top-1 | Top-2 | Top-max |
| ---: | ---: | ---: | ---: |
| 250 | 46/100 | **55/100** | 73/100 |
| 500 | 46/100 | 49/100 | **76/100** |
| 1,000 | 45/100 | 51/100 | 73/100 |
| 2,000 | 45/100 | 51/100 | 75/100 |

The 250-step Top-2 gain is four tasks gained and one lost, but it is only one
seed. Plausible explanations include ordinary noise, a real early optimum that
is offset from exactly 250 steps, and a longer-horizon effect in which correct
candidates first appear deeper than the two submission slots.

The saved vote metadata partially tests the third explanation. With 400 valid
votes per task, the correct answer's zero-filled mean vote count is `53.93` for
control and `54.84`, `54.29`, `55.17`, and `55.53` after 250, 500, 1,000, and
2,000 updates. Paired task-bootstrap intervals for every delta include zero.
Correct-candidate coverage nevertheless rises from 72 tasks to 76 at 500 and
75 at 2,000, while those checkpoints fail to improve Top-2. This is consistent
with deeper candidate discovery, but there is not yet evidence that longer
GRPO reliably moves correct candidates upward by vote count.

The direct vote-rank statistic confirms the distinction. Conditional on the
correct answer being present, mean correct rank is `3.61` for control, then
`9.64`, `13.09`, `14.48`, and `6.55`; the median is rank 1 in every arm. At
500 steps, the four tasks newly added to Top-max place their correct candidates
at ranks `23`, `36`, `123`, and `289`. At 2,000 steps, the three new candidates
enter at ranks `1`, `64`, and `101`. GRPO is therefore discovering some rare
correct outputs deep in the pool, but the current objective is not reliably
promoting them. A learned verifier or complementary two-slot selector is the
direct follow-up.

The first complementary selector looked promising on its discovery seed.
Using the unchanged control's vote-rank 1 output for slot 1 and the 250-step
policy's vote-rank 2 output for slot 2 reached `47/100` Top-1 and `56/100`
Top-2, versus `47/52` for control and `46/55` for the standalone 250-step
checkpoint. Two additional inference seeds did not replicate the gain: the
fixed selector scored `45/50` and `47/53`, exactly matching control on both.
It should not be adopted as a submission rule.

Three-seed AIRV results give the following means:

| Policy | Mean Top-1 | Mean Top-2 | Mean Top-max |
| --- | ---: | ---: | ---: |
| Control | 46.33 | 51.67 | 74.00 |
| +250 sequence GRPO | 45.67 | **52.67** | 74.33 |
| +500 sequence GRPO | **47.33** | 52.00 | **75.33** |

The 500-step checkpoint is `+1.00` Top-1, `+0.33` Top-2, and `+1.33` Top-max
relative to control on average. It wins Top-1 on two of three seeds, which is
promising but not conclusive with one training seed and only 100 evaluation
tasks.

A frozen correctness head was also tested. Despite support-domain validation
`AUC = 0.937`, pure verifier ranking fell to `23/27`, `25/28`, and `23/26`
Top-1/Top-2 on the control, 250-step, and 500-step saved pools. Blending the
head with vote scores did not beat ordinary voting. Treat this head as a failed
cross-task transfer mechanism, not evidence against verifier training in
general; future heads need broader task-disjoint training data and explicitly
matched calibration.

### Cell-level GRPO implementation and run, 2026-07-22

The first CodeT5 experiment was **sequence-level GRPO**. Its scalar reward
included partial cell accuracy, parsing and shape validity, and an exact-grid
bonus, but a single sequence advantage was applied to every generated token.

The cell-level variant was implemented and evaluated. Each output cell's
correctness is normalized across the rollout group separately, then assigned
only to the byte-BPE token span that emitted that cell. A token spanning
multiple digits receives their mean advantage. Parse validity, dimensions, and
the exact-grid bonus remain a separate global advantage for prefix, syntax, and
cell tokens. This preserves global structural learning while making partial
correctness credit local at the finest granularity permitted by the tokenizer.

The completed comparison used:

1. matched supervised fine-tuning control;
2. current scalar sequence-level GRPO; and
3. cell/token-level GRPO with per-output-cell credit, plus separate global
   parse, dimension, and exact-grid terms.

The comparison used the same source checkpoint, support/query separation,
seed, learning rate, and 500-update budget, with checkpoints at 100, 200, 300,
and 500. Both GRPO arms used four rollouts, `KL=0.01`, and
`SFT coefficient=0.25`. Matched 10,000-item AIRV results were:

| Method | 100 steps | 200 steps | 300 steps | 500 steps |
| --- | ---: | ---: | ---: | ---: |
| Cell GRPO Top-1 / Top-2 / Top-max | 46 / 54 / 74 | **50 / 55 / 76** | 46 / 51 / **77** | 47 / **56** / 75 |
| Sequence GRPO | 46 / 52 / 72 | 47 / 53 / 75 | 45 / 53 / 72 | 45 / 53 / 76 |
| SFT | 48 / 55 / 75 | 47 / 53 / 73 | 46 / 48 / 72 | 45 / 51 / 73 |

The unchanged source scored `47/52/72`. Cell GRPO therefore supplies the best
Top-1 (`50` at 200), Top-2 (`56` at 500), and Top-max (`77` at 300) observed in
the matched sweep. Averaged across checkpoints, cell / sequence / SFT score
`47.25/54.00/75.50`, `45.75/52.75/73.75`, and `46.50/51.75/73.25`.
Cell-500 gains five Top-2 tasks and loses one relative to control. This is
positive evidence for localized credit, while SFT-100 (`48/55/75`) shows that
short supervised continuation remains a serious baseline.

The complete independent-seed repeat is more nuanced. With matched control
`45/50/75`, cell checkpoints 100/200/300/500 scored `47/52/75`,
`46/54/75`, `47/52/75`, and `46/51/74`. Sequence GRPO scored `46/52/75`,
`47/55/73`, `49/56/75`, and `47/55/75`; SFT scored `47/52/76`,
`47/54/74`, `47/51/73`, and `47/52/73`.

Across the two full sweeps, cell-200 is the most consistent localized
checkpoint: mean `48.0/54.5/75.5`, versus mean control `46.0/51.0/73.5`,
sequence-200 `47.0/54.0/74.0`, and SFT-200 `47.0/53.5/73.5`. However,
sequence-300 ties cell-200's mean Top-2 at `54.5`, and averaging all
run-checkpoints gives cell / sequence / SFT Top-2 of `53.13/53.63/52.00`.
Therefore post-training improvement is replicated, while domination by
cell-local credit is not. Carry cell-200 forward as a promising operating
point alongside sequence-200/300, not as a settled winner.

Artifacts and reports are in
`work/codet5_small_postttt_cell_grpo_20260722`. W&B runs are cell
`9jqsbvtt`, sequence `ywpuc78t`, and SFT `fgftudqc` in
`mindware/ARC-2026-CodeT5-RL`.

Replication artifacts are in
`work/codet5_small_postttt_cell_grpo_rep2_20260723`. A third training seed,
with inference seeds crossed rather than changed simultaneously, is needed to
separate training variance from AIRV variance before carrying the mechanism
into DRM.

### Augmented-generalization and MC-dropout pilot: repaired and completed

The first four-arm CodeT5 pilot completed on 2026-07-24, but none of its
standard, augmented-generalization, dropout, or combined results may be used.
All arms had decoder-start-token misalignment between sampled tokens and
teacher-forced policy probabilities. In addition, the two MC-dropout arms
combined T5 training mode with gradient checkpointing, disabled generation
caching, emitted malformed fragments, and mapped zero cells throughout
training. Result-facing artifacts were removed from normal indexes and
quarantined under
`work/codet5_small_postttt_augdrop_grpo_20260723/invalid_result_artifacts`;
see its `INVALID_RESULTS.md`. The four old W&B runs are tagged `invalid`.

The corrected implementation temporarily suspends gradient checkpointing only
for full-model dropout generation, restores model state exactly, strips the
decoder-start token before policy optimization, and refuses to continue past a
10-step preflight unless early rollouts map cells, preserve dimensions, and
produce active policy gradients. Unit/regression tests pass (`10/10`), and a
real-GPU repaired MCDO smoke passed all mapping and dimension-step checks.

The corrected repeat completed under
`work/codet5_small_postttt_augdrop_grpo_repaired_20260724` using the same source
checkpoint, seed `515154`, support/evaluation datasets, four arms, 200 updates,
and 50/100/200 checkpoints. Repaired MCDO used explicit `p=0.025`; a calibration
showed native `p=0.10` now generates correctly but degrades exact support
rollouts from `37.5%` at `0.025` to `8.3%`.

The valid four-view generalization arm was the clear one-seed winner. At
50/100/200 steps it scored `47/50/75`, `48/56/76`, and `48/55/75` for
Top-1/Top-2/Top-max. Standard cell GRPO scored `45/53/75`, `47/53/73`, and
`46/54/74`. MC-dropout scored no better than `46/52/74`, and combining dropout
with four views peaked at only `47/53/75`. Thus the useful component is the
cross-view reward, not full-model dropout.

A follow-up fixed the approximate reward-evaluation budget at 32 and compared
1 view × 32 rollouts, 2 × 16, 4 × 8, and 8 × 4. Views are sampled from 16
task-consistent records: eight D4 symmetries times two random color
permutations. The 1-view arm is ordinary cell GRPO over one randomly selected
transformed record, not a literal unaugmented-grid control.

| Arm | Best checkpoint | Top-1 | Top-2 | Top-max |
| --- | ---: | ---: | ---: | ---: |
| 1 view × 32 rollouts | 150 | 47 | 54 | 75 |
| 2 views × 16 rollouts | 100 | 46 | **55** | 73 |
| **4 views × 8 rollouts** | **100–150** | **48** | **55** | **76** |
| 8 views × 4 rollouts | 200 | **48** | 54 | 75 |
| Matched SFT | 100 | 47 | 51 | 75 |

The useful tradeoff lies around two to four views. Four views × eight rollouts
is the best overall operating point; eight views spends too much of the fixed
budget estimating generalization and too little sampling candidates. The
ordinary 1-view arm peaks at 150 steps and degrades to `45/51/72` at 200,
while 2v16 reaches the best Top-2 early but has weaker Top-1 and Top-max.

This is not yet a robust effect-size estimate. A second full 4v4 training/AIRV
seed scored only `45/51/76` at 100 and `46/51/74` at 200, versus the primary
seed's `48/56/76` and `48/55/75`. Carry 4v8 forward as the preferred mechanism,
with 2v16 as the diversity-heavy comparator, but require additional crossed
training and AIRV seeds before claiming a stable gain.

The valid launchers are `scripts/run_codet5_postttt_augdrop_grpo_repaired.sh`,
`scripts/run_codet5_postttt_generalization_scale.sh`, and
`scripts/run_codet5_postttt_compute_matched_views.sh`.

The evaluation also exposed a protocol safeguard needed for DRM. A model
configuration overrode the launcher's requested paths, so the matched CodeT5
evaluation actually used `data/arc-agi-1-5_challenges.json` and its solution
file, a different 100-task collection from the GRPO support data. This makes
the result a leakage-free cross-task transfer pilot, but future DRM launchers
must print and assert resolved challenge and solution paths before training and
evaluation.

See `docs/RESULTS_2026_WRITEUP.md`, "CodeT5-Small Post-TTT GRPO Checkpoint
Sweep," for the full repaired, replication, compute-matched, and pixel-accuracy
tables, vote analysis, uncertainty intervals, and artifact paths.
