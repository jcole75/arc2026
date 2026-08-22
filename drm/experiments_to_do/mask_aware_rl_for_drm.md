# Mask-Aware Reinforcement Learning for DRM

**Status:** Implemented; controlled width-2048 study in progress
**Priority:** Medium-high after a stable pretrained DRM checkpoint is selected
**Added:** 2026-07-20
**Primary question:** Can trajectory-level reinforcement learning close the
gap between DRM's gold-corruption training distribution and its self-generated
inference trajectories without collapsing candidate diversity?

## Summary

Add a mask-aware group policy optimization stage after supervised DRM
pretraining. Treat each reverse-denoising step as a two-part action:

1. sample the color/value proposed for each masked grid cell; and
2. sample which proposed cells are committed and which are remasked.

Generate a group of complete DRM trajectories for each labeled ARC task, score
their final grids with a deterministic verifier, compute group-relative
advantages, and optimize both the value-selection and position-selection
log-probabilities.

This should be tested as a post-training experiment, not as a replacement for
the existing supervised denoising objective.

### Experiment-wide evaluation and TTT protocol (2026-08-11)

The default iterative-development benchmark is fixed to **ARC-AGI-2
holdout-30 plus ARC-1.5 hard-20** (70 query outputs total). Running all 120
ARC-AGI-2 evaluation tasks plus all 100 ARC-1.5 hard tasks is reserved for a
named matched historical comparison or a final confirmation whose extra cost
is explicitly justified; it is not the default screen.

TTT must use the identity support records with dynamic online augmentation.
Every support pair is a target once with all other support pairs from that task
as context. Complete task groups must remain in the same optimizer batch, and
the horizon is expressed as online optimizer steps rather than multiple epochs
over materialized augmented duplicates. Revisited tasks receive newly sampled
D4, color, and translation transforms. The fail-closed implementation is
`finetune_checkpoint.py --online-steps N`, backed by the complete-puzzle stream
in `puzzle_dataset.py`. Stored augmented copies are permitted for AIRV
inference only.

Operationally, this rule paused the older speculative W2048 waiters whose
launchers still named the 220-task full suite. The in-flight matched Holder
seed factorial remains the explicit historical-comparison exception. Its next
experiment is a corrected PMPO run on hard20+holdout30 with AIRV-8 selection
and gated AIRV-32 confirmation; no AIRV-128 is implicit.

The following bounded experiment is an exact sampled-boundary augmented-action
likelihood control. `scripts/run_gh200_w2048_exact_augmented_action_rl.sh` compares
one-epoch flat REINFORCE using (a) the legacy normalized selected-token plus
position score and (b) the exact augmented DRM action score: all sampled token
proposals plus the unnormalized Plackett-Luce commit prefix. Source, seed,
rollout budget, advantages, optimizer, and AIRV views are matched. Both arms
run 100 rollout batches on hard20+holdout30, select at AIRV-8, and run AIRV-32
only if the exact score wins the prespecified pass@2/tie-break gate. A real
CUDA smoke must show finite nonzero gradients before either formal arm. The
arm averages four uniformly retained boundaries; it is not the likelihood of
the complete 16-boundary trajectory and not the marginal likelihood of the
final grid. Smoke and formal audits require behavior-versus-replay score
differences below `1e-3` at every update, preventing a stale or incorrectly
reconstructed boundary state from silently changing the estimator.

The first serialized comparison block ends with pairwise DPO, then a
trajectory-balance (TraFL) arm, then an RSPO arm, followed by a fail-closed
consolidation step. The later research block runs only after that immutable
summary: row-aligned exact-row GRPO, shared-prefix tree/TMPO credit, DiSPO
fixed-state branching, random-boundary scalar control, UDM-GRPO forward-
reconstructed final-action credit, and finally the conditionally gated
continuous-time reward-to-go interaction. These later arms are reported as
post-consolidation experiments and cannot retroactively change selection in
the first block.
`scripts/summarize_w2048_rl_queue.py` requires every completion marker,
validates checkpoint identities and finite pass/cell/shape metrics, and rejects
any arm whose embedded random AIRV-32 control differs from the canonical
control. Pairwise DPO, TraFL, and RSPO are required first-block arms rather than
post-summary appendices.
It then writes matched random-AIRV-32 selection and confidence
AIRV-32/128 confirmation tables to
`runs/drm_w2048_step1600k_ttt5k_rl_queue_summary_20260809/`. The persistent
launcher is `scripts/run_gh200_w2048_rl_consolidation.sh`; this prevents a
partially evaluated or protocol-mismatched arm from silently entering the
final comparison.

## Motivation

Current DRM training and inference do not follow the same state distribution:

- Training samples a random diffusion timestep, corrupts the gold output, and
  predicts the clean labels from that gold-derived state.
- Inference begins fully masked and repeatedly consumes the model's own
  imperfect predictions.
- Current inference selects cell values with `argmax`.
- Remasking is either independent random masking or nearly deterministic
  lowest-confidence masking.

Consequently, the model is not explicitly optimized for the terminal exact-grid
reward of trajectories containing its own earlier mistakes. Reinforcement
learning can optimize that deployed trajectory distribution directly.

This proposal is based primarily on:

- [d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement
  Learning](https://arxiv.org/abs/2504.12216), which introduced diffu-GRPO; and
- [Mask-Aware Policy Gradients for Diffusion Language
  Models](https://arxiv.org/abs/2607.15200), which models token/value selection
  and remasking-position selection as separate policy actions.

The second formulation is the closest match to DRM's grid denoising loop.

## Relevant Current Code

- Gold-label diffusion initialization:
  `DenoisingRecursionModels/models/recursive_reasoning/rm.py`,
  `RecursiveReasoningCore.diffusion_state`.
- Fully masked inference initialization:
  `DenoisingRecursionModels/models/recursive_reasoning/rm.py`,
  `RecursiveReasoningCore.inference_state`.
- Current inference remasking:
  `DenoisingRecursionModels/models/recursive_reasoning/rm.py`,
  `RecursiveReasoningModel.update_drm_eval_carry`.
- Current supervised token and exact-grid metrics:
  `DenoisingRecursionModels/models/losses.py`, `ACTLossHeadV2`.
- Current schedule implementation:
  `DenoisingRecursionModels/diffusion/schedulers.py`.

The existing `q_head` is not the proposed RL mechanism. It is trained with a
binary correctness target, and DRM inference halting is externally controlled.

## Proposed Policy

For a partially masked grid state \(z^{t-1}\), the model produces logits over
the grid vocabulary at every position.

### Value action

Sample proposed tokens rather than taking `argmax`:

\[
\hat{z}^{t}_{k} \sim
\operatorname{Categorical}(\operatorname{softmax}(\ell^{t}_{k}/\tau_{\rm tok}))
\]

Record the sampled token and its old-policy log-probability.

### Position action

Let the scheduled number of cells committed at step \(t\) be \(K_t\). Define
the confidence score for position \(k\) as the log-probability of its sampled
token. Sample \(K_t\) positions without replacement using a Plackett-Luce
distribution:

\[
p(u_i=k) \propto
\exp\left(\log p_\theta(\hat{z}^{t}_{k}\mid z^{t-1}) /
\tau_{\rm pos}\right)
\]

Commit those cells and remask the remaining cells. Record the
ordered selected positions and their old-policy log-probabilities.

The final step must commit the complete canvas.

This is an intentional DRM-specific generalization of the paper's monotonic
absorbing-mask process. Mask-Aware Policy Gradients samples only positions
that remain masked and permanently preserves previously revealed tokens. DRM's
deployed `update_drm_eval_carry`, by contrast, predicts the complete 30x30
canvas again and may remask or revise any position at every step. The
implemented RL trajectory therefore samples values and a Plackett-Luce retain
set over the complete canvas at each boundary. Restricting it to only the
currently masked positions would train a different monotonic sampler than the
one DRM actually deploys.

### Trajectory record

For each sampled trajectory, retain enough information to recompute selected
policy boundaries:

- input and support context;
- partial grid at each retained boundary;
- diffusion timestep;
- sampled cell values;
- ordered committed positions;
- old value log-probability;
- old position log-probability;
- final predicted dimensions and grid; and
- terminal reward components.

Rollout generation should run under `torch.no_grad()`. Gradient-bearing
forwards should recompute only the selected boundaries during optimization.

## Reward

Use only labeled training or synthetic tasks. Do not use hidden evaluation
answers.

Initial shaped reward:

\[
R =
2.0\,R_{\rm exact}
+ 0.5\,R_{\rm dimensions}
+ 1.0\,R_{\rm cells}
- 0.25\,R_{\rm invalid}
\]

where:

- \(R_{\rm exact}=1\) only when dimensions and every valid output cell match;
- \(R_{\rm dimensions}=1\) when predicted output dimensions are correct;
- \(R_{\rm cells}\) is accuracy over the true valid output region;
- \(R_{\rm invalid}\) penalizes non-padding predictions outside the predicted or
  true valid region.

Do not compute dense accuracy over the entire padded canvas. That would make
background and padding prediction an easy reward hack.

After the policy produces enough exact successes per rollout group, ablate a
more exact-heavy reward and eventually test:

\[
R = R_{\rm exact}
\]

Group-normalize rewards for each task:

\[
A_i = \frac{R_i-\operatorname{mean}(R)}
{\operatorname{std}(R)+\epsilon}
\]

Groups with no reward variance should contribute no policy-gradient update,
though they may still contribute the mixed supervised loss.

## Optimization Objective

Start with a GSPO/GRPO-style clipped objective. Compute sequence-level
importance ratios separately for:

- sampled cell values; and
- sampled commit/remask positions.

Clip the two ratios separately before combining their losses. Retain either a
small KL penalty to the frozen pretrained reference or an explicit entropy
bonus during the pilot. This is important because candidate diversity is a
first-class ARC metric.

Mix RL with the original denoising loss:

\[
\mathcal{L} =
\lambda_{\rm RL}\mathcal{L}_{\rm RL}
+ \lambda_{\rm SFT}\mathcal{L}_{\rm denoise}
\]

Initial proposal:

- 75% RL examples and 25% supervised denoising examples, or an equivalent
  loss mixture;
- learning rate between `1e-6` and `3e-6`;
- full dense-model fine-tuning for the first implementation;
- gradient norm clipping;
- frozen reference checkpoint;
- no update to hidden evaluation-task labels or states.

The July 2026 mask-aware paper uses probabilistic remasking for RL rollout
generation but reports evaluation with confidence-based unmasking. It performs
12 GSPO inner updates, clips token and position ratios separately at
`3e-4`/`4e-4`, and uses no KL term. The queued DRM GSPO arm retains those
separate clipping widths but begins with four inner updates because ARC's
support-only batches are much smaller and prior DRM RL improvements have been
checkpoint-sensitive. Confidence AIRV-32/128 is therefore the aligned
confirmation path; a 12-update arm is conditional on the four-update result,
not an unbounded automatic queue addition.

An August 10 primary-source audit found one unresolved paper-level ambiguity
that should remain explicit. Section 3 and Equation 9 define the position
score as the log-probability of the **sampled token**, while the experimental
description says the score is the model's maximum logit at each position.
Those policies differ whenever temperature sampling does not draw the modal
token. The [official repository](https://github.com/Haran71/mask-aware-policy-gradients/tree/f075d75fe202d35fe615afef2eefebcdb724a45d) at commit
`f075d75fe202d35fe615afef2eefebcdb724a45d` still contains only a README saying
that code will be released, so executable source cannot resolve the mismatch.
The current DRM implementation follows Equation 9: it samples token values,
uses their categorical log-probabilities as Plackett--Luce scores, and replays
that same joint action. It should therefore be described as the
**equation-matched sampled-token variant**, not an unqualified exact
reproduction of the paper's reported experiment. If position-aware RL wins a
matched control, the first attribution follow-up is sampled-token score versus
maximum clean-token log-probability with identical rollouts, retained
boundaries, optimizer updates, and AIRV—not another compound scheduler arm.

The dense DRM trunk is small enough that full-model post-training should be
simpler than introducing LoRA into the custom recurrent layers. Parameter-
efficient variants can be tested later if memory requires them.

## Minimum Pilot

Use the best stable pretrained ID-free/support-context DRM checkpoint.

Suggested initial settings:

| Setting | Pilot value |
| --- | ---: |
| Rollouts per task \(G\) | 6 |
| Inference steps | 16 |
| Token temperature | 0.8-0.9 |
| Position temperature | 0.5 |
| Gradient boundaries per trajectory | 4 |
| Policy epochs per rollout batch | 1 |
| Reference model | Frozen pretrained checkpoint |
| RL learning rate | `1e-6` |
| Supervised mixture | 25% |
| Initial optimizer steps | 500-1,000 |

The current 16-step sampler invokes a substantial recurrent computation at each
step. Begin by recomputing four sampled boundaries instead of backpropagating
through all 16. If the pilot is promising, compare 4, 8, and 16 boundaries.

## Implementation Plan

### Phase 0: Baselines

- [x] Select and record the exact pretrained checkpoint.
- [x] Evaluate it with the fixed comparison suite and seeds.
- [x] Record pass@1/2/5/10/32, oracle pass@K, cell accuracy, dimensions,
  unique candidates, runtime, and memory.
- [x] Measure the pretrained model's reward variance for grouped stochastic
  trajectories before performing any updates.

Stop if nearly every rollout group has zero reward variance even with shaped
reward. In that case, first improve sampling or use a short reward-weighted
imitation warm-up.

### Phase 1: Stochastic Rollout Sampler

- [x] Add categorical cell-value sampling with configurable temperature.
- [x] Restrict sampling to valid output positions and legal grid tokens.
- [x] Add Plackett-Luce commit-position sampling without replacement.
- [x] Preserve the existing deterministic sampler as the default.
- [x] Record and replay value and position log-probabilities exactly.
- [x] Add deterministic-seed tests for rollout reproducibility.
- [x] Add tests that the final step commits all valid positions.
- [x] Add tests that stored old log-probabilities match immediate
  recomputation before any optimizer update.

### Phase 2: RL Trainer

- [x] Generate grouped trajectories under `no_grad`.
- [x] Implement verifier reward components and group-relative advantages.
- [x] Implement separate value and position importance ratios and clipping for
  replayed rollout batches (`policy_epochs > 1`).
- [x] Add entropy regularization. A frozen-reference KL remains unimplemented.
- [x] Mix in the existing supervised denoising loss.
- [x] Save optimizer-resumable atomic checkpoints.
- [x] Log reward variance, exact success rate, entropy, unique final grids,
  throughput, peak memory, separate token/position ratios, and clipped
  fractions. Frozen-reference KL remains unimplemented.

### Phase 3: Controlled Ablations

- [ ] Token/value policy only; keep current random remasking.
- [ ] Position policy only with sampled values but stop-gradient value loss.
- [ ] Joint value plus position policy.
- [ ] Shaped reward versus exact-only reward.
- [ ] No supervised mixture versus 25% supervised mixture.
- [ ] No KL versus small KL.
- [ ] Four versus eight versus all sixteen recomputed boundaries.
- [ ] Group sizes 4, 6, and 8 if throughput permits.

The key comparison is token-only RL versus joint token-and-position RL. This
tests the central claim of mask-aware policy gradients rather than merely
testing whether generic reward fine-tuning helps.

### Phase 4: Full Evaluation

- [~] Run the same checkpoint, TTT, augmentation, AIRV, and aggregation
  protocol for baseline and RL models. The initial pre-TTT RL comparison was
  superseded on 2026-07-20 by the cleaner post-TTT experiment: run one shared
  2,000-step TTT stage, fork the exact adapted checkpoint into a no-RL control
  and a 1,000-step mask-aware RL treatment trained only on the support-derived
  `train` split, then run the same complete AIRV-1000 evaluation on both.
  Query labels remain isolated in the `test` split. The exact launcher is
  `scripts/run_maskaware_rl_full_ttt_airv_compare_gh200.sh`; results are
  written under
  `runs/maskaware_rl_postttt2k_airv1000_20260720/`.
- [~] Run the matched inference-policy ablation used to expose the learned
  position policy: random versus confidence remasking, each on the shared-TTT
  control and post-TTT RL checkpoint. All four AIRV-1000 evaluations use the
  explicit seed `424242`, avoiding the default checkpoint-step-dependent RNG.
  The queued launcher is
  `scripts/queue_maskaware_rl_inference_ablation.sh`; results are written under
  `runs/maskaware_rl_postttt_inference_ablation_airv1000_20260720/`.
- [~] Correction: the 2k-TTT branch above was stopped because the intended
  source already had 20k TTT updates on the identical AIRV-1000 suite. The
  definitive experiment reuses that exact TTT-20k checkpoint with zero
  additional TTT, forks a no-update control and a 1,000-step support-only RL
  treatment, then evaluates both under fixed-seed confidence and random
  remasking. Launcher:
  `scripts/run_maskaware_rl_from_ttt20k_airv_compare_gh200.sh`. Results:
  `runs/maskaware_rl_from_ttt20k_airv1000_20260720/`.
- [ ] Use identical inference temperatures and random seeds where applicable.
- [ ] Report model-only results separately from reranking or voting gains.
- [ ] Inspect exact candidates gained and lost, not only aggregate rates.

## Success Criteria

Proceed beyond the pilot only if all of the following hold on held-out
families:

1. pass@1 or pass@2 improves beyond seed noise;
2. oracle pass@32 does not materially regress;
3. unique-candidate count does not collapse by more than 20%;
4. exact successes appear in enough rollout groups to sustain RL updates;
5. KL, entropy, and importance ratios remain stable; and
6. the runtime multiplier is justified by the measured accuracy gain.

After the two-seed width-2048 result, a single selected checkpoint on the
30-task holdout is no longer sufficient evidence. For every new objective:

- use one training seed to select the checkpoint and freeze that step before
  launching replication seeds;
- keep the evaluator seed fixed within each paired control/treatment
  comparison, but repeat at least one independent training seed;
- require the direction to survive both AIRV-32 and AIRV-128 without trading a
  pass@2 gain for a larger pass@1 loss;
- report paired query-level gains and losses, oracle coverage, correct rank,
  votes, score, and unique-candidate count; and
- transfer only the surviving arm to the complete support-adapted ARC-1.5 and
  ARC-2 suite. A score increase that never changes rank is mechanistic evidence,
  not an accuracy result.

A particularly promising result would be a pass@1/pass@2 gain with unchanged
or improved oracle pass@32. A pass@1 gain accompanied by severe oracle pass@K
loss should be treated as policy collapse, not a clear improvement.

## Risks and Controls

### Sparse exact reward

Use shaped reward initially and measure within-group variance. Do not infer
that RL failed if an exact-only cold start produces no gradient.

### Padding/background reward hacking

Score correct dimensions separately and compute cell accuracy only over the
true valid region. Penalize invalid-region emissions.

### Candidate collapse

Track unique grids and oracle pass@K, retain entropy or reference KL, and keep a
supervised-loss mixture.

### Synthetic-family overfitting

Split by generator family, not merely by individual puzzle. Never tune
hyperparameters on the final ARC evaluation set.

### Excessive compute

Generate trajectories without gradients, batch the group dimension, and
recompute a subset of trajectory boundaries for policy updates.

### Mislabeling supervised TTT as RL

Leave-one-out TTT on known support outputs already has direct gold supervision
and is likely more sample-efficient with cross-entropy. The proposed RL stage
is primarily for post-training the global denoising and commitment policy, not
for replacing supervised task adaptation.

## Expected Outcome

The most plausible benefit is better error recovery and better ordering of
cell commitments along self-generated trajectories. This experiment should
not be expected, by itself, to create missing combinatorial search procedures.
Its value is in correcting a concrete train/inference mismatch and directly
optimizing exact terminal ARC behavior while preserving a measurable candidate
distribution.

## Additional Diffusion-RL Directions

### Clipped rollout reuse (GSPO)

An implementation audit found an important naming distinction. The completed
DRM arms generate trajectories from the current parameters and perform exactly
one optimizer update before drawing fresh trajectories. Their behavior-policy
and update-policy likelihoods are therefore equal at replay time. They are
valid on-policy **group-relative REINFORCE** updates with both token and
position gradients, but clipping cannot do anything and they are not the
multi-update GSPO procedure used by the mask-aware diffusion paper.

[Mask-Aware Policy Gradients](https://arxiv.org/abs/2607.15200) reports twelve
inner gradient updates per generated batch, separately clipping the normalized
token and remasking-position importance ratios at `1-3e-4` and `1+4e-4`.
This follows [Group Sequence Policy Optimization
(GSPO)](https://arxiv.org/abs/2507.18071), whose length-normalized
sequence-level ratios align one scalar terminal reward with one complete
sample rather than applying unrelated token-level ratios.

The DRM trainer now exposes this distinction explicitly:

- `--policy-epochs=1` is the prior path and preserves the original objective;
- values above one reuse the same rollout batch and activate separate
  length-normalized token and Plackett--Luce position ratios;
- asymmetric clipping defaults to the paper's `3e-4`/`4e-4` widths;
- W&B records mean ratios, clipped fractions, rollout steps, and actual
  optimizer-update counts; and
- token-exact credit is rejected with multi-epoch replay until its per-cell
  behavior likelihoods are retained, preventing an invalid off-policy dense
  objective.

A direct equation-level audit against the paper's Appendix F confirms the
likelihood scope: the StepMerge token component contains only positions
retained at that macro-boundary, while the position component is the
Plackett--Luce selected-prefix likelihood. DRM computes the mean retained-token
log-probability and mean selected-prefix log-probability separately, which is
the length normalization required before forming the two GSPO ratios. A new
fixed-action regression test samples tokens/order once and verifies exact
recomputation of both normalized likelihoods and entropy before any update.
The intentional architectural difference remains that DRM may revise/remask
the full grid between boundaries rather than using the paper's monotonic
absorbing unmasking path.

The first bounded arm uses four rather than twelve inner updates for each of
200 rollout batches. It intentionally matches the one-epoch arm's number of
generated batches, not optimizer updates or wall clock, and records all eight
25-rollout milestones. This answers whether stable sample reuse helps before
paying for the paper's full 12-update setting. It is queued after the two
simpler credit-assignment screens so it cannot delay the requested conjoint
pretraining or full-suite evaluation. Launcher:
`scripts/run_gh200_w2048_gspo4_rl.sh`; intended run:
`runs/drm_w2048_step1600k_ttt5k_gspo4_rl_20260809/`. The current complete
local suite passes (`645 passed`).

A paper-faithful **GSPO-12 confirmation** is now queued behind all four
prespecified screens. It is conditional rather than automatic: GSPO-4 must
lexicographically improve random AIRV-32 pass@2, pass@1, or pass@5 without a
pass@2/pass@1 regression; a cell-accuracy-only gain does not qualify. A failed
gate writes an explicit skipped decision and consumes no GPU training time. A
passed gate repeats the matched 200 rollout batches with twelve clipped inner
updates (2,400 optimizer updates), selects from the same eight milestones,
and confirms under confidence AIRV-32/128. This separates the published
rollout-reuse regime from an unbounded follow-up chosen after seeing results.
Launcher: `scripts/run_gh200_w2048_gspo12_confirmation.sh`; intended run:
`runs/drm_w2048_step1600k_ttt5k_gspo12_rl_20260809/`.

The highest-priority new arm is **self-generated denoising progress
modulation**, adapted from
[DACA-GRPO](https://arxiv.org/abs/2605.16342). DACA records how the model's
log-probability for its own eventual completion changes between denoising
states, standardizes those changes separately at each step across the rollout
batch, and multiplies the terminal advantage by
`1 + lambda * standardized_progress`. Its paper reports that the default
`lambda=0.1` is the best or tied-best setting for its longer generations and
that progress scoring is particularly effective on tightly coupled grid-like
constraint tasks. Unlike the failed token-exact arm, this signal does not add
a separate gold-cell objective: the verifier's terminal advantage retains its
sign and progress only redistributes emphasis across the trajectory.

DRM remasking is non-monotonic, so a token does not have the single permanent
"birth step" assumed by DACA. The implemented DRM analogue therefore
modulates the complete token-plus-position policy action at each retained
boundary. For adjacent retained boundaries, both policies score the same final
sampled grid on positions still masked in the later boundary state. The mean
log-probability change is the progress delta; the terminal boundary
extrapolates the most recent observable delta. Four retained snapshots add
about 12 MiB of CPU belief-state storage for the matched 64-trajectory update,
without another model forward. `--denoising-progress-coef 0` does not collect
the snapshots and preserves the old objective exactly.

The implementation and focused remote checks pass, and the current complete
local DRM suite is `645 passed`. The coefficient-`0.1`, seed-`820081` arm is queued after
the conjoint-50k full evaluation and ahead of the gold-potential arm. It trains
200 matched updates, evaluates all eight 25-step milestones under random
AIRV-32, then evaluates the selected checkpoint under confidence AIRV-32 and
AIRV-128. Launcher:
`scripts/run_gh200_w2048_denoising_progress_rl.sh`; intended run:
`runs/drm_w2048_step1600k_ttt5k_denoising_progress_rl_20260809/`.

The 2026-08-10 live queue audit confirms this is the sole GPU-producing arm
that becomes eligible directly from the conjoint full-evaluation marker. The
conjoint RL-transfer factorial has an additional serialized RemeDi predecessor,
so the two cannot race for the released GH200. The denoising-progress source
config, step-5,000 checkpoint, and ARC-2 holdout30 data root all exist; its
three focused remote tests and bytecode compilation pass, and its durable
preflight marker is already written. No GPU work was started early.

A subsequent equation-level audit against DACA-GRPO v1 confirms the queued
arm preserves the transferable parts of the published DPS definition: both
snapshots score the model's own final completion on the identical future-mask
set; deltas are z-scored separately at each retained boundary across the
rollout batch; `lambda=0.1` is the paper default; and the terminal boundary
copies the preceding observable delta. The deliberate difference is causal
and explicit. Published DPS assigns each token the delta at its single
irreversible birth step, but DRM can revise and remask cells. DRM therefore
uses a coarse interval delta to modulate the complete retained token-plus-
position action. Treating revisions as monotonic token births would be less
faithful to the actual policy. Non-finite coefficients now fail closed rather
than silently disabling the arm.

The historical executable arm is no longer the first DPS experiment allowed
to acquire the GPU. It used the older ARC-2 holdout30 source, Adam-Atan2, and
eight query-label-ranked checkpoints, which is useful only for continuity
with that older queue. A new matched full-suite launcher,
`scripts/run_gh200_w2048_conjoint_dps_fullsuite.sh`, now runs first. It reuses
the conjoint factorial's fixed scalar AdamW-125 checkpoint and trains only one
`lambda=0.1` treatment from the same query-label-free annealed-conjoint
post-TTT source, seed, 758 support pairs, two online complete views, and four
replay boundaries. There is no checkpoint selection.

The treatment and reused scalar control are evaluated on all ARC-1.5 hard100
and ARC-2 full120 tasks at AIRV-32. A positive combined or ARC-2 pass@2/pass@32
screen licenses matched AIRV-128, explicitly labeled query-label-informed.
The new remote launcher SHA-256 is
`6beff55fc250f9c84b66b9abf491484d1e832aacc76320d036faed5449057d3a`;
its launcher and focused DPS tests pass `4/4` and `3/3`. Persistent session
`drm_w2048_conjoint_dps_fullsuite_20260810` waits on the conditional DPR
terminal marker. The historical DPS waiter now additionally waits for
`DPS_FULLSUITE_TERMINAL`, preventing a race and giving the current-source,
full-suite comparison priority. No DPS accuracy result exists yet.

DACA-GRPO's other component, stratified masking likelihood, is deliberately
not queued for ARC. The authors exclude it from short, tightly constrained
Sudoku and Countdown outputs because showing most positions while predicting
the remainder turns training into easy gap filling and can collapse fully
masked generation. ARC grids have the same applicability warning, and DRM
already trains directly on corrupted output states rather than relying on the
paper's fully masked mean-field likelihood proxy. Progress modulation is the
cleaner component to transfer.

A more expensive option is a **training-only boundary value head**, as in
[CAPR](https://arxiv.org/abs/2606.04396). The full CAPR method is broader
than a critic: it maintains a confidence/entropy/stability path state, forks a
small number of sibling suffixes from cached prefixes, prunes them, trains a
slowly targeted block critic with TD/GAE, and adds KL, chi-square, and solved-
rollout self-distillation terms. Its critic does not replace the terminal
group-relative advantage. It softmaxes block advantages into mean-one weights
and uses a calibration gate to blend those weights with the flat advantage;
the head and branching machinery are removed at inference.

The first defensible ARC transfer is therefore implemented as a **critic-only
ablation**, not labeled as full CAPR. Each retained boundary supplies a
detached pooled recurrent latent, normalized timestep, mask fraction,
mean/std token confidence and entropy, committed-token probability and
agreement, and latent RMS. Verifier rewards and target labels are deliberately
excluded from the feature vector. A zero-output 256-wide MLP predicts expected
terminal verifier reward; a Polyak-`0.995` target produces GAE (`gamma=1`,
`lambda=0.95`), while the online critic fits Monte-Carlo terminal returns with
Smooth-L1 at `3e-4`. Boundary residuals are group-normalized and replace 10%
of the terminal policy credit through a convex `0.9 * terminal + 0.1 * critic`
blend. They are not added on top of the baseline objective: an audit caught
that the earlier additive form would begin as approximately a 1.1x ordinary
policy-gradient update and confound learned credit with increased RL weight.
With the zero-initialized critic, terminal-only GAE has a known positive
`(gamma * lambda)^distance` boundary scale. Ordinary group standardization
would cancel it, but the actual two-view generalized objective contains a
nonlinear consistency term and would not. The implementation therefore divides
out this known decay before local/coupled-view normalization. Direct tests now
show exact neutral-start equality for both ordinary groups and the deployed
two-view generalized-GRPO calculation. The convex blend consequently starts
on the baseline gradient. The critic, its optimizer, and its
checkpoints remain separate from deployable DRM weights and are discarded for
AIRV, so inference cost and policy architecture are unchanged.

This is the principled version of "train a head to decide whether the answer
is correct": estimate expected terminal verifier reward from self-generated
partial states, rather than classify an already-finished grid. DRM's existing
`q_head` is not calibrated for that role. The implementation is default-off,
the current complete local suite passes (`645 passed`), and the corrected
remote critic preflight passes (`7 passed`). Its 200-update/milestone screen is persistently queued
after DPS, entropy-boundary, trajectory-delta, and GSPO so it cannot alter their prespecified
results. Launcher: `scripts/run_gh200_w2048_path_critic_rl.sh`; intended run:
`runs/drm_w2048_step1600k_ttt5k_path_critic_rl_20260809/`.

This remains intentionally narrower than full CAPR: it does not branch or
prune sibling suffixes, add KL/chi-square/self-distillation losses, or use
critic-guided inference. DPS tests whether the trace alone is sufficient;
GSPO tests clipped rollout reuse; this arm isolates whether a learned path
baseline adds value beyond both mechanisms.

A fresh read of the full CAPR specification sharpens the next fidelity step.
The paper uses an analytic per-position PathGRU over confidence, top-token
stability, normalized entropy, and certainty; a midpoint fork with two sibling
suffixes; block reward mass `0.20`; critic `gamma=0.99`, GAE `lambda=0.95`,
Polyak update `0.005`, and a calibration multiplier
`q=b_best^2/(b_best^2+L_value^2)`. Its mean-one block softmax only redistributes
the terminal GRPO advantage, and all path machinery is removed at inference.
Our queued latent-pool screen contains neither the analytic path memory nor
this calibration gate, so it cannot be reported as CAPR. If its disjoint
outer-task gate passes, implement the calibrated block reweighting before
adding midpoint branches. If it fails, screen the analytic PathGRU features
against the same frozen buffers before concluding that CAPR-style credit is
unhelpful; changing the features and adding branches simultaneously would
destroy causal attribution.

[Entropy-Guided Stepwise Policy Optimization](https://arxiv.org/abs/2603.12554)
suggests two intermediate ablations before a learned critic. The first is now
implemented: replace the four uniformly spaced replay boundaries with the four
highest-entropy boundaries observed in each rollout batch. DRM already
computes mean token entropy at all 16 steps. An online bounded top-k reservoir
scores every eligible state but copies recurrent tensors to CPU only when a
state enters the reservoir, so it adds no model forward and never retains more
than four states. Ties favor later states, the retained records are restored to
trajectory order before replay, and W&B logs their mean/min/max indices and
selection entropy. The default remains `uniform`, preserving every prior run.

This label-free arm is matched to the original generalized REINFORCE settings
(200 rollout batches, seed `820081`, two augmentation views, group four,
Adam-atan2 `1e-6`) and changes only
`--gradient-boundary-selection entropy_topk`. It runs after DPS and before the
label-informed trajectory-potential diagnostic, evaluates all eight random
AIRV-32 milestones, and confirms the selected checkpoint with confidence
AIRV-32/128. Launcher:
`scripts/run_gh200_w2048_entropy_boundary_rl.sh`; intended run:
`runs/drm_w2048_step1600k_ttt5k_entropy_boundary_rl_20260809/`.

The second EGSPO ablation is now implemented as a conditional final arm. The
paper's exact coefficient is more specific than the earlier shorthand: for
terminal reward `r`, greedy one-shot reward `r_g`, and coefficient `lambda`, it
uses `r + lambda * (r - r_g)` and centers that complete coefficient across
the rollout group separately at each selected boundary. DRM uses the same
construction before its existing group/two-view normalization. The greedy
completion preserves already committed cells and argmax-fills only cells still
masked in that boundary state from the proposal logits already captured during
rollout, so it requires no additional model forward. The boundary-specific
delta asks how much iterative denoising improved over that state's immediate
clean-grid proposal.

The first pilot uses `lambda=1`, the same four entropy-selected boundaries,
200 rollout batches, group four, two online views, batch eight, Adam-atan2
`1e-6`, and seed `820081`. W&B logs greedy one-shot reward/exact/dimensions/
cell/invalid metrics, terminal-minus-greedy delta, effective reward, and active
group fraction. This is a documented DRM adaptation rather than an exact
reproduction: the paper selects top-K steps per completion and optimizes token
actions, whereas DRM shares batch-mean top-K boundaries and retains its
token-plus-probabilistic-remasking action. The run is gated on DPS or entropy-
top-k improving random AIRV-32 exact ranks without a pass@1/pass@2 regression,
and is placed after every prespecified arm so it cannot change their order. A
failed gate writes an explicit skip artifact. Launcher:
`scripts/run_gh200_w2048_egspo_sa_rl.sh`; intended run:
`runs/drm_w2048_step1600k_ttt5k_egspo_sa_rl_20260809/`. Focused tests cover
the exact coefficient equation, preservation of committed cells, snapshot
capture, and complete boundary-specific group-credit construction; the full
local DRM suite passes (`645 passed`).

### Likelihood-free guided denoiser self-distillation

[Guided Denoiser Self-Distillation](https://arxiv.org/abs/2605.29398) is the
most distinct next optimizer if trajectory-policy gradients remain noisy. It
solves a reverse-KL-regularized policy-improvement problem by converting the
reward advantage into an advantage-shifted teacher denoiser, then fits the
current denoiser with squared centralized-logit matching. Token-level logit
centralization removes the unknown normalization constant and prevents logit
scale drift. The method does not estimate a final-sequence likelihood or form
an importance ratio, so it avoids the train/inference-mismatch failure mode it
attributes to ELBO-based diffusion RL.

The first DRM adaptation is now implemented and queued after the prespecified
policy-gradient arms. At each of the same four actual recurrent rollout
boundaries, it scores the sampled final grid only on target-region positions
that are still masked in that boundary state. The score is the mean sampled-
token log probability minus the detached mean over legal vocabulary entries.
It then regresses the change from the stored behavior-policy score toward
`psi * group_relative_advantage`. The remasking-position action retains the
ordinary mask-aware terminal policy gradient, and the existing `0.25` SFT
anchor remains. This is a trajectory-aligned **GDSD-inspired adaptation**, not
a paper-faithful reproduction: it uses DRM's actual recurrent states rather
than forward-remasking the completion, and it does not yet add a frozen
reference-policy term.

An equation/gradient audit of the released GDSD-TLC trainer shows that its
sequence score is mean-normalized over positions and targets `psi * advantage`,
not `psi * advantage / length`. At the unchanged behavior policy, the squared
regression therefore has initial token-gradient scale `2 * psi` relative to
length-normalized REINFORCE. The bounded pilot uses `psi=0.5` to match the
baseline's initial token-gradient scale rather than importing the paper's
planning-domain default `psi=10`. It otherwise matches the generalized
REINFORCE arm: 200 rollout batches, group four, two online augmentation views,
batch eight, Adam-atan2 at `1e-6`, uniform four-boundary replay, seed `820081`,
all eight 25-update random AIRV-32 milestones, and confidence AIRV-32/128 for
the selected checkpoint. Incompatible dense-credit auxiliaries and multi-
epoch replay fail closed for this first pilot. W&B records TLC loss, mean score
change, residual RMS, and active-row fraction.

Pure tests cover centralized-score shift invariance, illegal mask-token
handling, exact reward-guided gradients, inactive rows, and selective behavior-
context capture plus an end-to-end replay/backward check at the unchanged
behavior policy. The full local suite passes (`645 passed`). Launcher:
`scripts/run_gh200_w2048_gdsd_tlc_rl.sh`; intended run:
`runs/drm_w2048_step1600k_ttt5k_gdsd_tlc_rl_20260809/`. It is included in the
fail-closed final queue consolidation.

### Final-clean-action GRPO on forward-reconstructed states

[UDM-GRPO](https://arxiv.org/abs/2604.18518) identifies two coupled failure
modes in naive discrete-diffusion GRPO: early intermediate predictions are
high-entropy actions that may not deserve the terminal reward, and model-
generated reverse trajectories drift away from the forward-corruption states
seen during pretraining. Its remedy treats the final clean sample as the action
at every optimization timestep and reconstructs training states by applying the
known forward process to that rewarded sample. The paper's reduced-step result
further favors three high-noise timesteps over all-step replay.

This fills a real gap in the DRM factorial. GDSD-TLC already scores the final
sample as the value action, but only on actual backward/recurrent rollout
states. TraFL and RSPO already forward-mask the final sample, but optimize
reference-relative flow/score objectives rather than GRPO. The new
`udm_grpo` objective combines the remaining cell: generate the final grid with
the deployed stochastic DRM trajectory, preserve its group-relative ARC
advantage, and advantage-weight that exact grid's categorical likelihood from
fresh forward-corrupted states.

For each rollout it samples three timesteps from the high-noise half of DRM's
actual pretraining scheduler, masks only the sampled candidate's non-padding
cells (including EOS because it encodes grid shape), initializes scratch state
exactly as output-denoising pretraining does, and supplies both the exact
normalized scheduler timestep and realized mask fraction. The action score is
the mean ordinary log probability of the final sampled colors at cells masked
by that forward draw; it is not the centralized GDSD score. With one on-policy
update, the behavior ratio is one and differentiating this current score is the
exact first-order GRPO update. Three graphs are replayed one at a time, so peak
memory remains near one width-2,048 forward/backward graph.

The bounded ARC pilot intentionally isolates this token objective: it has no
explicit Plackett--Luce position gradient, entropy bonus, intermediate-state
auxiliary, or multi-epoch clipping. It retains the matched `0.25` SFT anchor
but omits UDM-GRPO's frozen-reference KL, which is recorded explicitly rather
than being conflated with SFT. It otherwise matches the original generalized
arm's TTT-5k source, group four, two dynamic views, batch eight, 200 rollout
batches, Adam-atan2 `1e-6`, and seed `820081`. Random AIRV-32 evaluates every
25-step checkpoint and selects by pass@2/pass@1/pass@5/pass@10/cell, followed
by AIRV-128 confirmation and candidate-rank analysis. A positive result should
be followed by a reference-KL and uniform-versus-high-noise timestep ablation;
a negative result should not be rescued by adding those degrees of freedom.

Implementation is in `models/drm_rl.py` and `train_drm_rl.py`; the launcher is
`scripts/run_gh200_w2048_udm_grpo_rl.sh`. Pure tests cover exact active-cell
action likelihood, scheduler-aligned reproducible forward corruption, and the
sign of reward-guided gradients. The complete relevant suite passes locally
and on the remote checkout (`78 passed`); the complete local DRM suite after
integration passes (`725 passed`). Session
`drm_w2048_udm_grpo_rl_20260809` is alive, uses isolated checkout
`repo_w2048_udm_grpo_20260809`, and waits for
`CTRL_SUBSAMPLE_RL_COMPLETE`, so it cannot alter any earlier experiment.

### DiPOD stabilization of forward-reconstructed UDM-GRPO

[DiPOD](https://arxiv.org/abs/2606.13795) identifies a **double-drift** failure
mode for variational diffusion policy gradients: RL can loosen the ELBO from
the true final-sample likelihood, after which the proxy gradient can drift
from the intended policy gradient. Its practical algorithm adds an unweighted
on-policy ELBO maximization term on the same rollout batch; the paper uses a
fixed coefficient `beta=0.05` across its diffusion-language experiments.

This diagnosis does **not** directly apply to DRM's ordinary mask-aware
REINFORCE arms, because those optimize the exact conditional probabilities of
the executed denoising transitions. It does apply to the queued `udm_grpo`
arm, whose final-grid policy gradient is represented through fresh
forward-corrupted denoising states. The bounded follow-up therefore changes
only that arm. For every sampled final grid it adds three uniform-pretraining-
timestep corruptions and minimizes the ordinary unweighted denoising NLL with
coefficient `0.05`; verifier advantages remain confined to the original UDM
term. The reference distribution refreshes every rollout batch. A dedicated
CUDA RNG ensures that setting the coefficient to zero leaves the original UDM
corruption and rollout streams unchanged.

The matched study repeats the UDM source, seed, optimizer, 200 updates, group
four, two online augmentation views, batch eight, SFT coefficient `0.25`, and
eight 25-update AIRV-32 checkpoints. It selects by the same pass@2/pass@1/
pass@5/pass@10/cell ordering, then runs AIRV-128 and compares directly with
the original UDM winner. The original completed UDM arm is the immutable
control; the DiPOD arm waits for the revocable-scheduler terminal marker, so
it cannot compete with or modify any prespecified experiment.

Implementation is the generic `--on-policy-elbo-*` path in
`train_drm_rl.py`, parameterized through
`scripts/run_gh200_w2048_udm_grpo_rl.sh`; the isolated entrypoint is
`scripts/run_gh200_w2048_udm_dipod_rl.sh`. A real width-512 CUDA integration
completed a rollout, UDM replay, three additional ELBO graphs, SFT anchor,
optimizer update, durable metric record, and resumable checkpoint. Its tied
two-sample verifier group correctly produced zero UDM policy loss while the
unweighted self-distillation remained active (`dipod_active_fraction=1.0`,
ELBO loss `1.4757`), demonstrating the intended objective separation rather
than an accuracy result. A second width-512 run with coefficient zero and the
same source, seed, batch, rollout, UDM, SFT, and optimizer settings exactly
matched the treatment on all 18 checked pre-update fields: verifier reward,
reward variance/activity, exact/dimension/cell/invalid metrics, unique fraction,
selected boundary and entropy, all UDM loss/log-probability/mask/timestep
metrics, and both SFT losses. Only the expected added ELBO metrics and combined
gradient norm differed (`6.1022` control versus `6.1813` treatment). This is a
direct causal/RNG-invariance check, not merely an assertion based on separate
generators. The focused RL suite passes (`104 passed`). The treatment and
control artifacts are, respectively,
`/media/jcole75/8T/arc2026-runs/rl_smoke/w512_udm_dipod_step1_20260809b/` and
`/media/jcole75/8T/arc2026-runs/rl_smoke/w512_udm_control_matched_step1_20260809c/`.
The isolated GH200 checkout is `repo_w2048_udm_dipod_20260809`; persistent
session `drm_w2048_udm_dipod_rl_20260809` and its independent monitor are
alive and waiting on `REVOCABLE_SCHEDULER_RL_COMPLETE`. Its remote focused
suite passes (`88 passed`), and the full local DRM suite passes (`760
passed`).

### GDPO-inspired quadrature for the DiPOD auxiliary

[Group Diffusion Policy Optimization
(GDPO)](https://arxiv.org/abs/2510.08554) separates two sources of diffusion-
ELBO estimator variance: the diffusion time and the conditional random mask.
Its main practical finding is that time sampling dominates, so it replaces
Monte Carlo time draws with Gaussian quadrature while retaining stochastic
masking at each fixed node. This is relevant to the queued DiPOD auxiliary,
which currently spends three forward evaluations on three independently
sampled uniform timesteps.

The matched follow-up keeps UDM-GRPO, terminal rewards, rollout seed, optimizer,
SFT anchor, DiPOD coefficient `0.05`, three ELBO forward evaluations, and all
AIRV selection settings unchanged. It replaces only the three uniform ELBO
timesteps with the three Gauss--Legendre nodes on `[0,1]`, using normalized
weights `5/18, 4/9, 5/18`; the corruption masks remain independently sampled
from DRM's native masking scheduler. This should lower the variance of the
on-policy self-distillation term at identical network-evaluation count.

This arm is **GDPO-inspired, not full GDPO**. It does not replace DRM's exact
executed-action likelihood with an ELBO importance ratio, does not add inner
policy epochs, and does not change the group-relative reward advantage. Those
choices preserve a one-variable comparison with DiPOD and avoid discarding
DRM's unusually exact token/remasking action accounting.

The implementation is `quadrature_uniform` for
`--on-policy-elbo-timestep-region` in `train_drm_rl.py`; its isolated launcher
is `scripts/run_gh200_w2048_udm_dipod_quadrature_rl.sh`. Direct tests verify
the fixed shared timestep nodes, exact quadrature weights, stochastic valid-
cell masks, finite backward pass, and serialized launcher contract. The
focused local suite passes (`116 passed`) and the isolated GH200 suite passes
(`99 passed`). The ordinary-DiPOD and quadrature checkouts use the identical
trainer SHA-256
`637ef6f55498ab1734449d8486c67b0f552887c51ae9c1b49c9138c1609cfa13`;
their active estimator setting is therefore the only code-path difference.
Before launching, the quadrature wrapper also requires the completed control
manifest to contain that same trainer hash, coefficient `0.05`, three mask
samples, and `uniform` timestep sampling; any mismatch aborts rather than
silently weakening the matched comparison.
Session `drm_w2048_udm_dipod_quadrature_rl_20260809` and its
monitor are alive in checkout `repo_w2048_udm_dipod_quadrature_20260809`,
waiting on the ordinary UDM+DiPOD marker before they can use the GPU.

### Behavior-referenced pairwise trajectory preferences

[dTRPO](https://arxiv.org/abs/2603.18806) supplies a lower-variance offline
alternative to scalar policy gradients. It forms chosen/rejected completion
pairs, estimates current-versus-reference trajectory ratios only on newly
unmasked tokens at sampled diffusion states, and optimizes a DPO log-sigmoid
preference objective. Its ratio reduction is exact for a monotonic absorbing
mask process because schedule factors cancel between policy and reference.

The first DRM transfer is deliberately narrower and online. Every rollout
already stores the behavior policy's exact length-normalized token likelihood
and Plackett--Luce remasking-position likelihood at each retained recurrent
boundary. For each four-sample prompt/view group, order every pair whose shaped
verifier rewards differ, and minimize

\[
-\log\sigma\left(\beta\left[(\ell_\theta^+-\ell_{\rm old}^+)
-(\ell_\theta^--\ell_{\rm old}^-)\right]\right).
\]

Tied pairs and all-tied groups contribute no preference gradient. The moving
behavior policy is the reference, so a second frozen width-2048 model is not
required. Token and position log likelihoods are combined using the existing
position coefficient, making the objective responsive to both grid values and
remasking order. Two online augmentation views remain, but preferences are
formed within each view's group; this pilot does not add the earlier nonlinear
cross-view advantage.

Because DRM likelihoods are mean-normalized instead of the paper's token sum
multiplied by a block horizon, importing dTRPO's `0.05` coefficient would make
the initial gradient much too small. With four candidates, all-pairs DPO at
zero margin gives an extreme candidate an approximate score-gradient
coefficient of `beta/4`, matching the scale of unit-advantage four-sample
REINFORCE at `beta=1`. The bounded pilot therefore uses `beta=1`, 200 fresh
rollout batches, one update per batch, group four, two views, batch eight,
four uniform replay boundaries, Adam-atan2 `1e-6`, SFT `0.25`, and seed
`820081`. W&B records loss, pair margin, verifier gap, pair count, and active
group fraction. The implementation fails closed if combined with dense or
critic credit auxiliaries.

This is not paper-faithful dTRPO: it is online rather than a fixed offline
preference corpus, uses the rollout behavior model rather than the original
frozen source as reference, and retains DRM's non-monotonic position action.
It directly tests the useful question raised by our seed-sensitive GRPO
results: whether relative candidate ordering is easier to learn from explicit
within-group comparisons than from standardized scalar advantages. The arm
runs after the conditional EGSPO-SA decision and before TraFL, so it cannot
alter the ordering or selection rules of earlier screens. TraFL and final
consolidation both wait for its random AIRV-32 selection and confidence
AIRV-32/128 confirmation. Launcher:
`scripts/run_gh200_w2048_pairwise_dpo_rl.sh`; intended run:
`runs/drm_w2048_step1600k_ttt5k_pairwise_dpo_rl_20260809/`.

### Forward-noised frozen-reference D2-DPO control

[Preference-Based Alignment of Discrete Diffusion Models
(D2-DPO)](https://arxiv.org/abs/2503.08295) identifies a distinct preference
estimator that should not be conflated with the queued trajectory-DPO arm.
For each preferred/rejected final grid it independently samples a forward-
masked state at clean fraction `t`, then compares current-versus-frozen-
reference log probabilities of reconstructing the corresponding clean tokens.
For an absorbing mask process the per-example score is the masked clean-token
log-ratio sum weighted by `1/(1-t)`. The paper's optional reverse remasking
rate `eta` cancels between the current and reference policies and only changes
that weight to `(1+eta*t)/(1-t)`. It therefore does **not** provide gradient to
DRM's learned or confidence-based position scheduler.

This differs causally from `group_pairwise_dpo_loss`: the existing arm scores
the actually executed reverse trajectory, includes both token and
Plackett--Luce position likelihood, and uses the rollout behavior policy as a
moving reference. D2-DPO instead asks whether lower-variance forward-noised
final-grid preferences against a fixed source are easier to learn. ARC can
construct preferences from support-only shaped verifier rewards; held-out
query outputs must never define either ordering or valid-cell masks.

`discrete_diffusion_dpo_loss` now implements the paper's masking-state
equations 25--26, including frozen-reference detachment, exact time/remasking
weight, inactive-mask diagnostics, finite-value guards, and explicit separation
from executed-trajectory DPO. It also accepts a Monte Carlo leading dimension
for the variance-reduced estimator in
[LLaDA 1.5 / VRPO](https://arxiv.org/abs/2505.19223). VRPO identifies the
variance of the stochastic ELBO likelihood-ratio score as the quantity that
drives the bias and variance introduced by the outer nonlinear DPO loss. At a
fixed budget, its optimal allocation samples one corruption at each of several
different diffusion times rather than several corruptions at one time. It also
uses the identical sampled time and corruption mask for the current and frozen
reference estimates of a response, increasing their positive correlation and
reducing variance of their difference without bias.

The DRM primitive now averages the per-time current-minus-reference scores
before applying `softplus` to the preferred/rejected margin; applying DPO to
each noisy score and averaging afterward would optimize a different biased
objective. Optional normalized sample weights permit deterministic quadrature
as well as ordinary Monte Carlo. The single response mask supplied to both
current and reference scores structurally enforces VRPO's common-randomness
coupling. It reports the score-sample variance and realized sample count.
Eleven focused test cases verify the single-sample formula, multi-time
aggregation before the nonlinearity, gradient direction, reference
detachment, sample variance, zero-margin endpoint, inactive nonfinite
positions, and invalid weights/parameters.

This audit does **not** justify a new broad GH200 arm. VRPO is relevant only
when a DRM objective estimates a final-sequence likelihood through stochastic
forward corruption. Our executed-trajectory GRPO/DPO paths already record the
exact sampled token and position action log probabilities and therefore have
no ELBO estimator for VRPO to repair. The ESPO implementation already follows
the two free variance-control principles more strongly: its budget is spread
over distinct Gauss--Legendre time nodes with one stochastic mask per node,
and the same masks score current, behavior, and frozen-reference models. If
D2-DPO is licensed by the trajectory-DPO result, its first matched run should
use four distinct time samples with one corruption per time and shared
current/reference masks; `n=1` is the ablation, not the preferred default.
This is a tested loss primitive, not a training integration or accuracy result.
Do not add another GH200 arm yet: first inspect the already-prespecified
trajectory-DPO result. A D2-DPO follow-up is licensed only if that result is
ambiguous or suggests preference ordering is useful but trajectory variance is
the bottleneck; it must then use the same support rows, preference pairs,
optimizer-update count, and AIRV suite with a frozen-source reference.

### DiPO/DAPO token-action normalization is now an isolated REINFORCE ablation

[DiPO](https://arxiv.org/abs/2512.22234) exposes a normalization mismatch in
the original DRM sampled-trajectory objective. DiPO writes the discrete
diffusion policy surrogate at token-action resolution. Its initial formulation
normalizes each trajectory by its token count; the DAPO-integrated formulation
normalizes globally by the number of sampled token actions in the update.
DRM's legacy `reinforce` path instead averages selected token log probability
inside each recorded denoising boundary and then weights every recorded
boundary equally. When scheduled commit counts vary, this overweights every
cell action in a small-commit boundary relative to an action in a large-commit
boundary. Under DRM's current reverse schedule, that primarily overweights the
early small-commit boundary.

This is an estimator choice, not a correction of a demonstrated bug. The
[mask-aware policy-gradient paper](https://arxiv.org/abs/2607.15200) writes its
exact extended-trajectory score as a sum of token and unmasking gradients, but
its practical method uses GSPO with separate sequence-level token and position
ratios at subsampled StepMerge boundaries. DRM's historical per-boundary means
are closer to that practical sequence-normalized optimizer. DiPO/DAPO supplies
a competing action-normalized measure. The matched experiment asks which
measure is better for ARC's 900-cell, four-boundary updates; it must not be
described as making the existing mask-aware estimator unbiased in general.

This is not a paper-faithful DiPO reproduction. DiPO uses a deterministic
decoding schedule and therefore has no learned position action, whereas DRM's
random remasking has both sampled token values and a Plackett--Luce position
order. The defensible first experiment changes only token aggregation and
leaves the position likelihood exactly as it was. With one on-policy epoch,
the behavior/current token ratio is one at the update point and its gradient
reduces to the ordinary score-function gradient. Multiple replay epochs would
require token-level behavior ratios and clipping and are deliberately rejected
for this first ablation. Random boundary subsampling is also rejected because
dividing by the randomly realized action count would be a self-normalized,
generally biased estimate of the complete action mean. The pilot uses DRM's
fixed `uniform` replay boundaries only.

`train_drm_rl.py` now exposes
`--reinforce-token-normalization global_action_mean`, defaulting to the legacy
`boundary_mean`. The new path sums `advantage * selected_token_log_probability`
over every committed cell at every recorded boundary and divides once by the
total number of selected token actions. It retains the existing equal-boundary
normalization for the separate position-policy term. The implementation streams
one boundary at a time, supplying the shared action-count denominator without
retaining every replay logit on the GPU. It is fail-closed to one policy epoch
and the ordinary `reinforce` objective.

Six direct primitive cases prove partition invariance, exact gradients, and
invalid-input rejection. Four integration/CLI/validation/metadata cases prove opt-in
compatibility, end-to-end replay backpropagation with unequal boundary widths,
and rejection of replay epochs, random boundary denominators, tree objectives,
or other credit auxiliaries, plus an unambiguous persisted algorithm identity.
The full DRM policy suite passes `333` tests. Per-update telemetry records the
selected action count, action-weighted token log probability, normalization
mode, and replay-boundary keep-count minimum/mean/maximum. No
accuracy result exists yet. Do not add
this behind the already long GH200 queue blindly: its first run should be a
matched two-arm comparison against the best ordinary one-epoch REINFORCE arm,
changing only `boundary_mean` versus `global_action_mean`, and should report
gradient contribution by boundary width as well as pass@1/pass@2/pass@32 and
correct-candidate rank transitions. Promotion requires either improved exact
accuracy or a clearly healthier action-count/gradient allocation without loss
of top-two coverage.

### Frozen-reference trajectory-balance post-training (TraFL)

[TraFL](https://arxiv.org/abs/2605.13935) addresses a different weakness of
mode-seeking policy gradients: terminal-reward RL can concentrate probability
on only a few successful diffusion trajectories and lose top-K diversity. It
defines a reward-tilted target relative to a frozen reference model and fits a
prompt-conditioned normalizer by minimizing a trajectory-balance residual.
The DRM adaptation uses

\[
\delta = \log p_\theta(y_m\mid x,y_{\bar m},m)
- \log p_{\rm ref}(y_m\mid x,y_{\bar m},m)
- \beta\,(R-\bar R_g) + \log Z_\phi(x),
\qquad L_{\rm TraFL}=\delta^2.
\]

Here `ref` is an exact frozen copy of the selected post-TTT source model,
`R-bar_R_g` is the group-centered composite ARC verifier reward, and
`Z_phi(x)` is a learned two-layer MLP over the detached mean-pooled task
prefix. Four antithetic masks partition each candidate's non-padding
completion cells; current and reference scores are averaged across those
masked-completion views. The squared residual is first measured without an
activation graph, then replayed one score at a time with coefficient
`2*delta/K`. This is the exact first-order gradient for the sampled residual
while avoiding four simultaneous width-2048 activation graphs.

The controlled pilot uses the same post-TTT checkpoint, holdout, group four,
two online augmentation views, effective prompt batch eight, Adam-atan2
`1e-6`, SFT coefficient `0.25`, and seed `820081` as the matched RL screens.
It uses `beta=1`, four antithetic completion masks, a 256-hidden-unit
normalizer trained with AdamW `3e-4`, one online update per rollout batch, and
200 batches with checkpoints every 25. Selection is prespecified on random
AIRV-32, followed by random/confidence AIRV-32 and confidence AIRV-128
confirmation.

This preserves the paper's frozen reference, group-centered reward, learned
prompt normalizer, antithetic masked-completion estimator, and single-update
online structure, but it is an ARC adaptation rather than a literal
reproduction. It uses full-weight DRM updates instead of LoRA, four rather
than five candidates, a constant `1e-6` policy learning rate rather than the
paper's LoRA cosine schedule, the ARC verifier reward, and DRM's grid/recurrent
denoiser. It also retains the matched `0.25` SFT anchor used by the other DRM
arms, whereas the paper adds no SFT stage. The paper masks only non-EOS text
tokens; this pilot masks sampled non-padding ARC tokens *including* EOS because
the variable EOS border encodes the predicted grid shape. Each complementary
pair is kept nonempty, so its sampled mask counts cover `1..L-1` rather than
including the paper's all-masked `L` endpoint. These two estimator choices are
prespecified ARC-specific deviations and should be ablated if TraFL passes the
primary gate. The initial pilot intentionally omits remasking-boundary replay
because TraFL's objective is a completion-flow constraint, not a policy
gradient on explicit trajectory actions. Launcher:
`scripts/run_gh200_w2048_trafl_rl.sh`; intended run:
`runs/drm_w2048_step1600k_ttt5k_trafl_rl_20260809/`. Final consolidation now
requires `TRAFL_RL_COMPLETE` and validates its embedded control identically to
the other arms.

### Centered Reward Distillation is a TraFL component ablation, not a new queue branch yet

[Centered Reward Distillation](https://arxiv.org/abs/2603.14128) derives a
forward-process diffusion objective by matching the within-prompt-centered
external reward to the within-prompt-centered implicit reward, where the latter
is a current-versus-reference diffusion likelihood ratio. Centering cancels the
unknown prompt partition function exactly. With uniform group weights, the
categorical DRM transfer would be

\[
L_{\rm CRD}=\frac1K\sum_i\left[
  (R_i-\bar R_g)-
  \beta\left((\ell_{\theta,i}-\ell_{{\rm old},i})
  -\overline{(\ell_\theta-\ell_{\rm old})}_g\right)
\right]^2.
\]

This is close enough to the already queued TraFL residual that it should be a
component ablation, not an independent fishing expedition. TraFL learns a
prompt-conditioned `log Z` and fits an uncentered trajectory-balance residual;
CRD eliminates that head by centering the implicit reward separately in every
observed rollout group. The existing four antithetic masked-completion scores,
frozen source reference, group-four rollout supply, and replay implementation
can support either objective. A first DRM comparison should therefore hold all
of those fixed and change only learned-`log Z` TraFL versus centered-no-head
CRD.

Do not queue that comparison until TraFL or a forward-noising GROW/UDM arm
produces positive matched evidence, or until stored score diagnostics show that
the learned normalizer is a conditioning bottleneck. The full paper additionally
decouples a fast sampling EMA from a slower likelihood-reference EMA and adds a
reward-adaptive anchor to the fixed initial model. Maintaining both width-2048
EMA copies is not justified for the first 200-update component test. If the
frozen-reference centered objective wins, a second-stage LoRA or CPU-offloaded
EMA implementation can test those stabilization mechanisms. This preserves the
paper's useful causal distinction without adding a speculative GPU branch ahead
of already preregistered experiments.

### Relative Score Policy Optimization (RSPO)

[RSPO](https://arxiv.org/abs/2605.10218) is particularly relevant because its
largest reported gains are on sparse-reward planning problems. It uses a
frozen reference and coupled masked-completion scores like TraFL, but removes
the learned partition head. For each complete rollout group, define the
current-reference score difference `delta`, detach its group mean, and form
the centered difference `delta_hat`. With generalized group-relative ARC
advantage `A`, the DRM objective is

\[
w_i=A_i-\lambda\,\operatorname{sg}(\widehat\delta_i),
\qquad
L_{\rm RSPO}=-\frac1N\sum_i
w_i\widehat\delta_i.
\]

Thus the first update at the frozen reference is exactly the ordinary
advantage-weighted direction. Later updates weaken, stop, or reverse when the
estimated relative score approaches or overshoots the finite target
`A/lambda`. This is the important difference from our generalized REINFORCE
arm, which keeps applying the same sampled advantage, and from TraFL, which
fits an absolute reward-tilted balance residual plus learned `log Z`.

The controlled pilot uses the paper's primary `lambda=0.01` and two coupled
Monte Carlo mask samples. It otherwise matches the TraFL/REINFORCE comparison:
the same frozen post-TTT source, group four, two dynamic augmentation views,
effective prompt batch eight, 200 one-update batches, Adam-atan2 `1e-6`, SFT
`0.25`, seed `820081`, and checkpoints every 25. As with TraFL, the ARC score
support includes sampled EOS boundaries because they encode grid shape and
keeps both members of an antithetic pair nonempty. Full-weight DRM and the SFT
anchor are controlled ARC adaptations of the paper's LoRA recipe.

The implementation computes the detached centered feedback in a no-gradient
coupled current/reference pass, then replays each current-model score with its
exact first-order coefficient. The reference is explicitly tested to receive
no gradients. Random AIRV-32 selects the milestone; random/confidence AIRV-32
and confidence AIRV-128 confirm it. Launcher:
`scripts/run_gh200_w2048_rspo_rl.sh`; intended run:
`runs/drm_w2048_step1600k_ttt5k_rspo_rl_20260809/`. It runs after TraFL and
before final consolidation, which requires `RSPO_RL_COMPLETE`.

### RL-adjacent trajectory distillation: TABOM

[TABOM](https://arxiv.org/abs/2605.11854) is not outcome-reward RL, so it should
not be mixed into the current RL comparison. It is nevertheless a strong next
post-training control for DRM's confidence-remasking path. It records correct
self-generated denoising trajectories, trains reconstruction from an earlier
trajectory state to the next local window, and adds a pairwise hinge loss that
forces tokens decoded earlier to have lower predictive entropy than tokens
decoded later. This directly learns the easy-to-hard confidence ordering used
by confidence remasking, whereas our outcome-RL arms mainly learn candidate
quality. A clean ARC test would freeze a successful post-TTT teacher, retain
only verifier-correct support trajectories, use a local window no larger than
the model's per-step keep count, and compare trajectory reconstruction alone
against reconstruction plus entropy ranking. Queue it only after the present
RL table is complete so it remains identifiable as self-distillation rather
than RL.

The newer external-rollout method
[ERILS](https://arxiv.org/abs/2608.01717) is lower priority for ARC grids. Its
main benefit is importing successful clean sequences from a stronger policy
when on-policy success is sparse, while centering on-policy rewards separately
and using raw positive reward for external samples. In ARC, every exact
support answer is the same target grid already available to supervised TTT;
external clean-output rollouts therefore add little diversity and risk merely
relabeling SFT as RL. It becomes interesting only if a stronger DRM supplies
useful *denoising paths or remasking orders*, not just the known final grid.

[Diffusion-GR2](https://arxiv.org/abs/2607.01170) does not add a distinct DRM
RL arm. Its useful component is on-policy distillation: decode with the
student, obtain dense teacher targets on those student states, then apply an
outcome-reward stage. That is already covered more directly by the queued
dOPSD trace objective and frozen-source teacher/rehearsal studies. Its
permutation-validity motivation is also specific to recommendation rankings;
ARC's corresponding structural constraints are already measured through
shape accuracy and valid-region masking. Revisit only if a demonstrably
stronger DRM teacher exists and the current dOPSD gate is positive.

Two additional 2026 stabilization ideas should remain prespecified follow-ups
rather than being appended to the already long current queue.

[Reinforcement Learning from Denoising Feedback
(RLDF)](https://arxiv.org/abs/2605.25638) is the more substantively different
candidate. It replays the sampled final clean completion from intermediate
on-policy denoising states, preferentially samples uncertain timesteps, and
removes clean-completion tokens whose replay probability is below `0.2` before
forming the policy loss. Its reported default samples 16 timesteps with
uncertainty-softmax temperature `1`, but its ablation finds that lower
temperatures and more sampled steps are more stable. It also finds clean-state
`x0` replay markedly better than supervising only the next denoising state.
The authors' released Drift code at commit
`7abd99b79f20175aff3f5082501eb5b43333bad9` exposes an important paper/code
difference: all four released training configs use `mask_num=4` and
`low_prob_threshold=0.6`, whereas the paper reports 16 sampled timesteps and
threshold `0.2`. Both use uncertainty temperature `1` and one fresh-rollout
REINFORCE update by default. The DRM screen therefore does not silently choose
between them.

The implemented **RLDF-4** adaptation retains four recurrent boundaries with
batch-shared Gumbel-top-k sampling, which is exact sampling without replacement
from weights proportional to `exp(sampled-action surprisal / temperature)`.
At every retained exact recurrent state, it scores the rollout's sampled final
grid on cells still masked at that state plus positions committed by the current
action (DRM may revise a visible cell). Final-target cells below the threshold
are removed, while current-action positions remain as the released code's
fallback. The ordinary terminal group-relative advantage
weights this length-normalized clean-state score; the existing sampled
Plackett--Luce position-policy term remains active because DRM jointly learns
what to write and where to retain it. This is explicitly RLDF-inspired rather
than masked-CTMC exact: DRM may remask cells, and one boundary is shared by the
whole rollout batch rather than sampled independently for every response.

The serialized full-suite launcher
`scripts/run_gh200_w2048_conjoint_rldf_fullsuite.sh` starts from the same
query-label-free annealed-conjoint checkpoint as the current factorial and
compares three fixed 125-step AdamW arms: weighted-boundary sampled-action
control, clean-state replay at paper threshold `0.2`, and clean-state replay at
released-config threshold `0.6`. All use 758 support pairs with dynamic online
complete augmentation, group four, two views, and four boundaries. All receive
ARC1.5 hard100 plus ARC2 full120 AIRV-32. A replay treatment must improve ARC2
or combined pass@2/pass@32 over both the original uniform-boundary scalar arm
and its weighted-boundary control before the winner and both controls receive
AIRV-128. That confirmation gate uses query labels and is diagnostic; training
and fixed-step checkpoint construction do not. The new helper, recurrent-state
replay, seeded boundary sampler, and launcher pass the combined focused suite;
the historical holdout-only DPS arm now waits behind this more relevant
full-suite experiment.

[StableDRL](https://arxiv.org/abs/2603.06743) addresses a narrower failure mode:
heavy-tailed importance ratios constructed from noisy diffusion-likelihood
proxies. It unconditionally clips every ratio before considering advantage
sign and then normalizes the clipped ratios within each rollout group, making
the update a convex combination of per-sample gradients. DRM's multi-epoch
GSPO arm recomputes exact recorded token and Plackett--Luce action likelihoods,
not an ELBO proxy, so StableDRL's primary estimator-noise motivation does not
directly apply. The later ESPO implementation does use exactly the noisy
Monte-Carlo sequence-ELBO ratio assumed by StableDRL, and it explicitly logs
out-of-range ratios that bypass PPO's signed clipping. That makes ESPO replay,
rather than exact-action GSPO, the justified location for a matched
clip-then-self-normalize arm.

An August 9 audit of the authors' released full-attention implementation makes
the prospective ablation concrete. Their primary configuration uses eight
completions, two Monte Carlo likelihood samples, two inner optimization steps,
and a linear importance-weight ceiling of `5.0`. The code forms a detached
`softmax(clamp_max(log_ratio, log(5)))` weight vector and optimizes the weighted
sum of advantage times the current sequence score; it also clips the global
gradient norm at `0.2`. For DRM, normalization must be performed separately
inside each prompt/view group rather than over a batch containing multiple ARC
items. If a trigger fires, use the same already-recorded joint token plus
Plackett--Luce action score as GSPO, cap its replay ratio at `5.0`, normalize
the detached weights over each group of four, and multiply the group mean by
four so the ratio-one gradient scale exactly matches the current baseline.
Keep rollout batches, policy epochs, SFT coefficient, optimizer, seed, and
AIRV protocol identical to the triggering GSPO arm. This is a stability
control, not a new credit signal and not a reason to spend GPU time before the
trigger is observed.

### August 2026 paper triage

[PAPO](https://arxiv.org/abs/2606.08501) combines two ideas that the DRM queue
currently isolates: a one-step decoded process reward from each authentic
cached trajectory state, and entropy-weighted replay of historical states.
The queued trajectory-delta and entropy-top-k arms are therefore useful
factorial components, but neither should be called PAPO. PAPO samples replay
steps proportionally to `H_t ** alpha` and scores one-step denoised predictions
at those exact cached states.

The trainer now exposes a closer, still explicitly approximate adaptation.
`papo_one_shot` scores the authentic sampled pre-remask proposal and adds that
process verifier reward to the terminal reward. `papo_entropy_weighted` uses
Gumbel top-k sampling with weights `H_t ** alpha` over authentic cached states.
It selects one boundary subset for the full rollout batch instead of one step
per trajectory, avoiding all-timestep width-2,048 state storage; the manifest
labels this batch-shared EHR approximation. The staged launcher
`scripts/run_gh200_w2048_papo_factorial_rl.sh` is a matched 2x2 component
factorial from the fixed post-TTT high-coverage source, with full ARC-1.5
hard100 plus ARC-AGI-2 AIRV-32 evaluation and no winner-only reporting. It has
now been placed at the tail of the serialized GH200 queue, behind the corrected
dOPSD full-suite evaluation. Historical
multi-update reuse remains a separate follow-up only if the component
factorial shows signal.

[Choi et al.](https://arxiv.org/abs/2602.04663) find in continuous image
diffusion that likelihood estimation can matter more than the particular RL
surrogate, with a final-sample ELBO estimator outperforming heavily engineered
trajectory losses. DRM is in a better-accounted discrete setting: the trainer
now records exact sampled token proposals plus the exact Plackett--Luce prefix
that determines remasking, so the shared-prefix pilot can replay an exact
augmented action rather than replacing it with a final-grid likelihood proxy.
A remasked-final-grid estimator remains a useful variance/cost ablation only
if exact path scores prove too dispersed; it must not be presented as more
exact merely because it is cheaper.

This comparison exposes one still-missing factorial control. The flat DRM
REINFORCE arms use the paper-style sum of a mean selected-token score and a
mean Plackett--Luce selected-prefix score. The shared-prefix tree arms instead
replay the exact augmented action: every proposal token whose sampled value
affects position selection plus the unnormalized selected prefix. Therefore a
tree-versus-flat result cannot by itself identify whether a gain came from
causal branching or from the likelihood estimator. If the real width-2,048
tree CUDA smoke shows finite, non-saturated updates, run a matched **flat exact
augmented-likelihood** arm from the same source and rollout seed. Keep the
ordinary flat trajectory layout, group/view count, four retained boundaries,
200 fresh rollout batches, SFT coefficient, optimizer, and evaluation ladder;
change only the policy score to the already implemented
`latent_action_log_probs`, with a prespecified per-grid scale such as `1/900`
and explicit logging of unscaled score RMS and clipped gradient norm. Compare
it first to normalized flat REINFORCE, then compare exact-flat to the terminal
tree control. This two-edge factorial separates estimator choice from shared
prefix sampling and bottom-up credit. Do not queue it before the tree smoke:
unscaled exact scores include roughly 900 proposal terms per boundary and may
reduce every update to the same gradient-clipping regime, which would make the
ablation uninterpretable.

[RLPT](https://arxiv.org/abs/2602.03195) is low priority for DRM. Its gain comes
from masking the enormous irrelevant tail of an LLM vocabulary, whereas ARC
already has only ten legal colors plus structural special tokens and the
policy masks illegal values. A further promising-token restriction would save
negligible compute and risks deleting the rare color needed by a correct grid.

### Tree-structured causal credit and mode-covering trajectory matching

Two newer lines of work suggest a more genuinely causal successor to the
current flat-rollout table. [B2-DiffuRL](https://arxiv.org/abs/2503.11240)
starts by training only late denoising intervals, progressively exposes earlier
intervals, and branches multiple suffixes from a shared intermediate state.
Because sibling completions have an identical prefix, their reward differences
can be assigned to the branched suffix rather than indiscriminately to the
whole trajectory. [d-TreeRPO](https://arxiv.org/abs/2512.09675) develops this
into tree-structured rollouts with bottom-up advantages from verifiable outcome
rewards. Its confidence-oriented self-distillation addresses biased dLLM
probability estimates; DRM already records exact sampled token and
Plackett--Luce position-action likelihoods, so the first ARC transfer should
isolate the tree credit without that extra loss.

The concrete **DRM branch-suffix** pilot should snapshot one late recurrent
boundary, draw two first-level actions and two suffix completions per action,
and compute each first-level action value as the mean exact ARC verifier reward
of its two descendants. Center those sibling values at their shared parent;
then apply each descendant's residual only to later actions. A backward
curriculum should begin in the final quarter of the 16 denoising boundaries,
expand to the final half, and only then cover the entire trajectory. This is a
stronger causal test than the current trajectory-potential arm, which scores a
single path, and the critic arm, which learns values from unrelated trajectories.
It is also compute-efficient because siblings reuse their encoded prompt and
recurrent prefix. Queue it only after the existing table reports whether flat
boundary selection or learned GAE already solves the problem.

[TMPO](https://arxiv.org/abs/2605.10983) provides the complementary objective:
match sampled trajectory probabilities to a reward-softmax distribution rather
than maximizing scalar expected reward. Its forward-KL interpretation is
explicitly mode-covering, and its dynamic stochastic tree sampler shares
denoising prefixes. That objective is particularly aligned with ARC's desired
behavior: retain `pass@max` coverage while moving correct candidates upward.
Our queued TraFL arm is related but fits an absolute trajectory-balance
residual using a learned `log Z`; a later **group-softmax TMPO** ablation can
avoid that head by normalizing both reward and policy mass inside each sampled
prompt group. Prespecify temperature from observed support-reward gaps rather
than sweeping on held-out queries, and select primarily on unchanged-or-better
`pass@max`, then pass@2.

An implementation audit rules out simply applying that softmax to the current
TraFL completion scores and calling it TMPO. Softmax-TB requires the probability
of the sampled denoising trajectory. The normalized GRPO score is only the mean
token log-probability for committed cells plus the mean Plackett--Luce
selected-prefix probability. However, the position scores depend on proposals
sampled at all 900 cells, including cells not committed at that boundary.
Consequently, the exact augmented-action probability must include every
proposal token that influences position selection, followed by the
unnormalized Plackett--Luce prefix log-probability; a boundary with zero
committed cells must instead be treated as a null action. The complete path
score is the sum over all stochastic boundaries, not a score from randomly
remasking the terminal grid.

The first accounting prerequisite is now implemented independently of any
new objective. `latent_action_log_probs_from_log_probs` sums all proposal-token
log-probabilities at a partial StepMerge boundary, adds the ordered-prefix
Plackett--Luce log-probability without length normalization, marginalizes the
unused order when every cell is kept, and returns exactly zero for a zero-keep
null action. Each retained rollout boundary stores the resulting detached
behavior-policy score, while `latent_action_log_probs` recomputes the same
quantity from current logits. This does not change sampling or any queued RL
loss. Tests cover a manual partial-prefix probability, the two marginalization
edge cases, sampler/replay equality, and persistence in boundary snapshots;
the focused remote suite passes.

The within-prompt distribution-matching prerequisite is also implemented as a
standalone, inactive utility. `softmax_trajectory_matching_advantages` forms
`q = softmax(beta * reward)`, `p = softmax(scale * path_log_prob)`, and the
detached `log(q/p)` advantage, and reports the sampled-group forward KL. The
path scale is explicit because TMPO uses fixed per-dimension scaling for
numerical stability; it must be prespecified rather than tuned on held-out ARC
queries. `on_policy_trajectory_matching_loss` implements only the one-epoch
ratio-one specialization. It deliberately refuses to imply that multi-epoch
ratio centering/clipping exists before a discrete RatioNorm is justified.
Tests verify zero advantage at Boltzmann equilibrium and the expected gradient
toward an under-covered high-reward trajectory. The combined likelihood,
snapshot, and Softmax-TB focused remote suite passes.

The causal-credit prerequisite is implemented separately as
`tree_bottom_up_advantages`. For a balanced `B^D` rollout tree, every internal
node is valued by the mean verifier reward of its descendant leaves and each
edge receives child value minus its sibling mean. Expanded along each leaf
path, the depth-wise advantages telescope exactly to leaf reward minus the
shared prompt-tree mean. Thus a late branch cannot assign its outcome
difference to the deterministic shared prefix. Tests cover an explicit binary
depth-two tree, exact telescoping, and isolation between prompt trees. The
combined focused remote suite now passes (`63 passed`). No queued objective is
changed.

The shared-prefix structural prototype is now implemented as
`generate_tree_rollouts`. Non-branch boundaries use deterministic greedy
actions; at a branch boundary the model forward is evaluated once per parent,
then its pre-action state, post-forward recurrent state, logits, grid, task
prefix, and batch are copied into contiguous child groups before independent
token/Plackett--Luce actions are sampled. Every stochastic edge stores its
exact behavior score, and each terminal leaf receives the sum of scores along
its path. A binary depth-two fake-DRM test observes forward batch sizes
`[1, 1, 2]` rather than `[4, 4, 4]`, verifies identical state within each
second-level sibling pair, and reconstructs every leaf score from its two edge
records. Independent-storage tests prove that child mutation cannot alter a
sibling or the shared parent. The current likelihood/tree focused suite passes
its structural tests.

`tree_policy_backward` now supplies variable-width gradient replay. At tree
depth `d`, it selects one representative batch row per descendant block,
restores the corresponding `B^d` stochastic edge states, recomputes exact
current-policy augmented-action scores, and backpropagates before moving to the
next depth so width-2,048 graphs are never retained simultaneously. The
terminal-return control centers terminal leaf rewards within each prompt tree
and assigns every edge the mean centered return of its descendants. It
therefore uses the identical shared-prefix sampler, exact likelihood accounting,
number of stochastic actions, and optimizer budget as the causal treatment,
but supplies ordinary whole-trajectory credit. The bottom-up objective instead
uses node-level sibling advantages directly. The one-epoch TMPO objective
averages each leaf `log(q/p)` coefficient over an edge's descendants, which
exactly recovers the leaf-mean path objective when edge losses are summed
across depths. Trainable fake-DRM optimizer tests produce finite nonzero
gradients and actual parameter changes for all three objectives.
An additional smoke test instantiates the actual `RecursiveReasoningModel`,
generates a binary depth-two tree, replays both stochastic depths through the
real core, and verifies a finite optimizer update. CLI integration now fails
closed unless the run uses one policy epoch, one augmentation view, the exact
reinforce token path, and a group size equal to `branching_factor ** depth`.
An explicit coefficient test verifies that terminal-return and bottom-up
credit agree at the first shared-prefix branch but differ at the suffix branch
through prompt-tree versus local-sibling baselines. The combined
likelihood/tree remote suite passes (`70 passed`).

The bounded GH200 launcher is
`scripts/run_gh200_w2048_tree_tmpo_rl.sh`. It is live in the persistent session
`drm_w2048_tree_tmpo_rl_20260809`, waiting behind the prespecified row-aligned
queue rather than competing with the active conjoint study. It first performs
a real width-2,048 one-update CUDA smoke, then runs three matched 100-update
arms: terminal-return control, bottom-up causal credit, and one-epoch
Softmax-TB, all with binary branches at boundaries 12 and 15. Adding the
terminal-return arm is necessary to distinguish gains from shared-prefix tree
sampling and its compute pattern from gains caused specifically by bottom-up
credit assignment. The path log-probability scale is prespecified as `1/900`, beta is
`1`, and selection is coverage-first at AIRV-32 (`pass@max`, then pass@2,
pass@1, pass@5, pass@10, and cell accuracy) before AIRV-128 confirmation. The
launcher refuses an overridden step count so its 25/50/75/100 checkpoint
contract cannot silently drift. A non-GPU override exercised the isolated
launcher preflight against the real selected checkpoint: 11 focused tests
passed, the 413,575,250-byte source deserialized on CPU at embedded step 5,000
of 10,000 with 29 model tensors, its resolved config was present,
and SHA-256 `f603c5d8033712b4df3a2a5260482b157b9fedb4c2a8993efa88a185ce2b4d0b`
was recorded in the manifest. The copied source-selection artifact now fails
closed unless it declares `selection_uses_query_labels=true` and
`deployable_selection=false`. The real CUDA smoke and experiment remain
pending until the upstream marker is present.

A defensible DRM TMPO transfer can now use the shared-prefix sampler and exact
per-boundary behavior/current accounting above to form the paper's detached
`A_i = log softmax(beta * reward)_i - log softmax(path_log_prob)_i`, replay the
exact stochastic branch actions, and apply RatioNorm plus symmetric clipping
if it performs more than one update per rollout tree. Until the queued real
width-2,048 CUDA smoke passes, the existing TraFL and RSPO arms should remain
labeled completion-score approximations, and no group-softmax surrogate should
be reported as TMPO.

[DMPO](https://arxiv.org/abs/2510.08233) and
[ESPO](https://arxiv.org/abs/2512.03759) reinforce the distribution- and
sequence-level view, respectively. DMPO's reward-tilted distribution matching
and baseline subtraction are plausible if small ARC groups make softmax
weights degenerate. ESPO's ELBO likelihood proxy is lower priority because it
solves a likelihood-factorization problem DRM does not have: our rollout
policy exposes exact probabilities for both token values and remasking order.
[IGPO](https://arxiv.org/abs/2509.10396) is also lower priority here. Injecting
partial ground-truth output cells can revive all-wrong groups, but ARC support
outputs are already directly available to TTT/SFT, so the honest control would
be matched extra supervised updates; it should not be reported as purely
outcome-RL.

### Row-aligned equivariant GRPO and coverage-first sources

A promising ARC-specific variant is to form augmentation bundles only from
views that preserve output row count and row identity: task-consistent color
permutations, identity, and left-right reflection, with vertical translation
disabled. Unlike the current D4/color/translation generalized-view arm, this
keeps corresponding output rows aligned and avoids rotations/transposes that
swap height and width. The implemented verifier supplies one exactness bit for
each encoded target row (including its boundary token). For each prompt and
canonical row, all independently sampled `view x candidate` results form one
GRPO group; credit is normalized across that whole group and copied only to
valid sampled-token actions in the row. Exactness is invariant to the allowed
color and horizontal transforms, so no fragile candidate-index coupling or
explicit inverse transform is needed. Rows on which all samples agree carry
zero auxiliary credit. Whole-grid terminal advantage remains in the objective
so independently correct rows do not reward an inconsistent grid assembled
from incompatible candidates. The implementation fails closed unless multiple
row-aligned views, one on-policy REINFORCE epoch, and identical valid-label
masks are present. A clean pilot should compare
full-view generalized GRPO against this row-aligned form at matched rollout
and optimizer-update compute; it should not be inserted into the current queue
until the existing generalized arm and its replication are fully consolidated.

Source-checkpoint choice for such a promotion experiment should also differ
from ordinary leaderboard selection. Prefer the checkpoint with the greatest
fixed-budget `pass@max`/oracle coverage, breaking ties by mean correct-answer
rank and then pass@2. RL can only promote a correct answer that its source
policy still samples. The current width-2048 5k-TTT lineage has `18.33%`
AIRV-32/128 top-max coverage, and its nearby RL forks share the same ten-of-50
query oracle set, so none is yet a genuinely higher-coverage source.

This source choice is an explicitly **label-informed diagnostic**, not a
deployable checkpoint-selection rule: pass@max and correct-answer rank require
the holdout targets. The audited selector compared the independent 5k endpoint, the 5k checkpoint
embedded in the continuous 10k trajectory, the 10k endpoint, and the 25k
endpoint under the common AIRV-128 suite. It selected the embedded 5k source:
`18.33%` pass@max, ten covered queries, mean covered correct rank `1.2`, and
`17.22%` pass@2. Every other retained horizon reached only `15.00%` pass@max
and nine covered queries. This also demonstrates that the two nominally 5k
checkpoints are different stochastic training trajectories, not duplicate
artifacts.

For mixed full-suite evaluations, the selector now restricts both candidate
cohort and covered-answer ranks to the requested task group. Previously the
pass metric was group-specific but the rank tie-breaker scanned every query in
the diagnostics file; that was inert for the single-group holdout-30 pilot but
would have contaminated an ARC1.5-versus-ARC2 source comparison. A regression
test inserts an adversarial second group and verifies that it cannot change the
winner or reported query count.

The queued matched pilot has three 200-update arms at prompt batch eight,
group four, two views, Adam-atan2 `1e-6`, and checkpoints every 25 updates:
(1) full D4/color/translation scalar generalized GRPO; (2) row-aligned
color/horizontal scalar GRPO without candidate-index coupling; and (3) the
same row-aligned arm plus exact-row coefficient `0.5`. AIRV-32 selects each
arm's milestone by pass@max, pass@2, pass@1, pass@5, pass@10, then cell
accuracy; all three selected milestones receive AIRV-128 and candidate-rank
diagnostics. The isolated launcher is
`scripts/run_gh200_w2048_row_aligned_grpo.sh`, and the persistent session waits
for the prespecified RL queue summary before consuming the GPU. The endpoint
question is explicit: preserve pass@max while moving already-covered correct
candidates from deeper ranks into top-2.

The row-alignment contract has now been audited directly. The allowed D4 IDs
are exactly `0` (identity) and `4` (left-right reflection); translation is
disabled, and the color permutation is shared across the query/support family.
These operations preserve output-row identity and the valid-label mask, so
row exactness is invariant without an inverse transform. The row reward pools
all `views * candidates` samples for a prompt instead of coupling equal
candidate indices across independently sampled views. A fail-closed test now
asserts the exact augmentation arguments, and the isolated remote row/source
preflight passes (`10 passed`, `41 deselected`). Query targets remain confined
to evaluation; the only label-informed step is the explicitly non-deployable
source-checkpoint diagnostic described above.

#### Coordinated pass@K as a decoder-portfolio policy

[Coordinated Pass@K Policy Optimization](https://arxiv.org/abs/2605.27000)
models `K` attempts as one joint action rather than `K` independent samples.
Its code-domain planner emits four different strategies and receives reward
only when the tuple is valid and at least one associated solution verifies.
ARC grids do not expose textual plans, so a literal port would be artificial.
The defensible DRM analogue is a small **portfolio controller** that jointly
chooses four distinct decoder specifications from a frozen catalog, for
example random versus confidence remasking, early-row versus early-column
commit priors, and identity versus horizontal/color-equivariant views. The
shared DRM then produces one candidate under each selected specification.
The support-only tuple reward is exact `pass@4`; per-branch exact/cell reward
trains the shared solver, while across-tuple advantage trains only the
controller. Inference uses the same four-call budget as four independent
rollouts.

Do not train this controller before a zero-update complementarity gate. On
held-out support pseudo-queries, construct every prespecified four-policy
portfolio using common tasks and seeds. Report pass@1/2/4, unique decoded
grids, pairwise cell-Hamming distance, each policy's unique exact wins, and the
oracle best fixed portfolio. Compare with four iid random rollouts and four
iid confidence rollouts at identical NFE. Require at least two decoder
policies with nonzero unique support wins and a fixed portfolio that improves
support pass@4 without lowering pass@1. If the gate passes, first train only a
tiny controller over the frozen catalog; joint DRM updates are a later
factorial. Query labels remain unopened until the controller and fixed
portfolio are frozen. This should follow, not preempt, the active HolderPO,
parameter-noise, and PSN chain.

The first available no-GPU replay is a **negative prerequisite result**. On
the fixed 70-query development suite at AIRV-8, random remasking, historical
confidence remasking, and the learned spatial-frontier policy have the same
ten pass@1 successes. At pass@2/5/8, random and spatial each cover eleven
queries while confidence covers twelve; confidence adds only
`arc15_hard20::task_19` and strictly contains every exact query from the other
two policies. Thus there are zero random-only and zero spatial-only exact
wins. These aggregate candidate diagnostics do not retain per-view outputs,
so they cannot simulate a four-call mixture, but they already fail the
prespecified requirement that at least two policies contribute unique exact
support. Do not train a controller over this three-policy catalog. Reopen the
gate only after genuinely different row/column, augmentation-family, or
parameter-noise policies produce saved per-view traces and nonzero unique
held-out-support wins.

#### Orthogonal diverse diffusion as a rollout-coverage gate

[Free Lunch for Pass@K? Low Cost Diverse Sampling for Diffusion Language
Models](https://arxiv.org/abs/2603.04893) introduces Orthogonal Diverse
Diffusion (ODD), a training-free, batch-aware intervention on reverse-process
logits. At every denoising boundary it max-pools the current token probability
profile, constructs a sequential Gram-Schmidt basis from earlier samples, and
nudges each later sample toward its residual direction. The first candidate is
unchanged and the intervention is annealed to zero at the terminal boundary.
This is a closer fit to DRM than a decoder-portfolio controller because it can
create distinct members inside the same exact prompt/view and therefore may
increase the mixed exact groups that GRPO needs.

The first DRM use is deliberately **zero-update and support-only**. The helper
`orthogonal_diverse_diffusion_logits` detaches the model graph, computes only
float32 logit gradients, processes each contiguous rollout group separately,
and protects PAD, EOS, MASK, and already committed cells. Alpha zero returns
the original tensor without an autograd graph or RNG use. The diagnostic uses
common prompts and common random seeds across alpha `0, 2, 8, 16, 32, 64`,
group size eight, token temperature `0.9`, position temperature `0.5`, and an
exactly balanced 47/47 sample of held-out ARC1.5-hard100 and ARC2-full120
support reconstructions, capped at three prompts from any one task. The gate
crosses the paper's max-over-position vocabulary feature with an ARC-specific
`spatial_flat` feature that retains every cell/token probability inside the
shared augmentation frame. It selects first by mixed exact-group fraction, then
oracle group exactness, shaped reward dispersion, and trajectory exactness,
subject to no more than two percentage points exact regression and 0.5 points
cell-accuracy regression. Runtime is recorded per arm so any coverage gain is
reported against actual overhead.

For direct comparability this gate uses the same ordinary-TTT-6250 source as
HolderPO. That checkpoint was chosen by a label-informed high-AIRV32 oracle
diagnostic, so this remains a mechanism study and is explicitly non-deployable
as a checkpoint-selection result; any promoted method still needs replication
from a label-free prespecified source.

ODD samples are not silently treated as on-policy GRPO data. The perturbed
behavior logits depend on other group members and ordinary DRM replay
recomputes clean model logits; ignoring that difference would bias the policy
gradient. A passing frozen screen therefore feeds the existing
noisy-sampler/clean-learner PSN design, with explicit behavior correction or a
distillation formulation. A failing screen ends this branch without spending
formal RL compute. The validated launcher is
`scripts/run_gh200_w2048_odd_rollout_frontier.sh`; it is serialized between
the current HolderPO full-suite evaluation and the parameter-noise/PSN chain.
Its terminal gate is fail-closed on recovery: the summary and every arm must
bind the exact source checkpoint SHA, common prompt fingerprint, and full
ARC-1.5/ARC-2 support cohort; all scalar metrics must be finite before the
downstream marker is written.

#### External rollouts need path information to add more than ARC SFT

[Beyond On-Policy Exploration: Integrating External Policy Rollouts for
Reinforcement Learning in Diffusion Language Models](https://arxiv.org/abs/2608.01717)
introduces ERILS. Its default group contains four target-policy and two fixed
stronger-policy completions. It mean-centers only the on-policy subgroup,
assigns each external completion its raw verifier reward, and combines the two
surrogate-gradient sums. The authors report that centering all six rewards
together makes the stronger external samples push most on-policy advantages
negative and can collapse training. This is a useful warning for ODD,
parameter-noise, or checkpoint-mixture rollouts: behavior sources must remain
explicit in telemetry and advantage construction.

A literal ERILS port is mostly redundant for ARC. On official support
reconstructions, an exact external completion is the unique known output grid;
randomly masking that completion and fitting it with a diffusion surrogate is
the same target already supplied by DRM's gold SFT anchor. Filtering external
rollouts for exactness therefore adds compute or reweights SFT but does not add
new answer information. Positively weighting an inexact external grid instead
distills an error. This differs from open-ended math/code reasoning, where two
correct completions can carry different useful reasoning traces.

The nonredundant ARC version would have to retain **how** the external DRM
reached the grid: boundary states, committed-cell order, and behavior
token/position likelihoods from a fixed stronger or complementary checkpoint.
Then the final-grid term can remain ordinary gold SFT while a separate
source-specific path term distills an exact external denoising trajectory.
Before implementing it, use saved support trajectories to measure whether
external exact paths have a different commit order from the target and whether
their position-action gradient has low cosine with the gold token-SFT
gradient. If the path term is collinear, reject the branch as expensive SFT.
If it is complementary, compare matched compute: current on-policy RL plus
gold SFT; extra gold-SFT replay; and source-specific exact-path distillation.
Never center external rewards with on-policy rewards, and never call the
result on-policy GRPO.

### Mode-covering reference regularization if RL deletes deep coverage

[Diversity-Preserving Hybrid RL](https://arxiv.org/abs/2509.07430) identifies
the exact failure that matters for the coverage-first ARC experiments:
pass@1 can rise while pass@K falls because reverse KL is mode-seeking and an
unregularized update does not preserve probability mass on rarer initial-policy
solutions. Its proposed remedy uses a frozen initial policy with mass-covering
forward-KL or JS-style regularization, implemented through samples from that
initial generator rather than an online reference model.

This should not become another unconditional queue branch. The existing
coverage-first row/TA-GRPO and TMPO experiments already test whether exact
candidate coverage survives. Promote a DPH-style ablation only if an RL arm
improves pass@1/pass@2 while losing pass@max or mean unique candidates. The
matched follow-up should hold the selected source, rollout/update compute,
reward, transformations, and optimizer fixed and compare: no divergence; the
existing same-state reverse `KL(policy || source)`; and a source-rollout
forward `KL(source || policy)`. JS is a second-stage arm only if forward KL
preserves coverage but prevents useful rank movement. Because source-policy
rollouts add generation cost, count them inside the fixed rollout budget
rather than presenting them as free rehearsal. Report pass@1/2/max, unique
candidate count, correct-candidate mean rank, both KL directions, and
source-versus-policy candidate-set Jaccard. This is distinct from TMPO: TMPO
mode-covers the sampled reward-tilted trajectory distribution within a prompt,
while this regularizer anchors coverage to the frozen pretrained source.

A completed post-hoc audit now makes that gate concrete for the three existing
AIRV-32 RL variants. All rows use the same TTT-5k control candidate file,
evaluation seed, and 50-query ARC-2 holdout-30 suite. AdamW step 125 keeps all
10 source-covered queries, changes mean covered correct rank from `1.6` to
`1.2`, and gains one pass@2 query without a pass@max loss; mean unique
candidates changes only `25.42 -> 25.40`. Adam-atan2 step 200 likewise keeps
all 10 covered queries and improves mean rank to `1.3`, but does not cross a
new pass@2 boundary. The token-exact step-200 arm is the actual collapse
example: coverage falls `10 -> 9`, mean unique candidates falls
`25.42 -> 24.82`, and task-macro pass@32 falls by `1.11` points even though
the surviving correct candidates have mean rank `1.11`. Therefore a
mode-covering reference arm is **not** currently justified as a repair for the
AdamW winner; it is justified only if a later otherwise-promising arm exhibits
the token-exact pattern. This is a single fixed-seed diagnostic, not a sampling
variance estimate.

The distinction from ordinary SFT matters especially for ARC. The output for
a fixed task/query is deterministic, so rehearsing only a correct final answer
largely duplicates the existing support-label SFT anchor. A useful DPH
transfer would instead rehearse successful *source denoising trajectories* or
the source distribution on forward-masked states. The existing categorical
DTM implementation is already the closest implemented mechanism: its fixed
phase teacher generates candidates and the student minimizes
`KL(teacher || policy)` on forward-masked completion states before the teacher
is promoted. If coverage loss triggers this study, first compare a teacher
frozen for the whole run against the existing phase-promoted DTM and the same
no-divergence RL control; do not add a redundant final-label SFT arm.

The independent analysis is preserved at
`/media/jcole75/8T/arc2026-runs/drm_w2048_step1600k_ttt5k_rl_coverage_analysis_20260810/summary.json`
(SHA-256
`d06da6893531be96b2ea226395c7d955f9c906731629fb1e9a9566930eb47743`).
[KL-Regularized Reinforcement Learning is Designed to Mode Collapse](https://arxiv.org/abs/2510.20817)
adds an important caution to the simpler forward-versus-reverse story:
coverage also depends on divergence strength and reward/reference probability
scales, and either KL can specify a collapsed optimum. Its MARA reward
augmentation is most useful when multiple distinct outputs are equally
correct. Because official ARC has one exact target grid per query, MARA is not
a first-line DRM arm; trajectory coverage, pass@max, and reference-state
rehearsal are the more relevant measurements.

### Fixed-state branch credit (DiSPO)

[DiSPO](https://arxiv.org/abs/2602.06462) is a useful missing control between
our flat terminal-GRPO and full suffix-tree experiments. At one cached
intermediate masked state, it draws alternative fills from the logits already
computed by the rollout, scores those one-step completed drafts with the same
terminal verifier, and updates only the tokens sampled into positions that
were masked in that state. It therefore creates same-state counterfactual
credit without another multi-step denoising rollout or optimizer update. The
paper reports that a two-branch (`Z=2`) auxiliary mixed with terminal-feedback
policy optimization is stronger than terminal feedback alone under matched
dominant rollout and update compute. Late-biased state sampling was best; the
base-model ablation favored a `0.5` step weight, while its SFT-model comparison
used the more conservative `0.1` setting.

The DRM transfer should preserve that separation instead of calling the
existing tree pilot DiSPO. For each ordinary terminal-GRPO rollout, sample one
nonterminal boundary with probability proportional to late progress to the
fourth power. Freeze its recurrent state and current partially committed grid.
Using its cached legal-token log probabilities, create two drafts by retaining
every already committed cell and independently filling every currently masked
cell. Score both decoded drafts with the exact ARC verifier, center rewards
within that fixed-state pair, and replay the state once with gradients while
summing log probabilities only for the newly filled values. Do not add a
Plackett--Luce position score to this auxiliary: the auxiliary action fills the
fixed mask directly and does not choose the ordinary DRM remasking order. The
normal terminal objective must remain present so this surrogate cannot learn a
good one-step completion distribution while degrading the actual iterative
rollout policy.

The first bounded comparison should use the same source, prompt batch, group
and augmentation views, 200 fresh rollout batches, Adam-atan2 learning rate,
SFT coefficient, and AIRV-32/128 ladder as scalar generalized GRPO. Compare
`alpha_step=0` with `alpha_step=0.1`, `Z=2`; the lower weight is prespecified
because our source is already post-TTT and the terminal token-exact `0.5` arm
previously traded away a marginal correct candidate. Log the fraction of selected
states whose two drafts receive different exact rewards, the number of newly
filled cells, step-loss gradient norm, and selected-boundary histogram. If
exact reward differs too rarely, the prespecified fallback is not label-shaped
cell reward: move the state sampler later or increase `Z` to four while holding
total sampled drafts constant. Query labels remain evaluation-only; all branch
rewards come from the labeled support examples already authorized for RL/TTT.

This arm is cheaper and diagnostically cleaner than adding another full tree
objective, but it answers a different question. DiSPO asks whether local
same-state token alternatives improve credit assignment; the queued terminal
tree control asks whether shared-prefix sampling itself helps; bottom-up tree
credit asks whether suffix returns should be assigned to causal branches. Run
the DiSPO arm after the current row/tree preflights have produced a real CUDA
signal, or insert it before a larger tree sweep if the tree smoke reveals that
full suffix branching is prohibitively expensive.

The inactive implementation is now in `models/drm_rl.py` and
`train_drm_rl.py`. It samples one boundary independently for every rollout row
from the exact degree-four late-biased distribution using a separate CPU RNG,
so enabling fixed-state collection does not perturb the terminal trajectory.
Only that row's recurrent state, clocks, partial grid, and cached legal-token
log probabilities are retained. Two completions preserve committed tokens and
sample every remaining mask; rewards are centered within the pair, while both
behavior and current action scores sum log probabilities only over those
newly filled positions. Replay adds one differentiable core call and the
coefficient-scaled likelihood-ratio loss to the ordinary terminal objective,
without adding a rollout pass or optimizer update. The CLI fails closed unless
the feature uses one REINFORCE epoch, at least two branches, and no competing
credit auxiliary. W&B records branch reward, activity, action count, selected
boundary, on-policy ratio, and behavior/current score drift.

Tests prove state-local reward centering, committed-token invariance, exact
action-only score accounting, per-row boundary assembly, independence from
terminal rollout RNG, end-to-end branch construction, and a finite nonzero
replay gradient. The dependency-complete remote DRM RL suite passes (`72
passed`), and the dedicated row/tree/DiSPO focused preflight passes (`18
passed`). The bounded launcher is
`scripts/run_gh200_w2048_dispo_rl.sh`; session
`drm_w2048_dispo_rl_20260809` is alive and serialized after
`TREE_TMPO_RL_COMPLETE`. It performs a real width-2,048 one-update smoke, then
200 updates at `alpha_step=0.1`, `Z=2`, late power four, checkpoints every 25
updates, coverage-first AIRV-32 selection, and AIRV-128 confirmation. It uses
the row pilot's explicitly label-informed coverage-first source and reports
against the original scalar winner, its row-pilot replication, and all three
tree arms; it is therefore a controlled diagnostic rather than a deployable
source-selection procedure.

### Likelihood-free velocity rectification (LFPO): document, do not queue yet

[LFPO](https://arxiv.org/abs/2603.01563) casts masked-diffusion alignment as
contrastive regression in logit space instead of a likelihood-ratio policy
gradient. At several stratified states from a rewarded trajectory, it compares
the current policy with a frozen/EMA reference. A successful trajectory pulls
the current categorical distribution toward an implicit positive target that
amplifies the current-reference log-probability displacement; an unsuccessful
trajectory pulls toward a negative target that reverses that displacement.
The paper uses multiple stratified timesteps, block-wise gradient accumulation,
and an EMA update of the behavior/reference policy. Its reported attraction and
repulsion combination is stronger than either term alone and also reduces the
number of diffusion inference steps on its language benchmarks.

This is a genuinely different objective, but it is not the next justified DRM
GPU arm. First, DRM's sampled token values and without-replacement position
order already have exact action scores, so LFPO's central benefit of avoiding an
intractable sequence likelihood is less important here. Second, the paper's
published equations define both implicit targets from the current-reference
displacement. If current and reference start identical, that displacement is
zero, the positive and negative targets coincide, and the first update has no
reward-conditioned direction. The paper does not specify enough initialization
or stop-gradient detail to resolve that cold-start ambiguity reproducibly.
Implementing a guessed variant would therefore be a new method rather than a
faithful LFPO comparison.

Revisit LFPO only after the already serialized scalar, row-aligned, tree-credit,
and DiSPO arms identify whether likelihood-ratio credit is the limiting factor.
Before a real run, require either released reference code or an explicit,
tested warm-start protocol. The bounded DRM test would freeze the source as
`pi_ref`, warm-start `pi_theta` from a small scalar-GRPO checkpoint, sample four
stratified denoising boundaries, and compare positive-only, negative-only, and
combined rectification at matched rollout and optimizer-update compute. It must
log current-reference KL and displacement norm; a zero first-step displacement
is a fail-closed condition, not a valid training arm.

### DiffusionNFT forward-process negative-aware training: covered conceptually, do not queue

[DiffusionNFT](https://arxiv.org/abs/2509.16117) is another useful challenge to
reverse-trajectory policy gradients. It retains only clean online samples and
their group-normalized rewards, forward-noises those samples during training,
and fits dual implicit positive and negative flow targets relative to a slowly
updated behavior policy. The paper's negative branch is essential in its
ablations, and its soft behavior-policy update trades off adaptation speed and
stability. This is attractive because sampling may use an arbitrary black-box
solver and no reverse trajectory must be stored.

The published objective is nevertheless a continuous Gaussian
velocity/flow-matching construction, not a directly reusable categorical loss.
DRM also has tractable categorical action probabilities, so the method's main
likelihood-free motivation is weaker here. The closest staged categorical
tests already cover its transferable ideas: GROW forward-masks clean online
completions and applies signed group-centered reward; DGA/DiPOD provide explicit
positive-versus-negative preference pressure; all remain anchored to a frozen
source. Calling any of those arms DiffusionNFT would overstate fidelity.

Do not add another GH200 arm before those existing comparisons report. If they
show a real gain, the next controlled ablation should compare signed-centered
GROW with an explicit two-branch categorical target built from the same clean
rollouts, using a soft/EMA behavior update and identical examples, forward
calls, and checkpoints. It must include positive-only, negative-only, and dual
branches, because the paper's central empirical claim is specifically that
negative data prevents the collapse seen with positive-only fine-tuning.

### AGRPO boundary estimation: implemented, hold as a variance control

[AGRPO](https://arxiv.org/abs/2510.04019) derives policy optimization directly
over the tractable transition probability of an individual masked-diffusion
step. It rewrites the full mean over all denoising actions as an expectation
over sampled actions, then uses either uniform Monte Carlo boundaries or
low-discrepancy stratification. Its entropy-importance variant samples a
boundary in proportion to detached action entropy and applies the reciprocal
sampling-probability correction, so the estimator remains unbiased.

This clarifies three existing DRM settings. `random_uniform_all` is the direct
uniform Monte Carlo control over all deployed actions. Fixed `uniform`
boundaries are a deterministic quadrature-like approximation, not an unbiased
Monte Carlo estimator. `entropy_topk` deliberately retains only the largest
observed entropy states and has no importance correction, so it is a useful
credit diagnostic but must not be described as AGRPO entropy importance
sampling.

The trainer now also accepts `stratified_uniform_all`. For horizons evenly
divisible by the replay budget, it samples one **batch-shared** boundary
uniformly from every equal contiguous stratum of `[0,T)`. Thus every action has
identical inclusion probability and the selected mean is an unbiased estimate
of the complete stepwise mean, while covering the trajectory more evenly than
an IID subset. The function fails closed for unequal integer strata rather
than silently using biased weights. This covers the intended DRM settings
`T=16,k=4` and `T=32,k=4`; reproducibility, one-per-stratum coverage,
empirical marginal uniformity, and the invalid-horizon rejection are directly
tested.

This is a DRM variance-control analogue, not an exact reproduction of the
released AGRPO sampler. The public implementation stratifies all `B*k`
continuous uniforms jointly, reshapes them per rollout, truncates each rollout
at its last useful action, and—in entropy mode—uses a per-rollout inverse CDF
plus reciprocal-probability weighting. DRM currently stores one common set of
replay boundaries for the complete batch. Exact AGRPO therefore requires a
per-row boundary-record layout; do not infer it from the batch-shared option.

Do not insert another GPU arm ahead of the serialized causal queue. If an
existing scalar or SD-RL arm shows unstable gradient norms or strong dependence
on replay-boundary seed, compare fixed-uniform, IID-uniform-all, and
stratified-uniform-all from the same source. Implement per-rollout entropy
importance only with the paper's reciprocal-probability correction; the
present batch-shared boundary record is not sufficient for that exact test.

### Distribution matching as reward: useful principle, no categorical arm yet

[$R_{dm}$](https://arxiv.org/abs/2603.28460) shows that a continuous Gaussian
distribution-matching gradient can be written as a policy gradient using the
difference between real and fake score estimators as a dense reward. GNDM
normalizes that dense reward within groups sharing both the generation and
forward-noise timesteps. GNDMR separately normalizes terminal external rewards,
combines the two advantages, and rescales their relative contribution using a
time-varying distribution-matching magnitude. Its ablations favor group
normalization, shared within-group timesteps, and adaptive rather than fixed
reward weighting.

Those are relevant warnings for the joint SD-RL arm, but the paper does not
define a drop-in categorical objective for DRM. Its exact equivalence uses a
Gaussian transition residual divided by transition variance and requires
separate real/fake score estimators. Replacing those objects with categorical
JSD or teacher-student KL would be a new method, not an implementation of
GNDMR. The current reward-only, distillation-only, and joint SD-RL comparison
should therefore run unchanged. If the joint arm is promising but unstable,
the first justified follow-up is to normalize its verified trajectory-
distillation signal and terminal reward separately and match their observed
gradient norms; it must be labeled a DRM adaptation rather than `$R_{dm}$`.

### Separate generation-order controller

[Reinforcing the Generation Order of Multimodal Masked Diffusion
Models](https://arxiv.org/abs/2607.08056) provides a cleaner version of the
small-head idea than training a generic answer-correctness classifier. It keeps
a dedicated unmask-policy module over the final hidden state, timestep, and
mask indicator; the module assigns one score per masked position and samples
the retained set with a Plackett--Luce policy. Terminal group-relative reward
then trains the position policy over the full denoising trajectory.

Our current mask-aware DRM policy has exact Plackett--Luce position scores, but
those scores are the sampled token log probabilities divided by temperature.
Consequently, position credit and value credit both update the same categorical
logits. A separate lightweight order head would isolate the question “which
cell should be trusted now?” from “which color belongs in this cell?” and could
improve ordering without perturbing the pretrained token distribution as much.
This is especially relevant if a checkpoint has useful pass@max coverage but
weak pass@1/pass@2 ranking.

Do not fold this into the current scalar/row/tree/DiSPO queue, because it changes
the deployable architecture and would confound those objective comparisons.
If those arms show that position credit is useful, run it as a new matched
architecture study: initialize the order head to reproduce the existing
sampled-log-probability score, first freeze the DRM backbone and train only the
head, then compare an order-head-only arm with a low-learning-rate joint arm.
Inference must actually use the learned head, and the baseline must use the
same stochastic token sampler and Plackett--Luce action count. Required reports
are pass@1/2/max, mean rank of correct candidates, token-policy KL, order-policy
KL, and the fraction of selected positions differing from confidence order.

The code-level feasibility boundary is now explicit. After each recurrent DRM
call, `new_carry.recurrent_state.decode_latent` contains the final per-cell
hidden state needed by an order controller (with the puzzle prefix removed),
plus the state already carries outer timestep and mask fraction. It is detached
when returned by the core, which is sufficient for a frozen-backbone/head-only
pilot. A joint-backbone arm would instead need an explicit non-detached replay
feature output. More importantly, the current AIRV implementation calls
`RecursiveReasoningModel.update_drm_eval_carry`, whose only deployed choices
are independent random remasking or max-softmax confidence remasking. It never
loads or invokes a training-only RL head. Therefore the controller must be a
checkpointed optional architecture module and that method must use its scores;
saving a sidecar head from `train_drm_rl.py` and discarding it during AIRV would
be invalid. The module should initialize to zero additive score so attaching it
exactly preserves the existing policy before training, and the checkpoint
loader must fail if a controller-enabled config cannot find its tensors.

If that post-training head works, the longer-horizon architecture experiment
should move order learning into pretraining rather than assuming the two-stage
design is optimal. [LoMDM](https://arxiv.org/abs/2602.02112) jointly learns a
context-dependent generation order and masked-diffusion backbone from scratch,
motivated by the cost and possible suboptimality of fitting an ordering policy
after the denoiser is fixed. For DRM, the corresponding controlled comparison
would keep width, recurrent depth, masks, data, and optimizer fixed; add a
zero-effect order head from initialization; and train its order likelihood
jointly with output denoising. This is a future full-pretraining study, not an
RL arm to splice into the current post-conjoint queue.

The current token-exact arm is still a terminal-reward method: final cell
correctness is assigned backward to the boundary that committed each cell. A
more distinct next experiment is **potential-difference trajectory credit**.
At each retained denoising boundary, compute a support-grid potential such as
valid-cell accuracy (plus a separate exact-grid bonus) and use
`r_t = phi_t - phi_(t-1)`. The rewards telescope, but they identify when a
trajectory gains or loses correct cells instead of applying the same terminal
advantage to every action. This is the closest practical DRM analogue of the
intermediate-reward discrete-diffusion framework in
[Zhang et al., 2026](https://arxiv.org/abs/2607.14522), which also motivates
subsampling trajectory boundaries to control recomputation cost. Run this only
after token-exact credit so the two mechanisms remain identifiable.

The corrected full-suite continuous-time launcher is now storage- and
recovery-bounded. Its six real-model batch probes bind the exact source SHA
and support dataset, then discard their step-1 weights after recording
throughput and peak memory. Every AIRV file must match its milestone
checkpoint and the 220-task/272-query full suite. Metrics for all four AIRV-32
milestones remain, while only the selected checkpoint and final step-200
endpoint are retained after selection. The revised path passes `7/7` locally
and `6/6` in its isolated checkout; its waiter was restarted without changing
queue order.

The initial implementation scores the post-action committed grid, not the
uncommitted full proposal: a correct committed target cell contributes
positively, an incorrect one contributes negatively, and masked cells
contribute zero. Boundary differences telescope exactly to the final retained
potential and are normalized within the same rollout/view groups as the scalar
objective. The coefficient-zero path preserves the existing trainer. Focused
tests cover causal committed-cell scoring, regressions, telescoping, and the
existing sampler/generalization paths; the current complete local DRM suite
passes (`645 passed`) and the synced remote focused suite passes (`16 passed`). The
initial coefficient was reduced from `0.5` to `0.1` before launch after the
token-exact screen showed that a half-strength dense auxiliary could sharpen
easy correct modes while deleting a marginal correct candidate. The matched
coefficient-`0.1` screen remains queued behind the complete conjoint-50k
full-suite evaluation, so it cannot delay that higher-priority work. Launcher:
`scripts/run_gh200_w2048_trajectory_delta_rl.sh`; intended run:
`runs/drm_w2048_step1600k_ttt5k_trajectory_delta_rl_20260809/`.

An equation-level comparison with the masked-model specialization of the
continuous-time paper clarifies what this arm does and does not test. The
paper's vertex-policy likelihood is a product over token values selected at a
monotonic top-confidence unmasking boundary, and its practical estimator
uniformly subsamples denoising boundaries while reusing the identical subset
for behavior/current/reference likelihoods. DRM likewise replays actual
intermediate recurrent states, but the original `uniform` option actually
retains four **fixed evenly spaced** boundaries out of sixteen. That is a
deterministic quadrature rule, not the paper's unbiased stochastic estimator.
DRM's action additionally includes a learned Plackett--Luce remasking order and
its path is deliberately non-monotonic: previously committed cells may be
revised. The potential-difference arm supplies the paper-motivated
mask-tolerant intermediate reward, while GSPO-4 separately tests clipped
behavior-policy reuse. Neither individual arm tests their interaction.

The missing estimator control is now implemented as
`--gradient-boundary-selection random_uniform`. On every optimizer update it
draws four eligible boundaries uniformly without replacement and averages the
four replay losses. The eligible population is exactly the same `[1, T)` range
used by fixed replay, so every boundary has inclusion probability `4/(T-1)`
and the selected mean is unbiased for the full eligible-boundary mean. A
dedicated CPU generator seeded at `seed + 5,000,003` prevents boundary draws
from consuming the rollout RNG; with the same training seed, sampled
trajectories therefore remain matched to the fixed-boundary arm until their
parameter updates diverge. Checkpoint metadata records the derived seed and
W&B already records boundary mean/min/max on every update.

This is a clean scalar-GRPO boundary-estimator ablation, not a claim to
reproduce the complete continuous-time method. It deliberately omits the
paper's reference-policy KL and intermediate reward so the effect of unbiased
time subsampling is identifiable. The launcher
`scripts/run_gh200_w2048_ctrl_boundary_subsample_rl.sh` uses the original
TTT-5k source, seed `820081`, 200 rollout batches, group four, two online views,
batch eight, four random boundaries, Adam-atan2 at `1e-6`, and SFT coefficient
`0.25`. It evaluates every 25-step checkpoint at random AIRV-32, confirms the
selected checkpoint at AIRV-128, and compares both the untouched source and
the original fixed-boundary scalar winner. The width-2,048 smoke and full arm
are serialized after `DISPO_RL_COMPLETE`, and non-winning milestone models are
pruned only after their metrics and candidate diagnostics are materialized.
Focused implementation tests pass (`75 passed` across `test_train_drm_rl.py`
and `test_drm_rl.py`; four direct random-boundary tests).

A paper-closer intermediate-return arm should remain conditional rather than
being silently equated with the existing trajectory-delta auxiliary. Algorithm
2 normalizes all running rewards jointly over group **and time**, normalizes the
terminal reward separately over the group, and assigns boundary `t` the
remaining normalized running-reward sum divided by total trajectory length
plus the normalized terminal reward. Our current trajectory-delta arm instead
standardizes each retained potential difference across its rollout group and
adds it at coefficient `0.1` beside the ordinary terminal objective. The latter
is a useful causal credit diagnostic, but it is not the continuous-time
reward-to-go estimator.

That conditional interaction is now implemented as
`--continuous-time-rtg-coef`. The rollout computes only one detached scalar
committed-grid potential per trajectory row at every denoising step; it does
not retain every width-2,048 hidden state. Adjacent full-step potential
differences are the running rewards. For each prompt and transformed view,
they are normalized jointly over rollout group and time; terminal verifier
reward is normalized separately over the group. Boundary `t` receives the
reverse cumulative normalized running reward divided by the **total** number
of denoising steps, plus normalized terminal reward. At coefficient `1`, this
replaces ordinary terminal advantage rather than being added as a second RL
loss. Only four hidden-state snapshots selected uniformly without replacement
from **all** actions `[0, T)` are replayed. This differs deliberately from the
historical scalar-control sampler over `[1, T)`: Algorithm 2 includes the
initial all-mask action in its trajectory average. The endpoint is therefore
the one-epoch on-policy specialization of Algorithm 2, with an unbiased
time-subsampled mean policy surrogate over its full action population.

The implementation fails closed unless it is isolated REINFORCE with one
policy epoch and all-action random-uniform boundary selection. Existing terminal,
token/row, retained-delta, denoising-progress, stepwise, fixed-state, and critic
credit auxiliaries cannot be combined with it. Scalar-potential
instrumentation is verified not to change sampled trajectories. Tests cover
the exact group-and-time normalization, separate terminal normalization,
inactive groups, full-step collection, and mapping back to retained replay
boundaries; the focused RL suite passes (`83 passed`) and the complete local
DRM suite passes (`730 passed`).

Launcher `scripts/run_gh200_w2048_continuous_time_rtg_rl.sh` is serialized
after the current UDM-GRPO endpoint, by which time both component arms are
complete. It runs only if both the trajectory-delta and random-boundary winners
avoid a pass@2 regression and are lexicographically noninferior to their
matched control. The run otherwise writes an explicit skipped marker. A
qualifying run uses the same TTT-5k source, 200 rollout batches, group four,
two dynamic online views, batch eight, four random boundaries, Adam-atan2
`1e-6`, SFT `0.25`, seed `820081`, AIRV-32 milestone selection, and AIRV-128
confirmation as the component experiments. SFT remains an engineering anchor,
not the paper's path-space reference KL; a later KL ablation would require
scoring the same selected DRM token and position actions under a frozen source
policy.

**2026-08-11 cohort-lineage audit.** The implementation remains useful, but
the historical launcher above is not eligible for the corrected full-suite
queue: it adapts on `arc2_holdout30_aug0_seed626262` and evaluates the old
ARC-2-only suites. It must not be interpreted as, or silently promoted into,
an ARC-1.5-hard100 plus ARC-2-full120 result. A future formal rerun must start
from the SHA-verified matched full-suite post-TTT checkpoint, train only on
`arc15_hard100_arc2_full120_aug0_seed20260808`, evaluate all 220 tasks / 272
query outputs, and pass `audit_ttt_eval_lineage.py` before acquiring CUDA.
Because DRM uses only 16 denoising actions, the paper's long-trajectory
subsampling is not needed for inference cost; four uniformly sampled replay
boundaries remain a variance/compute ablation and must be compared with the
full-boundary estimator. The currently queued Holder/PMPO chain is left
unchanged rather than appending another unvalidated arm.

The corrected port is now implemented separately as
`scripts/run_gh200_w2048_continuous_time_rtg_fullsuite.sh`. It waits after the
current IGPO terminal, uses the SHA-verified ordinary full-suite post-TTT
source, and evaluates updates `25/50/125/200` at AIRV-32 before a prespecified
AIRV-128 gate. Before formal training it runs the focused mathematical and
launcher tests, proves the TTT/AIRV cohort fingerprint, and screens prompt
batches `{4,8,12}` using rollout rows/second with at least 8 GiB allocator
headroom; reward metrics cannot select the batch. The same screen probes
full 16-boundary replay at batches `{1,2,4}` and records the measured
subsampling speedup and memory tradeoff without using it for accuracy
selection. The isolated GH200 preflight
passes `9/9` tests and the real lineage audit with fingerprint
`328959685087a598b3576ff97a623a40e0128743ba1ae07fbb164f960ea29140`.
Persistent session
`drm_w2048_continuous_time_fullsuite_after_igpo_20260811` is waiting rather
than competing with the active Holder evaluation. This is queued protocol
evidence, not an accuracy result.

The full paper comparison is narrower than the launcher name may suggest.
Algorithm 2 uses clipped ratios and multiple inner policy updates; the paper's
reasoning experiments use group size `6`, six inner updates, clip `0.5`, and
LoRA. They report `N=8` retained trajectory steps as a favorable point for
trajectories of roughly `128--512` steps. The DRM arm instead uses full-weight
AdamW, group `4`, one on-policy update, no nontrivial replay ratio, and
`N=4` out of only `T=16` actions. Its existing SFT coefficient is not the
paper's path-space reference regularizer. Therefore this experiment isolates
**continuous-time reward-to-go credit plus unbiased time subsampling**; it is
not a paper-faithful CTRL/GRPO reproduction. A repeated-replay clipped arm is
licensed only if the one-update result preserves or improves full-suite p2
and oracle coverage, at which point `N=4` versus `N=8` and one versus multiple
policy epochs should be crossed rather than changed together.

### August 2026 literature follow-up: dense trace teachers before more RL arms

#### Strict ARC exact-verifier correction

An audit on 2026-08-10 found that the historical RL `exact` flag checked token
content only where the encoded label was non-ignored. Because ignored cells
are the padded portion of the 30x30 canvas, a rollout could match every target
cell yet emit extra colored cells outside the true output board and still
receive the exact bonus. This is not official ARC exact-match semantics. The
failure is visible in the completed symmetric-dOPSD telemetry: mean historical
`rl/exact` is `6.75%`, but bounding-box dimension match is only `2.20%` and mean
outside-region invalid fraction is `83.35%`. This proves that content-only is
not canvas exact, but the initial conclusion was too strong: deployed ARC
evaluation submits the maximum EOS/PAD-bounded color rectangle and may ignore
latent emissions elsewhere.

`arc_verifier_reward` now defaults to `decoded`: the same maximum-rectangle
decoder as `evaluators.arc._crop`, anchored at the known augmented-output
origin for translated online views. It separately logs content-only and the
stronger zero-outside canvas diagnostic. Direct parity tests cover ignored
outside emissions, shape-expanding emissions, wrong content, and translated
geometry. The queued path critic, HolderPO, self-aware scheduler, dOPSD, and
PAPO checkouts all received decoded semantics before training began.

This correction does not invalidate measured AIRV evaluation scores of prior
checkpoints—the evaluator's official candidate exact matches remain valid—but
it changes their causal interpretation: historical RL was trained with a
content-match bonus contaminated by shape-invalid false positives. Any claim
about the benefit of exact-reward GRPO therefore requires a genuinely matched
decoded-verifier replication. Binary dOPSD must use that same decoded signal; canvas
strictness remains only a diagnostic, while continuous cell-validity remains a
useful shaped control.

The first correction experiment is implemented in
`scripts/run_gh200_w2048_strict_exact_grpo_replication.sh`. From the same
query-label-free annealed-conjoint post-TTT checkpoint it reuses the completed
historical-content control and trains decoded exact with identical AdamW `1e-6`, 125
updates, prompt batch 8, group 4, two online-complete augmentation views, four
replay boundaries, SFT `0.25`, rollout seed, and checkpoints 25/125. Both arms
and both milestones receive the full ARC-1.5 hard100 plus ARC-2 full120
AIRV-32 evaluation; no query-label winner is selected. It is serialized
immediately after the active RL/clean-tail full confirmation, ahead of later
critic/scheduler objectives, because establishing a valid base reward is more
fundamental than comparing additional credit mechanisms.

Telemetry subsequently exposed that this reused control is not a one-factor
causal comparison. Its old code defined dimension match from the bounding box
of every latent-canvas color emission, whereas decoded-exact uses the
evaluator's submitted rectangle; mean dimension match is `1.4875%` versus
`82.0500%`, with dimension coefficient `0.5`. The four running evaluations are
therefore retained as a complete reward-contract comparison, not labeled an
exact-only ablation.
The matched first update removes stochastic ambiguity: content exact
`7.8125%`, cell accuracy `91.4756%`, and invalid fraction `54.9693%` are
identical, while dimensions are `0%` versus `73.4375%`; the observed reward
gap `0.3671875` is exactly the `0.5`-weighted dimension gap. The replacement
launcher writes this equality check as
`matched_step1_geometry_confound_audit.json` before acquiring CUDA.

The exact-only repair is implemented in
`scripts/run_gh200_w2048_decoded_geometry_content_control.sh`. It trains a
fresh content-only arm under the corrected decoder geometry with the same
source, seed, AdamW `1e-6`, 125 updates, prompt batch eight, group four, two
complete online views, four boundaries, and SFT `0.25`. A preflight probe
requires identical dimension, cell, and invalid-emission components between
content-only and decoded modes while making their exact flags differ. After a
one-update CUDA smoke, both step 25 and 125 receive full-suite AIRV-32. The
path critic now waits for this control's GPU-complete marker, so the causal
repair cannot race the downstream queue.

A matched pair of real width-2048 one-update CUDA smokes confirms canvas
contamination through the complete rollout/backward/checkpoint path. On the identical
four sampled support trajectories, the historical content-only flag fires on
`50%`, while zero-outside canvas exact is `0%`; mean invalid fraction is
`100%`. That is not the official correction. The first evaluator-decoded
formal update instead has `7.8125%` exact samples and `18.75%` mixed groups;
update 10 has `17.1875%` exact and `37.5%` mixed groups. Across all `125`
completed updates, decoded exact averages `9.7750%`, mixed-exact groups average
`12.9500%`, all-wrong groups average `83.9000%`, mean cell accuracy is
`81.1288%`, and mean gradient norm is `1.4081`; both endpoint activity audits
pass. The first full-suite result, historical content-only step 25, reaches
combined pass@1/2/32 `13.6364/16.8182/19.6970%`. The matched no-RL checkpoint
is the identical annealed-input-denoising TTT source and reaches
`14.7727/16.3636/18.5606%`; the previously cited
`14.0909/14.6970/18.1061%` row is a different clean/no-aux TTT endpoint.
Historical step 25 therefore changes pass@1/2/32 by
`-1.1363/+0.4546/+1.1364` points. This does not identify the corrected reward;
this is a correction to the draft comparison, not to any treatment score. The
matched source is `input_denoising_lite_annealed_aux/step_6250`, SHA-256
`9c871f6d410ec623ffb8d8ffafa573e0d3e82258d40aae2635409b25b00c68d9`.
Both comparison launchers now reject baseline metrics whose checkpoint field
does not exactly equal that source.
historical step 125 and decoded-exact steps 25/125 describe the full contract
change, while the fresh corrected-geometry content arm supplies the exact-only
contrast. Historical canvas
diagnostic artifacts remain under
`/media/jcole75/8T/arc2026-runs/drm_w2048_{strict_exact,content_only}_rl_smoke_20260810_v2/`.

Historical content-only step 125 subsequently reaches combined
pass@1/2/5/10/32 `14.3182/15.4545/17.5000/18.1061/19.4697%`. Relative to its
matched no-RL source it changes
`-0.4545/-0.9091/+0.5303/+0.6819/+0.9091` points, and pass@2 is `1.3637`
points below historical step 25.
Query oracle coverage remains `47`; versus no-RL, five correct outputs are
gained and three lost, while the 42 shared-correct outputs improve mean rank by
`0.5238` and mean votes by `1.3095`. This is evidence that extra updates can
strengthen some candidates while degrading the top-two task metric, not a
reason to choose step 125 before the corrected-geometry causal contrast.

Decoded-exact step 25 reaches combined pass@1/2/5/10/32
`13.8636/15.6818/17.4242/18.1061/19.0152%`. Relative to matched no-RL it
changes pass@1/2/5/10/32 by
`-0.9091/-0.6818/+0.4545/+0.6819/+0.4546` points, and trails historical step
25 by `1.1364` and `0.6818` points at pass@2 and pass@32. Its query oracle is
`46` versus `45` for
no-RL and `47` for historical step 25. Among 43 correct queries shared with
no-RL, mean rank worsens `0.2093` position. This remains a full-contract result
because of the dimension confound; only the queued fresh corrected-geometry
content control can identify the exact bonus.

Decoded-exact step 125 is also complete at full-suite coverage. Combined
pass@1/2/5/10/32 is `14.3182/16.1364/17.5000/17.9545/18.4091%`, or
`-0.4545/-0.2272/+0.5303/+0.5303/-0.1515` points versus matched no-RL.
Relative to
decoded step 25, pass@1/2 rise by `0.4546` points but pass@32 falls by
`0.6061`; query oracle coverage falls from `46` to `43`. Among the 42 outputs
correct at both decoded checkpoints, mean correct rank improves by `0.4524`
and mean votes by `0.2143`, with eight promotions and four demotions. The
longer arm therefore concentrates some surviving candidates while losing
deeper coverage. It is still a full-contract comparison because of the
dimension confound.

The fresh corrected-geometry content-only arm has passed its synthetic
geometry probe, matched-step-1 audit, focused tests, lineage checks, and a real
CUDA smoke. Its formal first update is exactly matched to decoded exact on
content exact (`7.8125%`), decoded-exact telemetry (`7.8125%`), dimensions
(`73.4375%`), cell accuracy (`91.4756%`), invalid fraction (`54.9693%`),
reward (`1.3007706`), and gradient norm (`2.4749`). Formal W&B run `pqfnzhh5`
is complete; both prespecified full-suite AIRV-32 causal endpoints are complete
and validated at 220 tasks/272 query outputs.

The fresh arm has now completed all 125 updates and both endpoint activity
audits pass with 26 changed tensors and mean gradient norm `1.3210`.
Fresh-content versus decoded-exact complete-run means are: reward
`1.2061/1.2102`, cell accuracy `81.0989/81.1288%`, dimensions
`82.375/82.050%`, invalid fraction `83.0156/82.7546%`, mixed-exact groups
`13.30/12.95%`, shaped collapse `3.60/3.70%`, and throughput
`0.06524/0.06518` updates/s. Fresh content exact is `9.5375%`; decoded-exact
telemetry on the same fresh trajectory is `9.9000%`, while the decoded arm
optimizes `9.7750%`. The comparison therefore changes only a small exact-label
subset without producing a gross optimization or throughput mismatch.

Fresh corrected-geometry content-only step 25 is now complete at full
220-task/272-query coverage. Combined pass@1/2/5/10/32 is
`13.8636/17.0455/17.6515/18.1061/19.0152%`, versus decoded exact
`13.8636/15.6818/17.4242/18.1061/19.0152%`. Oracle coverage is tied at `46`.
Decoded exact has one pass@2 gain and five losses relative to fresh content;
its `-1.3636`-point delta has bootstrap 95% interval
`[-3.4091,+0.4545]`, probability positive `7.15%`, and sign-flip `p=0.2500`.

Against matched no-RL, fresh content changes pass@1/2/5/10/32 by
`-0.9091/+0.6819/+0.6818/+0.6819/+0.4546` points. ARC-1.5 pass@2 ties at
`29%`; ARC-2 improves `5.8333% -> 7.0833%`. This is evidence that content match
is useful partial credit when evaluator-correct dimension and invalid-output
terms remain in place.

The update-125 endpoint resolves the preregistered contrast. Fresh content
reaches combined pass@1/2/5/10/32
`13.1818/16.1364/16.7424/17.4242/21.0606%` with query oracle `51`; decoded
exact reaches `14.3182/16.1364/17.5000/17.9545/18.4091%` with oracle `43`.
Decoded exact therefore changes pass@1/2/5/10/32 by
`+1.1364/0/+0.7576/+0.5303/-2.6515` points. Pass@2 is an exact two-gain,
two-loss tie (bootstrap 95% `[-1.3636,+1.3636]`, sign-flip `p=1.0`). At
pass@32 decoded exact has one gain and nine losses; the interval is
`[-5.1515,-0.4545]` and sign-flip `p=0.0437`.

The conclusion is not that exact reward is useless: it promotes some surviving
answers, as shown by decoded exact's better pass@1 and mean covered-answer
rank. It is that replacing dense content near-match credit with a sparse exact
bit is the wrong composition for this policy. The next reward screen should
retain corrected-geometry content credit and add a smaller decoded-exact
completion bonus. Screen exact coefficients at update 25, preserve the
update-125 endpoint, and reject any setting that improves shallow rank while
materially reducing AIRV oracle coverage. A late exact-bonus anneal is a
secondary arm only if the fixed hierarchical reward first passes that gate.

Artifacts:
`/media/jcole75/8T/arc2026-runs/drm_w2048_geometry_matched_exact_contrast_20260811/`
contains the validated fresh step-25/125 candidate pools, both 100,000-sample
paired comparisons against matched no-RL and decoded exact, and `summary.json`.

Implementation is complete for the resulting hierarchical coefficient screen.
Three independent arms add decoded-exact bonuses `0.25`, `0.5`, and `1.0` to
the corrected content reward. They preserve the source SHA, seed `820102`,
AdamW `1e-6`, batch/group `8/4`, two dynamic complete views, and update-25/125
checkpoints. All six endpoints use full-suite AIRV-32; selection is explicitly
disabled. The launcher runs a real two-view CUDA smoke and checks
`rl/decoded_exact_bonus == weight * rl/decoded_exact` before formal training.
It is serialized after PAPO in tmux session
`drm_w2048_hierarchical_exact_bonus_after_papo_20260811`, with run root
`/lambda/nfs/east-3/arc2026-drm/runs/drm_w2048_hierarchical_exact_bonus_screen_20260811`.

The canvas diagnostic motivates one conditional constrained-RL follow-up, but
not another immediate arm. If evaluator-decoded training improves official
ranks while leaving irrelevant latent emissions high, compare the
fixed `0.25` invalid penalty with a capped dual variable targeting near-zero
outside emissions. Update the dual variable from support-rollout invalid
fraction only, detach it from policy gradients, log constraint violation and
dual saturation, and retain the identical cell/dimension/exact terms. Start
with a one-update CUDA gradient check and a short support-only screen; promote
to AIRV only if invalid emissions fall without blank-output collapse. Do not
run this before the decoded replication and cell-validity dOPSD confirmation,
because those existing experiments may already answer the question more
simply.

### Sparse-group literature triage (2026-08-11)

The decoded run's `83.9%` all-wrong exact-group rate makes sparse exploration
the relevant literature axis, but the recent proposals imply different DRM
experiments:

- [RC-GRPO](https://arxiv.org/abs/2602.03025) attacks all-zero/all-one groups
  by first teaching a policy to condition on discrete reward aspirations and
  then sampling aspiration tokens within each group. A cheap temperature-only
  imitation is not justified here: DRM rollout uniqueness is already `100%`,
  while correctness remains absent. A faithful test would require a small
  reward-conditioned SFT stage and a condition embedding, then an ablation
  that removes only the sampled aspiration. Do not place this architecture
  change ahead of the current dense-credit controls.
- [SORT](https://arxiv.org/abs/2605.11505) repairs all-wrong groups using a
  reference plan. For ARC support items, conditioning on the known query
  output itself would collapse to privileged SFT, which is already present at
  coefficient `0.25`. It becomes distinct only if the guidance is a
  transformation sketch inferred from the other demonstrations without
  exposing the held-out support output; that needs a separate plan generator
  and leakage audit.
- [ReRULE](https://arxiv.org/abs/2606.15333) replays low-reward hard groups
  off-policy. Binary exact all-wrong groups still have zero within-group GRPO
  advantage, so replay alone cannot rescue them. A DRM version should admit
  only mixed-exact or continuously ranked near-miss groups, use clipped
  importance ratios, cap replay fraction, and compare against matched extra
  fresh rollouts.
- [PAPO](https://arxiv.org/abs/2606.08501) is the most direct current test of
  denoising-step credit and authentic-state replay; its four-arm factorial is
  already serialized after the corrected verifier controls. The queued
  dOPSD cell-validity arm is the simpler direct test of whether dense
  near-miss rewards rescue exact-group collapse.
- [PRPO](https://arxiv.org/abs/2601.07182) aligns normalized process advantages
  to the location of outcome advantages instead of trusting a process model
  alone. This is relevant only if DRM's retained-boundary process scores are
  predictive but differently scaled; the existing turning-point/process
  diagnostics should establish that first. A faithful adaptation would shift
  boundary advantages within each trajectory to preserve the terminal
  group-relative outcome center, not simply add another reward coefficient.
- [PAIR](https://arxiv.org/abs/2605.17877) is directly relevant to the running
  correctness-head diagnostic. It finds that pooled hidden-state probes track
  coherence under contaminated prefixes, while attention features retain more
  grounded correctness signal. DRM's partially denoised grids are the same
  kind of contaminated state. The current probe therefore remains a necessary
  baseline; if its terminal AUC improves but conditional top-one recall misses
  the gate, test a correction head over uncertainty-, instability-, and
  mask-weighted latent pools. These pools can be computed while the boundary
  is live, avoiding retention of all `900 x 2048` cell states. Train and gate
  it on the identical whole-task held-out support split before any policy use.
- [SCOPE-RL](https://arxiv.org/abs/2607.11506) separates learning before first
  success from refinement after success. The queued hierarchical bonus screen
  tests the first ARC analogue: dense cell/dimension/content progress remains
  active before evaluator exactness. A second correctness-gated process term
  should be considered only if that screen preserves oracle coverage, and it
  must affect exact trajectories without suppressing the diverse incorrect
  candidates that supply exploration.

The next architectural experiment should therefore be reward-conditioned
exploration only if dOPSD/PAPO show that dense or process credit helps but
still fails to improve top-two accuracy. Otherwise the added condition is
unnecessary complexity.

The frozen correctness-head baseline has completed on exactly this decision
boundary. Its fixed held-out support buffer has 24 exact-positive and 488
exact-negative trajectories (96/1,952 boundary observations) across 56 exact-
oracle groups. At the prespecified terminal update 200, the decoded-exact head
reaches AUC `0.7403`, versus the reward head at `0.5720` and the best label-free
baseline at `0.4348`. Its conditional top-one exact recall is `0.3929`, however,
versus best competitor `0.3571`: the `+0.0357` gain misses the preregistered
`+0.05` margin. The reward head's shaped-reward Pearson is `0.4911`, above the
best label-free `0.3491`. The terminal gate is therefore `VGB_GATE_REJECTED`;
critic-guided policy optimization is not authorized.

A gate-wiring audit found that the old implementation incorrectly read shaped-
reward Pearson from the exact classifier instead of the separately trained
reward-regression head. The corrected contract uses reward-head Pearson
`0.4911` versus label-free `0.3491` and judges the exact head on AUC and sibling
selection only. This does not reverse the old rejection because the
predeclared pooled recall margin still fails. A regression with intentionally
poor exact-head reward correlation now prevents the two heads from being
conflated again.

The exact-head AUC trajectory at updates `25/50/75/100/125/150/175/200` is
`0.4543/0.5168/0.5761/0.6719/0.6558/0.7199/0.7654/0.7403`; conditional top-one
recall is `0.3393/0.3929/0.3750/0.4107/0.3929/0.3929/0.3750/0.3929`.
Update 100 would provisionally clear the recall margin, but selecting it on the
same held-out buffer would be calibration leakage. Retain the terminal decision.
The result establishes learnable correctness ranking in frozen trajectories,
not a safe deployed selector. The next head should compare uncertainty-,
instability-, mask-, and attention-weighted latent pools under whole-task
cross-fitting; only an independently evaluated recall gain should license
policy use.

A post-hoc decision-time audit further separates state calibration from the
actual completed-trajectory choice. The pooled four-boundary result is 22/56
(`39.29%`) exact selections among solvable groups. Terminal-boundary scoring is
8/14 (`57.14%`) for the exact head and 5/14 (`35.71%`) for the reward head, but
stability and agreement also reach 8/14 on those same 14 groups. Mean-path
scoring is 8/14 for exact, 7/14 for reward, 4/14 for stability, and 3/14 for
agreement. This explains how a strong state AUC can coexist with a weak pooled
recall gate, but it does not reverse the rejection: terminal and mean-path
aggregation were examined after held-out labels. The next nested holdout must fix
one path aggregation in advance, report state-level AUC separately, and count
selection recall once per completed sibling group. The executable audit is
`scripts/analyze_path_critic_decision_time.py`.

The next-head feature preflight is also implemented without changing the
deployed mean-pool critic. `path_state_feature_pool_bank` computes five matched,
label-free summaries from the same live boundary: mean, entropy-weighted
uncertainty, unresolved-mask, committed-state instability, and confidence-
weighted pools. Every arm receives the identical nine clock/confidence scalars;
zero-mass weighted pools fall back exactly to mean pooling. The optional
rollout recorder snapshots this compact bank at retained boundaries rather
than storing all `900 x 2048` cell states. The ordinary trainer leaves it off,
and the focused model/trainer/critic tests pass. This is collection
infrastructure, not an accuracy result.

The fresh comparison is now executable as
`scripts/train_drm_path_critic_pool_screen.py`. It uses three disjoint whole-
task roles: training, inner pool selection, and outer confirmation. Five heads
consume one matched rollout stream; the inner split selects at terminal update
200 using predeclared mean-path recall, state AUC, terminal recall, and fixed
pool order. The untouched outer split then applies the `+0.02` state-AUC,
`+0.05` completed-path recall, and corrected reward-head Pearson gates. Both
fixed buffers use 64 canonical prompts, two dynamic complete views, group four,
and four boundaries. No DRM parameter or ARC query label is loaded for an
update. Local and isolated GH200 validation pass 440 tests. Session
`drm_w2048_path_critic_pool_after_hierarchical_20260811` waits behind
`HIERARCHICAL_REWARD_COMPLETE`; no pool-screen result exists yet.

The existing executable collapse audit confirms that ordering on the first 51
fresh-control updates. Exact advantages collapse in `87.13%` of physical
groups (median `93.75%`), while the continuous shaped reward collapses in only
`3.31%` and cross-view credit leaves `99.51%` of groups active. The GEPO
telemetry gate says `do_not_promote`: entropy dispersion is present, but the
median mixed-exact group fraction remains below its prespecified `10%`
threshold. This is evidence against spending the next arm merely reweighting
entropy among already diverse wrong trajectories; dense cell/process credit
is the better targeted intervention.

The decoded step-25/step-125 temporal diversity is partially usable at
inference. A fully label-blind equal-source vote over their retained top-two
grids reaches pass@1/2 `14.5455/16.3636%`, slightly above step 125 alone at
`14.3182/16.1364%`. Including the matched no-RL source reaches
`15.0000/16.8182%`, a `+0.4545`-point pass@2 change over no-RL. The paired
bootstrap interval is `0` to `+1.3636` points and the two-sided sign-flip
`p=1.0`; all of the visible gain is ARC-1.5, with ARC-2 tied. This is not a
compute-matched win because it pools three AIRV-32 sources. Retain it as
evidence that early and late checkpoints are complementary, not as a reason
to spend 3x inference by default. Artifacts are under
`/media/jcole75/8T/arc2026-runs/drm_w2048_decoded_exact_step25_125_selfensemble_20260811/`.

### Conditional coverage-preserving replay: DyJR

[DyJR](https://arxiv.org/abs/2603.16157) is more directly aligned with the
observed `step 25 -> step 125` coverage loss than generic entropy
regularization. It retains only recent correct trajectories in a FIFO buffer
and uses their stored behavior probabilities through a bounded
Jensen-Shannon ratio estimator; replay is a distributional anchor, not another
positive policy-gradient update. The paper expands admission to `20%` during
the first 20 updates, contracts it to `5%`, and evicts entries older than a
maximum age.

A faithful bounded DRM adaptation should:

1. admit only evaluator-decoded-exact support trajectories, prioritizing
   groups with more exact siblings but relaxing toward rare singleton hits;
2. cache one seeded recurrent boundary per admitted trajectory, including
   recurrent latents, state tokens, sampled token/position actions, and their
   behavior log probabilities;
3. evict by optimizer-update age and use `20%` admission for updates 1--20,
   then `5%`; begin with the paper's best maximum age `8` and its next ablation
   `16`, rather than an unbounded history;
4. compute the paper estimator
   `u=exp(log pi_current(a|s)-log pi_behavior(a|s))` and
   `f(u)=u log u-(u+1)log((u+1)/2)` independently for sampled token and
   Plackett--Luce position actions, with finite log-ratio clipping used only as
   a numerical guard;
5. compare decoded GRPO control against JS coefficients `{0.01,0.05,0.2}` in
   a 25-update support-only screen, selecting from prespecified held-out
   support diversity/exact calibration rather than ARC query labels; and
6. run both the selected coefficient and the control for 125 updates with
   full-suite AIRV-32 at steps 25/125, reporting oracle coverage and correct
   ranks even if pass@2 does not improve.

This is distinct from Lp-Reg, which protects plausible low-probability actions
only on current negative trajectories, and from ReRULE, which directly reuses
hard examples for policy updates. It should remain behind dOPSD/PAPO: if those
dense/process-credit arms eliminate the late coverage loss, a replay buffer is
not warranted.

Those screen points are paper-grounded rather than arbitrary: DyJR reports an
inverted-U coefficient sweep with `0.05` best, `0.01` under-regularized, and
`0.2` over-regularized; maximum age `8` is best and degrades monotonically at
`16/32/64`. DRM must still treat these as scale-transfer hypotheses, not
assumed optima.

[StableDRL](https://arxiv.org/abs/2603.06743) does not change that ordering.
Its main target is unstable Monte-Carlo diffusion likelihood ratios; current
one-epoch DRM reinforce uses exact recorded token/position action scores. The
already implemented StableDRL arm belongs in ESPO, where the noisy
sequence-ELBO ratio actually exists.

`scripts/audit_rl_exact_reward_provenance.py` now inventories this contract
across a run tree and rejects inconsistent mode/semantics pairs. The first
remote snapshot found 14 extant `rl_run.json` files and classified all 14 as
`unrecorded`; none of the archived metadata can independently prove strict
semantics. This is not automatic proof that every algorithm used the exact
bonus, but it prevents old metadata from being silently relabeled as strict.
The artifact is
`/lambda/nfs/east-3/arc2026-drm/runs/rl_exact_reward_provenance_audit_20260811.json`.

A separate cohort-lineage audit now prevents a second provenance failure:
using a checkpoint adapted only on ARC-2 holdout30 as though it were a matched
full-suite TTT control. `scripts/audit_ttt_eval_lineage.py` fingerprints task
groups, task/support/query counts, and source-file hashes while allowing only
the expected difference in augmentation count between canonical-support TTT
and materialized AIRV. For an RL run it verifies both `data_path` and the
upstream checkpoint's adjacent `finetune_report.json`; absent provenance fails
closed. The current conjoint-50k TTT and full ARC-1.5-hard100 plus ARC-2-full120
AIRV artifacts pass. The older holdout30-TTT/full-suite transfer artifact fails
with the exact mismatched cohorts and remains a transfer diagnostic only. Five
focused tests include the particularly dangerous case where RL itself uses
full-suite support but starts from a holdout30-adapted checkpoint.

A primary-source scan after the continuous-time implementation identified one
high-value missing mechanism and three lower-priority overlaps.

**Trace-based on-policy self-distillation is the best next candidate.**
[dOPSD](https://arxiv.org/abs/2607.04428) samples a real student state whose
masked fraction exceeds `0.5`, lets the same model act as a more informed
teacher at later points on that trajectory, and distills the teacher into the
student with token-level JSD. For each student-masked position, its teacher is
the average predictive distribution over later states where that position is
**still masked**; later visible states are excluded because they would merely
copy the committed token. The paper's primary form discards incorrect final
rollouts, although it also reports an unverified variant.
[TOPD](https://arxiv.org/abs/2607.16872) similarly keeps only trace-aligned
token decisions that survive into the final response, queries a frozen teacher
on the exact partially denoised states, and reports reverse KL as its strongest
objective. This is not the same as the queued GDSD-TLC arm: GDSD regresses a
centralized score for the final sampled grid toward verifier advantage, while
trace distillation can provide dense, label-free supervision even when every
trajectory in a GRPO group has the same reward.

The implemented DRM TOPD objective has now been checked directly against
equation 22: it minimizes the negative sampled-token score-function product
using the stopped teacher-minus-student log-probability gap, averages retained
positions within each native denoising step, and sums all 16 steps. The frozen
teacher follows the student's visible partial-grid trajectory without sampling
its own alternative path. Interpretability requires evaluating that teacher on
the exact same AIRV views, so the executable run reports the frozen teacher,
the no-RL student, the practical annealed-conjoint reference, and every TOPD
checkpoint rather than assuming that the teacher is an oracle.
The executable screen includes the paper's constant `2e-7` AdamW learning rate
and a `1e-6` DRM transfer-scale arm; both use the same 2,000 student-trajectory
budget and report steps `25/75/125`.

That screen is now complete on the fixed ARC-1.5 hard20 plus ARC-2 holdout30
dev suite.  Random AIRV-32 gives:

| Clean-policy distillation arm | p1 | p2 | p5 | p10 | p32 | ARC-1.5 p2 | ARC-2 p2 | Cell acc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No-RL conjoint/no-aux control | 15.00% | 19.67% | 19.67% | 21.67% | 21.67% | 45.00% | 2.78% | 80.2642% |
| Frozen pre-conjoint teacher | **22.00%** | **24.67%** | **24.67%** | **24.67%** | **28.67%** | **60.00%** | 1.11% | 81.4779% |
| TOPD `2e-7`, step 25 | 15.00% | 19.67% | 19.67% | 21.67% | 23.67% | 45.00% | 2.78% | 80.5740% |
| TOPD `1e-6`, step 25 | 15.00% | **21.67%** | 23.67% | 23.67% | 25.67% | 50.00% | **2.78%** | 81.1729% |
| TOPD `1e-6`, step 125 | 17.00% | **21.67%** | 21.67% | 21.67% | 21.67% | 50.00% | **2.78%** | **81.9967%** |
| dOPSD symmetric JSD, step 125 | 17.00% | **21.67%** | 21.67% | 23.67% | 23.67% | 50.00% | **2.78%** | 80.4722% |

TOPD's useful point is early: `1e-6` at step 25 adds one pass@2 task and two
oracle-covered tasks with no losses at any reported cutoff, changing
pass@2/5/32 by `+2/+4/+4` points and query oracle coverage from `12/70` to
`14/70`.  The paired task-bootstrap intervals are `[0,+6]`, `[0,+10]`, and
`[0,+10]` points, respectively; the tiny dev suite cannot establish
significance.  By step 125 the cell score continues upward but the coverage
gain disappears, which is the same rapid-overfit pattern seen in earlier Muon
and GRPO work.  Symmetric dOPSD at step 125 adds one covered task with no
losses, improving every cutoff by two points except pass@10, but remains weaker
than early TOPD on breadth.  The paper LR mostly moves cell accuracy and does
not improve top-two coverage.  These results justify full-suite confirmation
of TOPD step 25 and dOPSD-JSD step 125; they do not justify more updates.

The accepted training telemetry also exposes why verified dOPSD is a weak-
signal objective here. Exact verification averages only `6.75%` of rows for
the JSD arm; future-state eligibility leaves `6.10%` active rows and `0.777%`
active cells, and only `29/125` optimizer steps have a nonzero gradient. Mean
JSD grad norm is just `0.0602`, compared with `30.84` for TOPD's dense frozen-
teacher objective. This is not an argument for blindly raising the LR: the
paper reports an unverified variant that removes the exact-success gate and
uses every eligible trajectory row. `train_drm_rl.py` now exposes that control
explicitly as `--dopsd-verifier none`, while the default remains
`--dopsd-verifier exact`. Metadata distinguishes
`none_all_eligible_support_rows`, and metrics separately retain the actual
exact-rollout fraction so dense self-imitation cannot be mistaken for verified
learning. The unverified arm is implemented and tested but deliberately not
queued; it becomes eligible only if the full-suite verified-JSD result is
noninferior, because reinforcing later predictions on wrong trajectories can
amplify model errors as readily as it can supply denser credit.

The matched dOPSD follow-up now tests its actual paper-default forward-KL
endpoint (`beta=0`) against symmetric JSD (`beta=0.5`). The implementation
uses the exact forward KL at the endpoint rather than letting an unnormalized
skew-JSD objective shrink to zero, and preserves exact reverse KL at `beta=1`
for future ablations. Both queued arms share the same source, random seed,
trajectory budget, AdamW `1e-6` optimizer, and AIRV-32 views.
They and the TOPD LR arms are guarded by checkpoint-level activity audits:
complete ordered metrics, nonzero gradients and objective-specific active
rows/actions, a changed non-adapter tensor, and an unchanged inference-only
input adapter are all required before evaluation results can be accepted.

A bounded DRM version should record detached token distributions and mask
states at all cheap rollout boundaries, sample a true student state above the
same `0.5` masked threshold, and average only future teacher distributions for
which each scored cell remains masked. DRM remasking is revisable rather than
monotone, so this eligibility must be computed from every actual future state,
not inferred from commit time. The primary ARC arm should retain only exact
support-set rollouts. For cells with no future masked teacher, first **skip the
cell** rather than use the paper's clean-endpoint fallback, because DRM's
endpoint would expose the target token and create a nearly trivial copy
teacher; keep endpoint fallback as an explicit control. Start with same-model
later-state JSD and compare against a frozen source-teacher reverse-KL variant
only if JSD is stable. Keep the ordinary SFT anchor and evaluate this as its
own post-TTT arm rather than adding it to terminal GRPO. Gate implementation on
the existing GDSD and denoising-progress results: if neither dense/self-
trajectory signal helps, another closely related arm is not justified.

The paper-level implementation audit suggests a bounded DRM path that does not
snapshot every width-2048 recurrent state. During the no-gradient rollout,
retain the detached teacher probability tensor and actual mask bitmap at all
16 inference steps; these are small because the ARC vocabulary is only 12.
Independently sample one real student step per rollout row from states with
masked fraction above `0.5`, and snapshot only that row's recurrent input for a
single gradient replay. For each student-masked cell, average teacher
**probabilities** over strictly later recorded states where that exact cell is
still masked. This preserves the paper's full-horizon target while respecting
DRM's non-monotone remasking and avoids copying committed cells. The primary
arm skips cells with no eligible future teacher; the paper's clean-endpoint
fallback is a separate control because it can expose the final token. Keep
only exact-correct support rollouts, stop gradient through the averaged target,
and use generalized JSD with the paper's `0.5` student-mask threshold. This
changes the future implementation estimate from storing roughly 16 complete
width-2048 latent states per rollout to one latent state plus 16 compact
12-class probability grids. It remains gated on the queued dense-credit
results rather than being inserted ahead of them.

The bounded trainer path is now implemented. `models/drm_rl.py` provides
`dopsd_future_teacher_targets` and `dopsd_generalized_jsd_loss`, while
`train_drm_rl.py` can record the compact on-policy trace, sample one eligible
student state per row with a dedicated RNG, replay that state with gradient,
and optimize `--token-objective dopsd`. The target builder validates that each
selected student mask is an actual recorded state, uses the per-step mask
bitmap to support visible-then-remasked cells, averages detached probability
distributions rather than logits, and returns explicit teacher counts and
eligible cells. The loss applies generalized JSD only to exact-verified rows
and non-padding eligible cells, averages wrong rollouts as zero contribution
over the original batch, and stops teacher gradients. Metadata and metrics
record the mask threshold, JSD beta, verified/active row fractions, eligible
cell fraction, teacher steps per cell, selected student step, and student mask
fraction. The trainer rejects incompatible policy losses and multiple policy
epochs so the replay stays genuinely on-policy.

Regression coverage now includes non-monotone eligibility/full-horizon
averaging, teacher-gradient stop plus wrong-row zeroing, rejection of an
off-trajectory student mask, compact on-trajectory capture without changing
the sampled rollout, and verified-row replay with padding excluded. The full
RL utility/trainer/view/gate suite passes (`126 passed`). GPU execution remains
intentionally gated on the earlier dense-credit results, so completing the
trainer does not silently insert another arm into the controlled queue.

The fail-closed launcher is now
`scripts/run_gh200_w2048_dopsd_rl.sh`. It waits for both the denoising-progress
and GDSD-TLC terminal markers, and now also waits for the final SD-RL marker
before it can touch the GPU. It then compares each winner with their common
random AIRV-32 control using pass@2, pass@1, pass@5, pass@10, and cell accuracy
in that order. It writes `gate.json` and runs only if at least one dense-credit
winner is lexicographically better; otherwise it writes
`DOPSD_RL_SKIPPED`. A qualifying arm uses the same TTT-5k source, 200 rollout
batches, group four, two online augmentation views, batch eight, Adam-atan2
`1e-6`, SFT `0.25`, exact-rollout verification, student mask threshold `0.5`,
generalized-JSD beta `0.5`, and no position/entropy/ELBO policy loss. Random
AIRV-32 selects among 25-step checkpoints and confidence AIRV-32/128 confirms
the winner. The isolated remote checkout is
`repo_w2048_dopsd_20260809`; both local and remote full RL suites pass after
aligning its augmentation helper (`126 passed`). The persistent remote session
`drm_w2048_dopsd_rl_20260809` is queued at the evidence gate without touching
the currently running GPU workload.

Because the model's Plackett-Luce position policy is driven by sampled-token
confidence, the queued arm also logs a label-informed **diagnostic** for the
arbitrary-order “flexibility trap.” Across adjacent partial transitions that
both reveal and retain valid cells, it compares model confidence and gold-token
probability on revealed versus still-masked cells. The forced final reveal and
padding are excluded. A widening positive confidence gap without a comparable
gold-probability benefit would indicate that RL is learning to postpone hard
cells rather than solve them. These values never enter the loss; they only
determine whether a later fixed/raster-order ablation is scientifically
justified.

**External-rollout integration is promising only when a genuinely stronger
ARC policy exists.** [ERILS](https://arxiv.org/abs/2608.01717) reports that
higher-reward external trajectories help when on-policy successes are rare,
but that rewards from external and on-policy sources must be processed
separately. ARC grids have fixed length, so its length-control contribution is
irrelevant here. Gold outputs used as external trajectories reduce to the
forward-corrupted supervised objective already supplied by SFT. A future test
would instead need trajectories from a demonstrably stronger checkpoint or
decoding policy, source-specific advantage normalization, and explicit
off-policy scoring; do not queue it merely by relabeling gold SFT examples.

**Attention-guided ordering mostly overlaps our learned position action.**
[AGDO](https://arxiv.org/abs/2606.12273) derives an unmasking order from
attention to visible context and weights influential tokens during RL. DRM
already samples and optimizes a Plackett-Luce commit order, so the identifiable
ablation would use attention influence only as a prior or auxiliary target for
that position policy. It requires reliable attention extraction from the
actual fused DRM layers and should wait until the position-only contribution
of current mask-aware RL is measured.

Finally, [masked diffusion as x-prediction flow](https://arxiv.org/abs/2606.29066)
replaces binary mask/commit states with partially accumulated soft embeddings
and learns a lightweight controller. It is not merely a new reward: the paper
first applies only 100--400 expected-embedding alignment updates to a pretrained
masked model, then trains a separate token-wise step-size policy with GRPO.
That makes a support-only post-TTT analogue plausible, but still not directly
comparable to actor updates on DRM's discrete token/remasking policy.

Two ACL 2026 methods sharpen the interpretation of arms already in this
queue. [TA-GRPO-d](https://aclanthology.org/2026.acl-long.1723/) uses the
group-z-scored area under each intermediate-reward curve, padded with the final
reward after an early halt, and multiplies the terminal advantage by a
token-specific unmasking-time weight. Its main purpose is to reward trajectories
that become correct earlier while jointly learning an adaptive stopping and
commit schedule. For DRM, cell accuracy at every recurrent boundary is the
direct intermediate reward and the first stable commit is the analogous token
time. However, a new arm now would not isolate much: trajectory-delta and
continuous-time reward-to-go already test intermediate correctness, while the
position-policy arms optimize commit order. If those components help, a later
factorial may test `A_cell = (1 + delta * z(AUC) * w_commit) * A_terminal`
against their additive counterparts and report an exact-accuracy-versus-NFE
frontier. It should not be described as independent evidence before that
comparison.

[AG-GRPO](https://aclanthology.org/2026.acl-long.1724/) mixes ordinary
answer-free rollouts with answer-guided rollouts and computes one shared group
baseline; the paper anchors the known answer while generating a separate
reasoning span, removes that anchor, and re-predicts the answer before scoring.
ARC has no separate textual reasoning span: the entire generated grid is the
answer. Merely revealing gold cells, generating the rest, and training on the
result is therefore very close to the existing forward-corrupted SFT anchor
and can reward conditional copying. A defensible DRM pilot would use a balanced
`2 free / 2 guided` group, reveal a small color-stratified subset of gold cells
only during the first trajectory, then remove every oracle cell and perform a
fresh full-grid rollout before reward. It must compare against a compute-matched
extra-SFT control and a separately normalized free/guided baseline control.
Queue this only if ordinary groups remain mostly zero-variance after the current
entropy-boundary and row-credit experiments; otherwise the extra oracle-
conditioned rollout is unlikely to justify its confounding and cost.

**A learned correctness/ranking head now has a direct diffusion-RL precedent.**
[Diffusion-Gibbs Alignment (DGA)](https://aclanthology.org/2026.acl-long.2131/)
trains a prompt-conditioned energy model with a Bradley--Terry loss over every
strict within-prompt reward pair. Lower energy represents a better complete
sample. It converts those energies into clipped self-normalized importance
weights, samples forward-corrupted versions of the weighted completions, and
updates the policy with its ordinary masked-diffusion reconstruction loss plus
a masked-token KL trust region to a frozen reference. This avoids assigning a
policy-gradient likelihood to the whole marginal diffusion path.

This is related to, but not duplicated by, three queued DRM arms. The path
critic predicts boundary returns and redistributes policy-gradient credit;
pairwise DPO directly separates preferred and rejected trajectory likelihoods;
UDM-GRPO applies signed verifier advantages to forward-corrupted final grids.
DGA instead learns a smooth terminal ranking function and uses only positive,
normalized weights for pretraining-aligned diffusion fitting. It therefore is
the most principled version of the earlier proposal to "train a head to decide
whether an answer is correct."

A bounded DRM-DGA pilot should use a disposable terminal-energy MLP over a
label-free pooled recurrent representation of `(support, query, sampled
completion)`. Construct that representation with one clean-completion recurrent
pass at diffusion time zero; never expose the gold grid to the head. For each
`G=4` rollout group, train on every strict pair induced by the existing exact,
shape, and cell reward. Then set `w_i = softmax(-E_i / alpha)`, cap each
unnormalized contribution at `gamma / G`, renormalize, and log ranking accuracy,
weight entropy, clipping fraction, and `ESS = 1 / sum_i w_i^2`. Use three
uniform forward-corruption draws per completion, fit the sampled clean grid
with the weighted DRM denoising loss, and add the paper's masked categorical KL
against the frozen TTT source. Keep the energy model out of deployable
checkpoints and use it neither for AIRV ranking nor inference.

The reusable DGA mathematics are implemented in `models/drm_rl.py`.
`TerminalEnergyHead` has a zero-
initialized final projection, so its initial weights are exactly uniform;
`strict_pairwise_energy_ranking_loss` uses every strict within-group pair and
gives reward ties zero loss and zero gradient;
`clipped_self_normalized_energy_weights` reports ESS, normalized entropy,
maximum weight, and clipping fraction; and
`weighted_masked_diffusion_alignment_loss` combines the weighted forward-
reconstruction NLL with a masked categorical current/reference KL. Focused
tests verify gradient direction, tie behavior, normalization, clipping, and the
zero-KL reduction. The local trainer also accepts the isolated `dga` objective:
it builds label-free terminal features with a clean-completion recurrent pass,
updates the energy head before policy fitting, freezes the exact source model
for KL, uses uniform forward timesteps, and checkpoints the training-only head
separately from deployable DRM weights. Tests verify that changing gold labels
cannot change terminal features, the head learns the expected pair ordering,
policy gradients are finite, and the reference receives no gradient. The
complete local DRM suite passes (`753 passed`), and CLI/static checks pass.
The identical trainer path also supports `dga_weight_source=raw_reward`, which
skips the learned head and applies the same temperature, clipping, masks, KL,
and SFT anchor directly to verifier-reward Gibbs weights. This is the required
compute-matched control for whether the head smooths sparse rewards rather than
merely adding another reward-weighted reconstruction update.

The remote launcher is now implemented as
`scripts/run_gh200_w2048_dga_rl.sh` and serialized after the existing
continuous-time terminal marker. It runs learned-energy and raw-reward
weighting as separate 200-step arms with identical source, seed, rollout
budget, three uniform corruption draws, frozen-reference KL `0.01`, SFT
anchor `0.25`, Adam-atan2 `1e-6`, and AIRV-32 milestone evaluation followed
by AIRV-128 confirmation. Every training step is also written to durable
`training_metrics.jsonl`; selection can therefore audit tail ESS, weight
entropy/clipping, strict-pair coverage, and energy ranking accuracy without
depending on W&B history. The terminal gate requires no pass@2 regression at
AIRV-32 or AIRV-128, higher learned-energy ESS than raw-reward weighting, and
above-chance energy ranking on strict pairs. The energy head remains
training-only.

The bounded ARC pilot intentionally makes three estimator choices explicit.
It implements the paper's `KL(current || reference)` direction and its
normalize, cap at `gamma/G`, then renormalize order exactly. It uses the full
weighted expectation over all four candidates rather than sampling one
candidate from the categorical weights, which is a lower-variance
Rao--Blackwellized estimate of the same finite-group expectation. It also
holds temperature `alpha=1` and the exact source reference fixed for all 200
updates instead of adapting temperature from ESS or periodically refreshing
the reference. Those fixed choices avoid a second online control loop in the
first causal screen; ESS is logged as a diagnostic, and any adaptive-
temperature/reference follow-up must be separately prespecified.

Do not run DGA ahead of the existing path-critic, pairwise-DPO, and UDM-GRPO
arms. Its launcher waits behind those results, then compares it
directly against UDM-GRPO with the same TTT source, rollout budget, masks,
optimizer steps, and SFT anchor. Include a raw-reward-weighted control: if that
matches the learned-energy arm, the head adds complexity without useful reward
smoothing. A defensible promotion gate is no AIRV-32 pass@2 regression versus
the matched scalar-GRPO control, higher ESS than raw reward weighting, and
independent AIRV-128 confirmation.

### August 2026 follow-up: off-policy energy matching and schedule curricula

[EMBR](https://aclanthology.org/2026.eacl-srw.57/) is the clearest mechanism
in the latest scan that is not already represented by the queue. It minimizes
the squared mismatch between the policy/reference log-density difference and
the reward difference under an arbitrary replay distribution. Its contrastive
form removes the prompt-specific partition constant, and EMBR-U constructs a
strict upper bound using both the diffusion ELBO and an evidence upper bound.
Unlike off-policy PPO, it does not need an importance ratio for replayed
samples.

This differs materially from DGA. DGA fits a disposable learned energy to
within-group reward order, turns that energy into positive Gibbs weights, and
performs weighted diffusion reconstruction. EMBR directly regresses the
current-versus-reference sequence-energy difference toward verifier-reward
differences. For ARC, the useful experiment would therefore be an **offline
replay** arm over immutable `(support, query, sampled completion, verifier
reward, source checkpoint)` records collected by the existing on-policy
screen. It should use strict within-prompt pairs, multiple coupled mask draws
for both current and frozen reference models, and EMBR-U rather than simply
substituting an ELBO into a difference of log likelihoods. Compare against
pairwise DPO and DGA using the same unique completions and number of optimizer
updates. Do not queue it until DGA completes: if neither learned-energy nor
raw-reward Gibbs alignment improves AIRV-32/128, an even more elaborate
energy-matching surrogate has a poor cost-benefit case.

[BGPO](https://aclanthology.org/2026.acl-long.343/) is complementary rather
than another credit signal. It rewrites an ELBO-based on-policy objective as a
linear sum over Monte Carlo samples so those samples can be accumulated with
constant activation memory; on policy, the bound has the same value and
gradient as the original ELBO objective. Our UDM/DGA forward-corruption losses
are already linear per mask draw, so the immediate DRM lesson is mechanical:
stream mask samples and accumulate gradients before increasing their count.
Do not label the existing boundary-subsampling arm BGPO--its boundaries are
denoising actions, whereas BGPO's samples estimate sequence likelihood.

[T-star](https://aclanthology.org/2026.acl-short.67/) progressively doubles an
autoregressive diffusion model's response block size and performs trajectory
RL at each size, including both ordinary and half-block-shifted partitions.
DRM has no autoregressive response blocks: it revises a fixed grid globally,
so copying the published curriculum would invent an architecture mismatch.
The closest identifiable ARC analogue is a **commit-quota curriculum**: begin
RL with few newly committed cells per recurrent boundary, then increase the
quota toward the deployed inference schedule while alternating ordinary and
spatially shifted cell partitions. Test that only if inference-allocation RL
shows an accuracy/compute gain; otherwise it is schedule engineering without
evidence that commit parallelism is the bottleneck.

Finally, the already queued tree arms cover the bottom-up reward component of
[d-TreeRPO](https://aclanthology.org/2026.acl-long.994/), but not its
late-training confidence self-distillation. If the tree arm wins, a bounded
follow-up should add the paper's late-rising same-trajectory distillation and
compare it against the previously documented dOPSD-style
later-state teacher. If the tree arm loses, do not rescue it by changing two
mechanisms at once.

### August 10 source audit: AWM deduplication and d-TreeRPO distillation

The official [Advantage Weighted Matching](https://arxiv.org/abs/2509.25050)
implementation was audited at commit
`15f91b8596168bc2399824eea18c0e1d07df7781`. It samples final rollout
latents, independently forward-noises those clean latents at training
timesteps, evaluates the ordinary flow-matching residual, and multiplies that
matching score by a clipped group-relative advantage. Its optional reference
and EMA penalties regularize model-output differences at the same noised
states. That is a continuous-flow instance of the mechanism already isolated
by the queued DRM `udm_grpo` and `grow` arms: rewarded final samples are
forward-corrupted back onto the pretraining state distribution and their
ordinary denoising likelihood is signed by verifier advantage. AWM's
generalized-Huber transform is specific to continuous squared residuals; an
arbitrary robust transform of categorical cross-entropy would not be a
paper-faithful discrete transfer. **No additional AWM-labelled GPU arm is
queued**, because it would duplicate GROW/UDM evidence rather than answer a new
causal question.

The official [d-TreeRPO](https://arxiv.org/abs/2512.09675) code was audited at
commit `3eb6f215184bd078e948651539ce046133a68174`. Beyond the bottom-up sibling
advantages already implemented for DRM, it supplies a distinct self-
distillation target at each shared parent. It keeps only children with positive
local advantage, applies `softmax(A/tau(t))` across those siblings, combines
the weights of siblings proposing the same token, and minimizes the reverse
categorical `KL(q_sibling || pi_theta(. | parent))`. Its coefficient rises as
`lambda_max * (exp(gamma * progress)-1)/(exp(gamma)-1)`, while its target
temperature falls as `tau_max * (1-progress)^beta`. The released defaults are
`lambda_max=3e-3`, `gamma=2`, `tau_max=2`, and `beta=0.7`.

The bounded DRM transfer is implemented in
`tree_positive_advantage_distillation_loss` and the existing variable-width
`tree_policy_backward` replay. Siblings remain grouped by their actual shared
DRM parent. Only cells that were MASK in the parent and newly unmasked by the
child enter the distillation target; this preserves the paper's monotone
transition semantics and does not pretend that inherited or revised visible
cells are fresh actions. Repeated sibling colors are combined before target
normalization. Groups without a positive-advantage child, and cells without a
positive active proposal, contribute exact zero. The historical terminal,
bottom-up, and TMPO paths are bitwise unchanged when the maximum coefficient
is zero. W&B records the realized coefficient, temperature, KL, active-cell
fraction, positive-child fraction, target entropy, and target support.

Launcher `scripts/run_gh200_w2048_dtreerpo_distill_rl.sh` is serialized after
the wd1 endpoint, which itself now follows the complete PKPO-to-TA-GRPO-to-
fixed-raster-to-ESPO chain. It first requires the original bottom-up tree
winner to lexicographically beat the terminal tree control and remain
noninferior to the untouched source at AIRV-32; otherwise it writes a
prespecified skipped marker. A qualifying run repeats the exact source,
rollout seed, binary depth-two tree, 100 updates, Adam-atan2 `1e-6`, SFT
`0.25`, and AIRV-32 milestones, changing only the four published
self-distillation schedule parameters. The selected checkpoint receives
AIRV-128 and matched candidate-rank analysis against the original bottom-up
winner. This is the intended single-factor test; it does not rescue a losing
tree policy by changing both its credit estimator and regularizer.

### RemeDi: dense confidence SFT before remasking-policy RL

The official [RemeDi](https://arxiv.org/abs/2509.23653) paper and inference
repository were audited at code commit
`2e1b19d34db09e345898f6c5b6ed60418659821a`. Its trajectory policy overlaps
strongly with the existing DRM learned revocable scheduler: both repeatedly
choose a fixed-cardinality ordered subset with a Plackett--Luce position
policy, preserve already-visible values when selected, remask excluded visible
positions, and can optimize the joint position/token trajectory from terminal
reward. Repeating that RL objective under a new name would not be a useful
arm.

The source audit did expose one missing causal precursor. Before RL, RemeDi
trains a dedicated confidence stream on dense synthetic states. For one
diffusion time `t`, it masks cells at rate `rho_mask=t`; among the remaining
visible cells it inserts deliberately wrong tokens at rate
`rho_incorrect=4*r*t*(1-t)`, with `r=0.1`. Its confidence target is `1` for a
clean visible token, `0` for an incorrect visible token, and
`stopgrad P_theta(gold | noisy state)` for a MASK token. The head minimizes BCE
over all valid positions. This differs materially from the existing PRISM
head, which learns hard correctness only on a small set of model-sampled
candidate cells, and from the revocable scheduler, which begins as a uniform
policy over max-probability/entropy/mask/time/coordinate features.

The released RemeDi repository currently contains inference/model code but no
training implementation. It builds a four-block UPS weakly coupled to the
32-block token stream, yet its checked-in `inference.py` ranks positions using
the selected token logits rather than the returned `out.confidences`. The
paper's displayed SFT and Plackett--Luce objectives therefore remain the
authoritative contract; the released inference script is not treated as proof
that the learned confidence stream is actually used.

The bounded ARC transfer is implemented in
`sample_remedi_arc_corruption`, `remedi_confidence_targets`, and
`remedi_confidence_bce_loss`, with a frozen-DRM trainer in
`scripts/train_drm_remedi_confidence.py`. ARC replacements are sampled
uniformly from the other nine color tokens and are guaranteed to differ from
the clean color; padding and query labels never participate. One batch-shared
uniform `t` is an unbiased batching approximation to per-example time. The
DRM and its support encoder receive no updates; a zero-initialized scalar head
over final cell states receives the dense BCE signal. Whole task identifiers
are split before dynamic online augmentation, and only support labels are
loaded.

Promotion is deliberately two-stage. A 500-update, batch-16 screen selects a
checkpoint using held-out support calibration only. It needs at least 20 clean
and 20 incorrect visible cells, correctness AUC at least `0.02` above every
label-free baseline, one-cell error recall at least `0.05` above the best
baseline, and lower Brier score. A passed head then controls NAVIRA-style
score/remask/refine inference at exactly 17 forward calls and must beat
ordinary decoding plus random, max-confidence, and stochastic-confidence
controls at AIRV-8 before AIRV-32 confirmation. Only an AIRV-32 win licenses a
later joint confidence/token trajectory-RL experiment; failure rejects the
precursor rather than spending another solver-RL arm.

The remote launcher is
`scripts/run_gh200_w2048_remedi_confidence.sh`, in isolated checkout
`repo_w2048_remedi_confidence_20260810`. It waits for either the completed or
prespecified-skipped d-TreeRPO terminal marker, so it cannot race the existing
queue. Its persistent session is `drm_w2048_remedi_confidence_20260810` and its
run directory is
`runs/drm_w2048_step1600k_ttt5k_remedi_confidence_20260810`. Five focused
tests pass in that checkout. This stage is supervised post-training and is not
reported as an RL result; it exists to test whether confidence SFT is the
missing initialization for the already implemented remasking-policy RL.

The conditional trajectory follow-up is now implemented rather than leaving
that causal question underspecified.  If and only if the dense-confidence arm
writes `REMEDI_RL_PRECURSOR_PASSED`,
`scripts/run_gh200_w2048_remedi_scheduler_rl.sh` attaches the exact
source-matched head to the frozen DRM, stops its probabilities, converts them
to cellwise log odds, and uses those scores as the initial Plackett--Luce
position policy.  The existing Transformer scheduler remains a
zero-initialized residual, so GRPO updates neither the DRM nor the confidence
head.  A seven-field checkpoint schema binds the exact confidence-head
SHA-256; production evaluation refuses a missing or different head.

The experiment includes a zero-update RemeDi-prior checkpoint before 100,
250, and 500 residual-RL milestones.  This is the critical causal control: a
gain over random or ordinary confidence alone could come entirely from dense
confidence SFT, whereas a gain over the zero-update prior estimates the added
value of RL.  When available, the earlier uniform-initialized scheduler is
also evaluated under the same source, AIRV-32, NFE-16, and evaluation seed.
Training retains the prior scheduler's batch four, group eight, two PPO
epochs, center-only advantages, boundary coefficient `0.5`, AdamW `3e-5`,
and complete dynamic online dihedral/color/translation augmentations.  A
strict AIRV-32 lexicographic win triggers matched AIRV-128 confirmation.

The isolated checkout is
`repo_w2048_remedi_scheduler_rl_20260810`; 17 focused scheduler/inference
tests pass there.  Its live waiter
`drm_w2048_remedi_scheduler_rl_20260810` accepts only the completed RemeDi
precursor and otherwise writes a prespecified skip marker, so it cannot spend
GPU time on a rejected head or contend with the active queue.

### Latent UPM: generation order from frozen solver states

The July 2026 paper [Reinforcing the Generation Order of Multimodal Masked
Diffusion Models](https://arxiv.org/abs/2607.08056) exposes a narrower gap in
the existing scheduler experiment.  Its Unmask Policy Module receives the
final transformer hidden state at every position together with time and mask
state, then samples a fixed-cardinality ordered subset with a Plackett--Luce
policy.  GRPO accumulates the same terminal advantage over every denoising
boundary.  The paper reports that logit confidence and margin can be
insufficient for spatially dependent outputs; its controller is optimized for
5,000 steps with AdamW, group sampling, zero KL, and full-trajectory replay.

DRM already implements the position policy, full-trajectory replay, and
scheduler-only GRPO.  The missing single factor is the representation: the
current controller sees only max probability, entropy, current MASK state,
time, and coordinates.  The implemented `latent_upm` mode replaces the two
logit summaries with the detached 2,048-dimensional final DRM cell state and
retains MASK/time/row/column features.  The source solver is frozen, and the
hidden tensor is detached before scheduler storage, so neither terminal nor
boundary credit can reach the DRM.  A distinct fail-closed checkpoint schema
records the hidden width and `revocable_latent_upm_ordered_prefix_v1`
semantics; production evaluation refuses a missing or dimension-mismatched
hidden state.

This is deliberately an inspired representation ablation rather than a claim
of paper-faithful reproduction.  It preserves DRM's revocable remasking
transition instead of changing to the paper's monotone unmask process, and it
keeps the existing batch four, group eight, seed `820091`, boundary reward
`0.5`, two PPO epochs, AdamW `3e-5`, and 100/250/500 milestones.  Thus the
causal question is whether semantic/spatial frozen hidden states improve the
same generation-order controller.  Random, confidence, and the selected
summary-feature scheduler are evaluated at AIRV-32/NFE-16; only a strict
lexicographic win receives AIRV-128.

Launcher `scripts/run_gh200_w2048_latent_upm_scheduler_rl.sh` lives in
isolated checkout `repo_w2048_latent_upm_scheduler_rl_20260810`.  Three direct
latent-path tests and 21 combined scheduler/RemeDi regression tests pass on
the remote environment.  Session `drm_w2048_latent_upm_scheduler_rl_20260810`
waits for the RemeDi scheduler terminal marker and the earlier summary-feature
scheduler result, so it adds no competing GPU branch.

### Self-aware generation-order reward on the clean-endpoint conjoint source

[Self-Aware Scheduling (SAS)](https://arxiv.org/abs/2606.23567) supplies a
useful control that is missing from the existing generation-order experiments.
The latent-UPM and revocable-scheduler arms train an order policy from sparse
terminal exact reward, optionally augmented with retained-cell correctness.
SAS instead freezes the denoiser and defines a dense reward from its own
teacher-forced path log likelihood.  In the paper, a one-position monotone
order policy receives `log p_theta(x_i | partial state)` at each reveal, sums
those terms into a trajectory return, and is optimized with group-relative
policy gradients.  It therefore answers whether a model can choose an order
that makes its own remaining predictions easier without first producing a
rare exact rollout.

DRM now has a default-off block/revocable adaptation.  At each actual scheduler
boundary, `self_aware_scheduler_reward` scores the support target under the
frozen solver at the scheduler's selected retained prefix.  Ignored exterior
canvas cells are scored as target token zero so selecting a nonzero proposal
outside the target shape is not silently unpenalized.  The mean selected-cell
log probability is summed over the fixed 16-boundary trajectory, normalized
within each prompt's rollout group, and replayed at every scheduler action.
`train_revocable_scheduler.py` exposes separate
`--terminal-reward-coef` and `--self-aware-reward-coef` switches; their
defaults (`1`, `0`) preserve every historical scheduler run.  The solver and
token policy remain frozen.

This is **SAS-inspired rather than paper-faithful**.  DRM selects a
fixed-cardinality block, may revoke earlier cells, and scores each retained
set, whereas SAS reveals one ground-truth token monotonically.  That deviation
is deliberate: it keeps deployed DRM transition semantics fixed and changes
only the source of scheduler credit.  Query labels are never used; the dense
target likelihood is available only on official support pairs with complete
dynamic online augmentations.

The serialized launcher
`scripts/run_gh200_w2048_self_aware_scheduler_rl.sh` uses the practical
50k-conjoint/100k-example-TTT checkpoint whose final TTT tail is clean and
whose input adapter is bypassed at inference.  From identical zero scheduler
initialization, seed, data order, AdamW `3e-5`, group eight, two policy epochs,
and 250 rollout batches it compares:

- `terminal_exact`: terminal verifier coefficient `1`, self-aware coefficient
  `0`; and
- `self_aware_path`: terminal coefficient `0`, self-aware coefficient `1`.

Both save steps 50/125/250.  The shared zero-update scheduler and every saved
milestone are evaluated at AIRV-32 on the complete ARC-1.5 hard100 plus ARC-2
full120 suite.  Selection prioritizes combined pass@2, ARC-2 pass@2, combined
pass@32, ARC-2 pass@32, then cell accuracy.  AIRV-128 is permitted only if the
best self-aware milestone strictly beats both the best terminal-reward
milestone and the best untouched/zero-update control.  The isolated remote
checkout passes 289 focused tests; the complete local DRM suite passes 1,465
tests.  The idle waiter
`drm_w2048_self_aware_scheduler_after_holder_20260810` is serialized behind
`HOLDERPO_COMPLETE`, so it cannot contend with the active conjoint/full-suite
and RL queue.  This is queued work, not a result.

The separate [D3IM/SCOPE](https://arxiv.org/abs/2606.01026) proposal does not
justify an inference-only arm yet.  D3IM re-predicts all visible and masked
positions at every step, retains the current global top-confidence set, and
allows token-to-token replacement.  DRM's existing confidence-remasking path
already has those essential clean-slate semantics, aside from ARC-specific
nonzero-shape eligibility and its one-percent random tie/exploration tail.
SCOPE's genuinely new factor is post-training on self-generated visible
errors: sample a partially masked support target, commit a confident subset of
the model's own predictions, and supervise both committed and still-masked
positions back to the target.  That sampler-matched correction objective is a
reasonable follow-up only if clean-slate confidence remasking or the current
draft/refine screen shows usable correction behavior; otherwise it would add
solver updates without evidence that the deployed revision sampler benefits.

### CoDD is a structural factorization follow-up, not an RL arm

The official [CoDD](https://arxiv.org/abs/2603.00045) repository was audited at
commit `d9760f41630c3d16c5106da31734e203e99c74c7`. CoDD freezes the base
diffusion model, treats its per-position log probabilities as soft unary
evidence, conditions a separately trained tractable probabilistic circuit on
the visible tokens plus that evidence, samples a joint latent assignment, and
adds the selected circuit log parameters back to the base logits as a
product-of-experts correction. Its released checkpoints are domain-specific
one-dimensional circuits; the demo exposes block/window size, guidance
temperature, and the fraction of the denoising trajectory receiving circuit
guidance. The public repository supplies pretrained circuits and inference
code, but not the circuit-training pipeline described in the paper.

This mechanism is genuinely different from reward-weighted denoising. It
targets the within-step factorization error that remains when DRM proposes 900
cell colors in parallel, so it may explain why candidate-level RL can improve
rank without repairing globally inconsistent shapes. A direct copy is not
defensible for ARC: a row-major HMM prior can privilege arbitrary raster
adjacency, and fitting a 1,024-state circuit to three or four support outputs
would merely memorize their augmented copies. The useful future experiment is
a separately controlled **2-D circuit prior** trained across the large ARC
pretraining corpus, with row-major, column-major, and spatial-tree
factorizations tied or ensembled, then conditioned on support-derived shape
and palette constraints at TTT/inference. It must compare frozen-DRM AIRV with
and without the circuit at identical NFE and candidate count before any RL
combination. No CoDD-labelled GPU job is queued in the current RL chain.

If either trajectory-delta or GSPO-4 passes the prespecified exact-rank gate,
the next bounded factorial experiment should combine
`--trajectory-delta-coef 0.1` with `--policy-epochs 4` and the same separate
`3e-4`/`4e-4` token/position clips. Keep source checkpoint, 200 rollout
batches, four retained boundaries, group four, two views, batch eight,
Adam-atan2 `1e-6`, SFT `0.25`, seed `820081`, and AIRV-32 selection fixed.
This is the closest currently implementable DRM test of intermediate-reward
clipped GRPO. It is intentionally conditional and hypothesis-generating: do
not spend the extra 800 optimizer updates if both component arms fail, and do
not call it a paper-faithful CTMC reproduction because DRM retains revision
and a stochastic position action.

A second direction is **RL for inference allocation**. Treat the number of
cells committed at a boundary, or a learned confidence threshold, as an action
and optimize `exact_reward - lambda * denoising_compute`. This tests whether
the model can learn to spend more denoising steps on difficult ARC items and
commit many cells on easy ones. It parallels the jointly trained sampler and
adaptive inference threshold in
[DiFFPO](https://arxiv.org/abs/2510.02212). It should be evaluated as an
accuracy-versus-NFE frontier, not only at a single compute budget, and kept
separate from the existing supervised halt head.

An even cleaner first version is suggested by
[Learning Unmasking Policies for Diffusion Language Models](https://arxiv.org/abs/2512.09106):
freeze the denoiser completely and train only a lightweight spatial remasking
policy. The paper treats the dLLM as the environment, feeds token confidence,
mask state, and diffusion time to a one-block transformer, holds token sampling
greedy so within-group variation comes only from the scheduler, and optimizes a
multiplicative correctness/latency reward with GRPO. Its released primary
configuration uses group eight, two policy updates per rollout batch, a
one-block hidden-128/two-head policy, `3e-5` cosine learning rate with 100-step
warmup, and PPO clip width `0.5`. The underlying model never changes.

The [released LLaDA full-diffusion configuration](https://github.com/apple/ml-rl-dllm/blob/main/configs/experiment_configs/llada_8b_instruct_dit_confidence_BL256_mixture.yaml)
additionally uses AdamW
betas `(0.9, 0.99)`, weight decay `0.1`, gradient clipping at `0.2`, no KL
term, and no entropy bonus. The revised DRM launcher now matches those
optimizer settings. The release initializes its variable-cardinality policy
near logit `-2`; a constant score shift cancels exactly in DRM's fixed-quota
Plackett--Luce distribution, so the DRM head remains zero-output initialized
to preserve an exact random-remasking baseline rather than copying a
semantically inert bias.

For DRM, use per-cell features consisting of top-token confidence, entropy,
current mask bit, normalized recurrent/diffusion time, and row/column position;
condition a small spatial transformer or 3x3 convolutional policy on a pooled
task vector, and output logits only over currently eligible cells plus a
bounded keep-count action. The first causal pilot must freeze the complete
post-TTT DRM, decode token proposals greedily, and compare three schedulers on
identical AIRV seeds: random, existing confidence order, and the learned head.
Train on disjoint ARC-generalization tasks and evaluate ARC-1.5/ARC-2 without
using their query labels. Report pass@1/2 and the entire exact-accuracy versus
NFE frontier at matched AIRV candidate counts. Because DRM can revoke earlier
cells whereas the paper studies monotonic unmasking, retain DRM's normal
remasking transition and label the experiment a learned **revocable scheduler**,
not a paper-faithful unmasking policy. Promote only if the head improves exact
accuracy at equal NFE or reduces NFE at equal exact accuracy on both datasets;
candidate-score gains alone are insufficient. This head-only test should
precede joint solver/scheduler RL once the current outcome-RL table is complete.

[DCoLT](https://arxiv.org/abs/2505.10446) reinforces that eventual second
stage but does not justify another immediate arm. It treats the reverse chain
as the reasoning trajectory and, for masked LLaDA, couples outcome RL with a
Plackett--Luce Unmasking Policy Module while updating the underlying model.
DRM has already separated the two causal ingredients: mask-aware token/position
policy gradients update the solver, while the revocable/latent-UPM experiments
freeze the solver and learn generation order. Only if a frozen scheduler clears
its matched exact/NFE gate should we combine them, using distinct token and
scheduler ratios/clips and retaining both frozen-solver and solver-only
controls. Calling a joint arm `DCoLT` before that factorial would obscure
whether any gain came from better token values or better order.

The paper's primary action distribution is an independent Bernoulli decision
for every still-masked position, which allows the number of newly unmasked
tokens to vary. Its Appendix E also studies dynamic Plackett--Luce sampling
and reports comparable performance. DRM's deployed diffusion schedule already
fixes the number of cells retained/remasked at each boundary, so changing to
Bernoulli actions would confound learned ordering with a new compute schedule.
The implemented ordered eligible-cell prefix and exact marginalized
Plackett--Luce likelihood are therefore the appropriate fixed-quota analogue;
they should not be described as reproducing the paper's primary Bernoulli
policy.

#### dUltra adaptive-cardinality planning is conditional on the decoder screen

[dUltra](https://arxiv.org/abs/2512.21446) sharpens the missing variable-
cardinality question. At every boundary, its one-block planner emits one
Bernoulli unmask probability per masked token, so both position identity and
the number of committed tokens are learned. The base model supplies the token
distribution. The complete transition likelihood includes selected-token
probabilities plus the selected and unselected Bernoulli decisions. The
planner is first supervised to imitate a confidence decoder, then the planner
and denoiser are updated on-policy with group-relative correctness, teacher
log-likelihood, and negative denoising-step reward. The paper uses group 12,
one update per rollout, center-only advantages, and sets every negative
advantage to zero because ordinary negative updates collapsed its planner
toward committing no tokens.

This is not a reason to replace DRM's fixed-quota scheduler blindly. dUltra's
primary goal is speed; ARC's current question is exact accuracy and top-K
coverage, and an autoregressive teacher has no reliable ARC transformation
semantics. The distinct useful hypothesis is narrower: easy cells or puzzles
may safely commit many cells, while hard ones should spend more boundaries.
The running tau/BACD/entropy screen is the required training-free precursor
because it already tests whether adaptive cardinality supplies any signal.

The exact policy primitive is now implemented as
`nonempty_bernoulli_scheduler_log_prob` and
`sample_nonempty_bernoulli_scheduler_actions`. It uses the independent product
Bernoulli distribution conditioned on selecting at least one eligible cell.
The conditioning prevents an inference loop from stalling, and its analytic
normalizer remains in the policy likelihood, unlike a forced one-cell fallback
that would silently bias the gradient. Sampling draws the first selected cell
from its exact conditional distribution and draws all later cells
independently, avoiding rejection loops even if every planner logit collapses
near minus infinity. Five direct test cases prove normalization over every
nonempty subset, action/log-probability agreement, eligibility, finite
collapsed-logit behavior, gradient flow, and invalid-action rejection. A
200,000-draw deterministic audit matched enumerated probabilities within
`0.0021` maximum absolute error. This is a tested primitive, not a trained
head or accuracy result.

Only if a variable-cardinality tau or entropy arm shows an exact or defensible
accuracy-versus-NFE advantage on both source and conjoint checkpoints should
the next scheduler experiment use this action space. Its causal sequence is:

1. freeze the DRM and imitate the winning label-free confidence/tau/entropy
   policy on dynamically augmented support states;
2. compare that distillation-only Bernoulli head with the heuristic and the
   existing fixed-quota Plackett--Luce head;
3. run head-only support RL with group-centered, non-standardized advantages,
   zeroing negative advantages exactly as dUltra does, and a prespecified NFE
   penalty;
4. evaluate the complete pass@1/pass@2 versus NFE frontier at identical AIRV
   candidate count; and
5. consider joint denoiser/planner RL only after head-only RL wins, retaining
   solver-only and scheduler-only controls.

The ARC variant should use the high-step frozen DRM distribution, not an
autoregressive language teacher, if a distillation reward is later needed.
Until the current decoder screen clears its exact-first gate, no dUltra-
labelled GPU arm is queued.

#### A2D2 suggests commitment quality, not literal insertion, for DRM

[A2D2](https://arxiv.org/abs/2606.13565) jointly fine-tunes the insertion and
unmasking rates of an any-length discrete diffusion model and learns two
quality predictors.  Its unmasking-quality target is the probability that an
already revealed token was correct when proposed from its masked state; its
insertion-quality target is the probability that a newly inserted mask can be
decoded into a true missing token.  The corresponding predictors are trained
with binary cross-entropy on clean examples.  At inference, low-quality
reveals are remasked and low-quality insertions are removed.  The full AJD
optimizer is an off-policy, reward-tilted path-measure objective: replayed
trajectories receive a Radon--Nikodym importance weight, and policy updates
alternate with quality-head updates rather than fitting both simultaneously.

A literal insertion policy is the wrong abstraction for the present DRM.  ARC
outputs already occupy a fixed 30x30 canvas whose variable height and width
are expressed by boundary/EOS tokens and padding.  Adding sequence insertion
would change the representation, diffusion process, and model-call budget at
once.  The paper instead motivates a narrower **commitment-quality**
experiment:

1. freeze the post-TTT DRM and attach a zero-effect spatial head that predicts,
   for every currently committed cell, whether its sampled color would match
   the support target if that cell were remasked and proposed again;
2. add separate row-boundary and column-boundary quality outputs, trained from
   dynamically augmented support grids, so output extent is an explicit
   inference action rather than only a side loss;
3. train the head on support states only, first with supervised BCE and then,
   only if needed, with group-relative exact reward while the denoiser remains
   frozen;
4. at inference, preserve the existing 16-call budget and fixed canvas, but
   remask the lowest-quality committed cells and permit a boundary revision
   only when its learned quality is below the prespecified threshold; and
5. compare random remasking, top-token confidence, the existing frozen
   revocable scheduler, and commitment quality at identical AIRV count and
   NFE.  Report exact pass@1/2/32, per-view shape accuracy, ranked top-two shape
   coverage, valid-cell accuracy, and the number of boundary revisions.

The first causal comparison must be **head-only**.  Existing local evidence
already showed that a broad height/width/structure auxiliary could learn its
labels but produced slice-dependent generator gradients: it improved top-two
coverage on one 24-task slice and failed to reproduce on the disjoint slice.
A frozen-denoiser quality head tests whether those features are useful for
decoding without perturbing the solver.  It also keeps the experiment distinct
from dUltra: dUltra learns variable cardinality, whereas this arm retains
DRM's scheduled quota and learns which existing commitments and boundaries to
revoke.

Do not queue this ahead of the current fixed-conjoint full evaluation,
strict-identity audit, conjoint-by-RL factorial, or the already implemented
revocable/latent-UPM scheduler controls.  Promote it only if the complete
decoder screen still shows a shape/exact bottleneck and the head improves
exact accuracy or matched-NFE shape coverage on both ARC-1.5 hard100 and
ARC-2 full120.  A lower BCE, higher support quality, or cell-only gain is not a
promotion result.  This is a paper-grounded protocol, not an implemented or
completed experiment.

#### DRAKES is a later pathwise-gradient control, not exact-verifier RL

[DRAKES](https://arxiv.org/abs/2410.13643) replaces categorical CTMC samples
with Gumbel--Softmax relaxations so a differentiable reward can backpropagate
through the sampled denoising path.  It maximizes reward while penalizing the
path-space KL to the pretrained generator.  The reported implementation uses
straight-through hard samples, a base Gumbel temperature of `0.5`, and
truncated backpropagation; the paper explicitly finds an intermediate
truncation depth better than either shorter or longer credit in its protein
experiment.

This does not directly solve DRM's exact-reward problem.  ARC exact match is
nondifferentiable, the current DRM consumes integer token IDs, and its
Plackett--Luce revocation decisions are discrete.  A soft path that changes all
three at once would optimize a different decoder and make any comparison with
the existing trajectory-policy gradient uninterpretable.  The first bounded
DRM adaptation, if needed, should therefore:

- hold the random remasking order and per-boundary keep counts fixed;
- use hard straight-through Gumbel token samples in the forward pass and a
  probability-weighted token embedding only in the backward path;
- backpropagate through only the final `4` or `8` of the existing `16`
  recurrent boundaries, with `4` preregistered as the low-memory pilot;
- optimize differentiable support valid-cell probability plus a separately
  reported soft exact surrogate, never call that surrogate the ARC exact
  reward;
- retain an exact frozen-reference categorical KL and the ordinary support SFT
  anchor; and
- evaluate only with the unchanged hard DRM sampler on disjoint support tasks
  and then full ARC AIRV, comparing matched model calls against REINFORCE.

The useful question is whether a lower-variance biased pathwise gradient can
improve the hard decoder more efficiently than score-function credit.  Promote
only if hard-path pass@1/pass@2 improves without reducing pass@32 or candidate
diversity.  Do not queue this while the generalized-GRPO factorial and existing
trajectory-credit arms are pending; their result is the evidence needed to
justify the extra soft-input implementation.  No DRAKES-style DRM code or
accuracy result exists yet.

### FACTOR-style conservation between boundary and cell credit

[FACTOR](https://arxiv.org/abs/2608.07118) separates temporal credit from
within-action token allocation.  Its load-bearing constraint is not merely a
new token score: the within-action multipliers are nonnegative and mean one,
and the loss averages tokens within each action.  Therefore a teacher may
change *where* an action's credit lands without changing *how much* credit or
its sign.  This directly matches DRM's hierarchy if a denoising boundary is
treated as the action and selected grid cells are its tokens.

`models.drm_rl.credit_conserving_boundary_cell_coefficients` now implements
that interface independently of any particular credit estimator.  It accepts
a stopped `[batch,boundary]` credit, stopped per-cell allocation scores, and a
valid-action mask.  A temperature softmax is mixed with the exact uniform
control, rescaled to mean one within every nonempty boundary, and multiplied
by the boundary credit.  Nonzero credit on an empty boundary fails closed;
invalid/padded cells receive zero; returned coefficients are detached; and
telemetry reports conservation error, sign flips, allocation ESS/entropy, and
active-boundary fraction.  Three focused tests prove exact mean recovery under
unequal cell counts, no sign reversal under concentrated scores, the uniform
control, detached gradients, padding, and invalid-input rejection.  The full
DRM-RL tensor suite passes `285/285`.

Do not queue a factorial from this estimator alone.  The temporal input should
come from whichever of continuous-time reward-to-go or the path critic first
shows nondegenerate, useful boundary credit; the allocation score should come
from a DelTA or support-trained hindsight signal only after its zero-update
gate passes.  The first combined diagnostic must verify conservation below
`1e-6`, zero sign flips, allocation ESS above `0.25`, and improved
credit-coefficient rank without opening query labels.  Only then compare
uniform within-boundary allocation against conserved selective allocation at
fixed rollouts, replay boundaries, and optimizer updates.

SCPO was reviewed but is not added to this path.  Its authors report no clear
improvement on symbolic mathematics/code with a generic semantic matcher and
identify exact-domain matching as a limitation.  ARC already has exact grid
and support-derived signals, so fuzzy cross-encoder sibling similarity would
add ambiguity rather than address the observed all-wrong-group bottleneck.

### Clip-aware ESS matching is the principled adaptive Holder follow-up

[PMPO](https://arxiv.org/abs/2601.22521) supplies a more direct adaptive
geometry rule than the already implemented APMPO reward-feedback schedule.
For each trajectory it measures the fraction of raw action log-ratios outside
an independent reliability threshold `epsilon_ess`, maps that fraction to a
normalized target effective sample size, and solves a separate power exponent
`p` by ten vectorized bisection iterations. The paper constrains
`p in [0.01, 0.99]`: stable trajectories move toward arithmetic aggregation,
while saturated trajectories move toward the geometric limit. It then applies
advantage-sign-aware one-sided log clipping to each action before taking the
length-normalized power mean. This differs from static HolderPO, which uses one
scheduled exponent and sequence-level clipping, and from this repository's
APMPO, which chooses a batch exponent from mean decoded-exact reward.

The implementation is `pmpo_clip_aware_ess_surrogate` in `models/drm_rl.py`.
The trainer opt-in is `--pmpo-ess-clip-threshold`; paper defaults are
`epsilon_ess=0.1`, action log clip `c=0.4`, exponent bounds `0.01/0.99`, and
ten bisection steps. Exponent selection is detached, but the sign-corrected
clipping and final power mean remain gradient bearing. Dedicated tests cover
both exponent boundaries, the positive/negative-advantage clipping directions,
finite nonzero gradients, invalid inputs, trainer replay, CLI metadata, and a
fail-closed checkpoint-activity audit. Inactive zero-advantage rows are also
excluded from the active exponent/clipping telemetry. The affected local RL
slice passes `484` tests; the isolated GH200 checkout passes its `32` focused
tests.

The formal matched arm starts from the same ordinary post-TTT width-2,048
source as HolderPO and holds 50 rollout batches, four policy epochs, AdamW
`1e-6`, group size four, two complete dynamic online views, and the corrected
ARC-1.5 hard100 plus ARC-2 full120 cohort fixed. Before training it probes
prompt batches `{4,8,12}` on the real two-inner-epoch PMPO path and selects
maximum measured rollout rows/second subject to eight GiB of GH200 memory
headroom when available. It then runs five batches with all four formal replay
epochs and requires at least one active batch with mean exponent strictly
inside `(0.02, 0.98)`. A boundary-degenerate paper-default treatment writes a
terminal diagnostic and skips formal training rather than consuming the GPU
as a mislabeled fixed-geometry arm. Every accepted arm receives AIRV-32;
AIRV-128 requires either
better pass@2 without losing geometric pass@32, or more oracle coverage while
retaining static Holder pass@2. Persistent session
`drm_w2048_pmpo_after_two_stage_20260811` waits for the two-stage Holder
terminal. ODD was re-serialized behind `PMPO_TERMINAL`, so neither job can
race for the GPU. No PMPO accuracy result exists yet.

PMPO evaluation reuse is now fail-closed. Any existing AIRV metric must record
the exact PMPO step-50 checkpoint and step, finite full-suite pass metrics, and
exactly 220 tasks/272 queries before it can be reused or enter the label-aware
gate; an invalid file stops rather than being overwritten. The revised
objective/launcher slice passes `22/22` locally and in the isolated checkout,
and the persistent PMPO waiter was restarted from that verified copy.

PMPO is storage-bounded as well. Its real-model batch selection is now bound
to the source checkpoint SHA and training dataset; after validation, the three
step-1 probe checkpoints are removed while their telemetry and selection JSON
remain. The step-5 adaptive smoke checkpoint is likewise removed after its
interior-exponent diagnostic is fixed. The formal step-50 endpoint, activity
audit, training metrics, and AIRV artifacts are retained. The updated slice
passes `22/22` locally and `21/21` in the isolated checkout (which does not
contain the repository-wide launcher-assignment test), and the idle waiter was
restarted from that copy.

The estimator also supports the paper appendix's extended upper bounds through
`p_max <= 4`, but the queued paper-default arm remains capped at `0.99`.
Active lower/upper-bound fractions are logged explicitly. This matters because
DRM's strongest completed Holder checkpoint uses static `p=2`, whereas the
paper found degradation above one on language reasoning. Do not queue an
extended arm speculatively. A matched `p_max=2` follow-up is licensed only if
the default arm spends at least half of its active late-training rows at the
upper bound and retains geometric pass@2 and pass@32 at AIRV-32. This turns the
cross-domain disagreement into a measured conditional ablation.

The two-stage Holder handoff now has an explicit static-replication terminal
prerequisite instead of depending on an inherited `DRM_WAIT_MARKER` override.
Only after that marker exists does it run the SHA/coverage/training audit and
wait for CUDA. Its AIRV reuse gate now binds the exact step-50 checkpoint,
finite full-suite metrics, and 220-task/272-query diagnostics. The disposable
two-step CUDA-smoke checkpoint is removed after validation; the formal endpoint
is retained. The relevant local slice passes `11/11`, and the isolated
checkout passes `5/5` with the cross-checkout PMPO/ODD dependency test
deselected because those launchers are intentionally absent. The waiter is
alive on the explicit replication marker.

### MDP-GRPO contributes a useful sampler, but not binary all-wrong credit

[MDP-GRPO](https://arxiv.org/abs/2606.06058) explicitly targets homogeneous
low-dispersion rollout groups. Its relevant components are multi-temperature
sampling, a difficulty-scaled dual-anchor advantage, prospect shaping, and an
asymmetric KL control. The paper's example temperature group is
`[0.1, 0.4, 0.7, 1.0]`; heterogeneous sampling is directly applicable to DRM
because it may put conservative and exploratory completions for the same ARC
support prompt into one group.

The dual-anchor argument does **not** repair DRM's binary exact all-wrong case
by itself. For binary exact reward, the paper's normalized anchor
`delta_i = 2 sqrt(C(x)) (r_i - 0.5)` is the same negative constant for every
trajectory in an all-wrong group. A constant action-independent advantage has
zero expected score-function gradient because
`E_pi[grad log pi(a)] = 0`; without centering it merely adds finite-sample
variance, or bias when clipping/off-policy sampling breaks the identity. It
becomes informative only when `r_i` contains candidate-varying verifier
structure, such as DRM's padding-safe cell, dimension, and validity reward.
Consequently, no binary-dual-anchor training arm is authorized from this
paper audit.

The narrower sampler question is now implemented as a frozen support-only
frontier in `scripts/analyze_drm_rollout_temperature_frontier.py`. It preserves
prompt-major groups while composing separately sampled temperature strata and
compares the homogeneous `token=0.9, position=0.5` control with three
eight-rollout schedules:

1. paper schedule `token=[0.1,0.4,0.7,1.0]`;
2. centered schedule `token=[0.3,0.6,0.9,1.2]`;
3. high-tail schedule `token=[0.6,0.9,1.2,1.5]`.

Position temperature remains `0.5`, and each token temperature receives two
rollouts per prompt. The screen uses 94 held-out official support
reconstructions split equally across ARC-1.5 hard100 and ARC-2 full120, at most
three prompts per task, dynamic complete online augmentation, common prompt
content, no query labels, and zero model updates. Selection prioritizes exact-
mixed groups, exact-oracle groups, and shaped-reward dispersion while rejecting
any schedule that loses more than two trajectory-exact points or half a cell-
accuracy point. Only a positive screen can justify a later matched RL arm with
explicit behavior-policy correction; the temperature mixture must not be
silently treated as an on-policy homogeneous sampler.

The persistent GPU order is corrected to `HolderPO matched AIRV-128 -> final
conjoint AIRV-128 -> two-stage HolderPO -> ODD -> MDP multi-temperature ->
parameter-noise -> PSN`. Previously ODD and
parameter-noise both waited on the HolderPO marker and could have raced for the
same GH200. The new launcher
`scripts/run_gh200_w2048_mdp_multitemperature_frontier.sh` and its downstream
dependency are covered by a combined `25/25` ODD/MDP launcher, sampler, and
frontier test slice locally and in the isolated GH200 checkout. Both terminal
gates reject stale summaries with the wrong checkpoint, data, prompt
fingerprint, group/trajectory counts, or non-finite metrics. The two idle
waiters were restarted from that verified copy without touching the active
AIRV evaluator. No sampler result exists yet.

### Width-1280 step-1.6M bounded dev50 post-training search

The protected width-1280 pretraining lineage now has a tested automatic
handoff rather than an assumed fixed TTT recipe. The launcher
`scripts/run_gh200_w1280_step1600k_fullsuite_sweep.sh` waits for the optimizer-
bearing step-1.6M checkpoint and preserves its snapshotted `rm.py` and
`losses.py` byte-for-byte. Current orchestration supplies only a historical
non-elastic import fallback; it does not replace the checkpointed model.

The source lineage must be labeled by its realized, not nominal, training
mixture. Its config requests `[0.80,0.15,0.05]` with the historical `family`
sampling unit. The NVARC-v2, ARC-Mega, and ARC-Gen-v2 pools have mean puzzle
sizes of approximately `5.533/4.827/4.239`, so batch 128 allocates
`106/17/5` examples: `82.8125%/13.28125%/3.90625%`. Because pretraining was
already 93% complete when this was audited, it continues unchanged rather
than receiving an abrupt late distribution correction. The downstream
protocol now pins all three pool names and metadata hashes, asserts the source
weights/unit/batch and exact `106/17/5` quota, and records requested weights
separately from realized example fractions. A later clean pretraining lineage
now inherits `data_sampling_weight_unit=example` from the width-1280 long-run
config and therefore realizes batch-128 quota `103/19/6`; the active
historical lineage remains explicitly `106/17/5`.

The launcher's historical filename still contains `fullsuite`, but the staged
protocol now uses ARC-1.5 hard20 plus ARC-AGI-2 holdout30: 50 tasks and 70
query outputs. TTT reads only the identity support records and draws fresh
complete online dihedral, color, and translation augmentations. It first measures width-1280
TTT batches `{32,48,64,80,96,112,128}` and accepts only points below 86 GiB
reserved memory, then runs a compute-matched inference screen. Batch 32 and
the throughput winner are compared at 100,000 support examples. The selected
batch receives Adam-atan2 learning rates `{3e-5,6e-5,1e-4}`, AdamW
`{3e-5,1e-4,3e-4}`, and Muon hidden rates `{0.0015,0.0020,0.0025}`. Muon is
screened at 1,000 updates because prior width-1280 evidence showed fast
overfit; it is not forced through the longer Adam exposure.

The winning recipe is rerun once to 25,000 updates while dropping EMA
checkpoints at `{10,100,500,1000,2000,5000,10000,25000}`. This avoids the
invalid sequential practice of retraining separate 5k, 10k, and 25k arms.
The selected checkpoint and untouched source then receive bounded AIRV-8 and
AIRV-32 on the same dev50 cohort. Selection uses dev50 exact labels and is
therefore explicitly a label-informed research estimate, not an untouched
benchmark. Full ARC-1.5 hard100 plus ARC-2 full120 and AIRV-64/128 require a
separately named final or historical-comparison launcher.

The handoff now runs the actual augmentation, online complete-task LOO, and
train/query separation regression slices before acquiring CUDA. Its immutable
protocol record hashes `puzzle_dataset.py` and the separation audit, requires
174 support rows and 70 query rows, and records task-shared D4/color versus
pair-aligned input/output translation. Local and isolated remote focused
checks pass `23/23`; the complete local DRM suite passes `1832/1832`.
Persistent session `drm_w1280_step1600k_dev50_online_loo_20260811` is alive on
the width-1280 GH200 and waits behind pretraining without acquiring GPU memory.
No step-1.6M post-training accuracy result exists yet.

### Hard-group replay is a conditional sample-efficiency experiment

[ReRULE](https://arxiv.org/abs/2606.15333) is not a diffusion paper, but its
off-policy mechanism is relevant to the current decoded-exact stream. It saves
low-reward hard groups from early GRPO and later replays them with importance
correction instead of repeatedly spending rollout compute on already-solved
prompts. Through update 107, the evaluator-decoded DRM run has about `84.11%`
all-wrong exact groups and only `12.97%` mixed-exact groups. That is enough to
motivate measurement, but not enough to launch another arm before held-out
scores and the correctness-head gate report.

The paper's mechanism is specifically hybrid rather than a replacement for
on-policy GRPO: after both a warm-up-step and minimum-buffer-size gate, every
ordinary on-policy update receives an additional off-policy update sampled
from groups whose mean reward was below a threshold. Stored behavior-policy
trajectories are weighted by a clipped, normalized current/behavior
likelihood ratio. Its benchmark settings use task-specific gates and buffers,
so their numerical thresholds are not transferable to ARC; the reusable part
is the gated hybrid protocol and its matched-compute requirement.

There is an important DRM-specific obstacle: an all-wrong group has zero
within-group advantage under binary decoded-exact GRPO. Replaying such a group
with its original binary advantages is therefore still a zero-gradient
operation. A DRM replay buffer must store *near-miss* groups selected by a
predeclared padding-safe continuous verifier and replay their centered
continuous advantages, while logging decoded exact separately. Exact-mixed
groups can retain binary advantages. This makes the proposal a hard-state
sample-efficiency test, not a claim that replay alone creates supervision.

A defensible DRM adaptation would retain complete support-only boundary
records plus their behavior token and position action scores. It would
prioritize **near-miss all-wrong groups** by high decoded shape/cell reward,
not indiscriminately replay the lowest-reward noise. Current-policy replay
would use the exact token and remasking likelihood ratios already available to
HolderPO, with tight clipping and a maximum record age. The matched control
must spend the same additional backward passes on fresh current-batch records;
otherwise any benefit is confounded with extra optimizer compute.

The smallest screen should use a `25`-update on-policy warm-up, a buffer capped
at `256` complete groups, one replay group for every three fresh groups, a
maximum record age of `75` optimizer updates, and symmetric log-ratio clipping
at `0.2`. Compare: (A) the current decoded-exact recipe, (B) the same number of
extra backward passes on fresh current-batch near misses, and (C) clipped
near-miss replay. Freeze the selection rule before training: decoded dimension
match plus high valid-cell accuracy, rejecting records with excessive
outside-rectangle emissions. These are pilot settings to measure whether the
buffer remains on-support and whether its importance effective sample size is
usable; they are not yet a formal accuracy sweep.

Do not queue this yet. Promote a small replay-buffer screen only if the current
decoded-exact arm preserves useful oracle coverage but fails to move pass@2,
and the path critic can rank held-out correctness better than label-free
confidence. Those conditions would jointly indicate that useful hard states
exist, can be recognized, and are being discarded too quickly. If the exact
arm already improves pass@2, a second-seed replication has higher priority; if
the head gate fails, fixed-state DiSPO/PAPO remains safer than learned replay
selection.

### Holder aggregation is meaningful only with repeated rollout replay

[Holder Policy Optimisation](https://arxiv.org/abs/2605.12058) replaces the
fixed token-importance-ratio aggregation in GRPO/GSPO with a power mean. For
per-action ratios `r_j` it uses
`rho_p = (mean_j r_j**p)**(1/p)`, with the geometric-mean limit at `p=0`, and
then applies sequence-level PPO clipping. Positive `p` concentrates gradient
weight on actions whose probability has risen most; negative `p` contracts
that concentration. The paper's main schedule decreases `p` linearly from
`+2` to `-2` over training.

This is potentially relevant to DRM's candidate-promotion problem, but it has
an exact applicability constraint. The current selected generalized-GRPO
recipe uses one policy epoch per freshly sampled rollout. At that update the
current and behavior policies are identical, every selected-cell importance
ratio is exactly one, and every Holder exponent gives the same uniform
per-cell gradient weights. Adding `p` to that recipe would therefore be a
mathematical no-op. DRM's existing multi-epoch replay path is the first place
where the ratios can separate; its current length-normalized trajectory ratio
is the `p=0` geometric-mean case.

The first valid DRM experiment is consequently a matched **multi-epoch cell
HolderPO** screen, not another one-epoch GRPO arm:

- retain selected-cell behavior log probabilities for every replay boundary;
- compute the power mean in log space and apply the same asymmetric
  sequence-level clipping already used by multi-epoch GSPO;
- compare `p=0` against static `p=+2` and a linear `+2 -> -2` schedule with
  identical prompts, rollouts, policy epochs, optimizer updates, SFT anchor,
  source checkpoint, and seeds;
- use a source fixed before training. The high-pass@max source is informative
  for the label-informed rank-promotion diagnostic, but any deployable claim
  must repeat from the query-label-free annealed-conjoint source;
- log per-cell log-ratio standard deviation, Holder weight entropy/effective
  sample size, maximum weight, clipped-trajectory fraction, and gradient norm;
  fail the arm if ratio dispersion remains zero after the first policy epoch;
- evaluate the fixed full ARC-1.5 hard100 plus ARC-2 full120 suite at AIRV-32,
  and open AIRV-128 only for a prespecified pass@2, ARC-2 coverage, or oracle-
  coverage gain.

The opt-in implementation is now complete. `holder_clipped_surrogate` computes
the power mean in float32 log space, and `--holder-p-start/--holder-p-end`
enable only non-tree, multi-epoch, boundary-mean REINFORCE replay. Rollout
collection retains the behavior policy's selected-cell scores only when this
mode is enabled. W&B and JSONL telemetry include the scheduled exponent,
cell-log-ratio dispersion, aggregation-weight entropy, effective sample-size
fraction, maximum weight, sequence ratio, clipping, and gradient norm. Unit
tests prove exact `p=0` equivalence to geometric-mean GSPO, arithmetic-mean
ratios at `p=1`, positive-`p` gradient concentration, exponent invariance when
all ratios are one, behavior-context retention, and a real replay backward.

The executable is `scripts/run_gh200_w2048_holderpo_rl.sh`. Its three arms use
50 rollout batches, four policy epochs, and therefore 200 optimizer updates
each: `geometric_p0`, `static_p2`, and `linear_p2_m2`. All use AdamW at `1e-6`,
prompt batch eight, group four, two dynamic complete augmentation views, four
replay boundaries, SFT coefficient `0.25`, and entropy coefficient `0.001`.
The source is the completed post-TTT checkpoint with `48/272` AIRV-32 oracle
queries; this is explicitly a label-informed mechanistic rank-promotion
diagnostic, not a deployable source selection. Every arm receives fixed full
ARC-1.5 hard100 plus ARC-2 full120 AIRV-32 evaluation. A treatment advances to
AIRV-128 only for a prespecified combined/ARC-2 pass@2, ARC-2 pass@32, or oracle
coverage gain over the `p=0` control.

The activity audit distinguishes 50 metric records from 200 optimizer updates,
requires a changed checkpoint and nonzero post-update cell-ratio dispersion,
and rejects Holder metadata with only one policy epoch. The complete local
slice passes `415` tests; the isolated remote checkout
`repo_w2048_holderpo_20260810` passes its `18` scoped tests with byte-identical
model, trainer, audit, and launcher hashes.

The live preflight also passes the explicit TTT/evaluation cohort audit. TTT
and RL use all `758` support rows from ARC-1.5 hard100 (`100` tasks, `400`
support pairs) plus ARC-2 full120 (`120` tasks, `358` support pairs), and the
AIRV-32/AIRV-128 suites contain the same tasks with `272` query outputs. All
three manifests share cohort fingerprint
`328959685087a598b3576ff97a623a40e0128743ba1ae07fbb164f960ea29140`;
only augmentation count differs. This is not the invalid holdout30-TTT versus
full-suite-evaluation pattern found in earlier local artifacts.

The recovered live session is now `holderpo_serial_after_decoded_path`. All
three arms completed 50 rollout batches/200 updates. Initial matched telemetry
proves the treatment is active: geometric `p=0` keeps action-weight ESS
fraction exactly `1.0` and maximum weight `0.003180`; static `p=+2` reaches ESS
`0.520427` and maximum weight `0.073183` at update batch two while the first
seeded rollout reward is identical (`1.609492`). This is the predicted
positive-p concentration.

The first full-suite AIRV-32 result is now complete for the geometric `p=0`
control. Combined pass@1/2/5/10/32 is
`17.42/18.33/18.56/19.70/20.38%`; ARC-1.5 hard100 is
`33/35/35/35/36%`; and ARC-2 full120 is
`4.44/4.44/4.86/6.94/7.36%`. Under the identical seed and candidate budget,
the untouched post-TTT source scored combined
`15.83/16.29/18.11/18.79/20.38%`, so 50 Holder replay batches at `p=0`
improved pass@1 by `+1.59` points and pass@2 by `+2.05` points without changing
pass@32 coverage. Query-level comparison gives four pass@1 gains versus one
loss and five pass@2 gains versus one loss; at pass@32, four gains and four
losses exactly cancel. This is useful evidence for the repeated-replay update,
but it is not by itself evidence that positive-power Holder aggregation helps.

Static `p=+2` has now also completed AIRV-32. Its combined
pass@1/2/5/10/32 is `15.83/17.88/20.38/20.83/21.29%`; ARC-1.5 hard100 is
`30/34/38/38/38%`, and ARC-2 full120 is
`4.03/4.44/5.69/6.53/7.36%`. Against the untouched source, static `p=+2`
has one pass@1 gain and one loss, four pass@2 gains and no losses, and five
pass@32 gains versus three losses. Against geometric `p=0`, it gives up three
net pass@1 successes, ties net pass@2 after three gains and three losses, and
adds two net pass@32 successes. Thus positive power currently looks like a
coverage-shifting rather than rank-promoting intervention: it beats the source
at top-2 and maximum coverage, but geometric remains the better top-1/top-2
arm.

The final linear `p=+2 -> -2` arm has completed AIRV-32. Its combined
pass@1/2/5/10/32 is `16.06/17.65/19.02/19.24/20.38%`; ARC-1.5 hard100 is
`31/34/36/36/37%`, and ARC-2 full120 is
`3.61/4.03/4.86/5.28/6.53%`. It is below geometric `p=0` at every reported
combined cutoff and below static `p=+2` from pass@2 onward. A clock-driven
linear sweep through positive and negative powers therefore has no supporting
evidence here; it neither preserves geometric's early ranking nor obtains
static positive power's extra deep coverage.

The result suggests a cleaner follow-up than another linear exponent sweep:
**discover with positive power, then consolidate geometrically**. Static
`p=+2` found two additional oracle-covered queries relative to `p=0`, whereas
geometric aggregation ranked the shared pool better. The failed linear arm
crossed through negative powers, so its second half emphasized low-ratio cells
rather than testing geometric consolidation. `train_drm_rl.py` now supports an
opt-in `--holder-p-schedule two_stage` with a prespecified
`--holder-p-switch-fraction`; the first direct arm should use `p=+2` for the
first 25 of 50 rollout batches and `p=0` for the final 25, holding four replay
epochs and every other setting fixed. Unit tests pin the exact 25/26 switch,
the linear endpoint, CLI opt-in/defaults, and invalid switch rejection. The
matched launcher now runs exactly 25 discovery batches at `p=+2` followed by
25 consolidation batches at `p=0`, with the same four replay epochs, AdamW
`1e-6`, prompt batch eight, group four, two dynamic complete views, SFT
anchor, seeds, and full-suite evaluator as the original Holder screen. It
first runs a two-batch CUDA schedule smoke and AIRV-32; AIRV-128 opens only if
it improves geometric pass@2 without losing geometric pass@32, or increases
geometric oracle coverage while retaining static pass@2. Nineteen focused
Holder tests and 105 combined orchestration/regression tests pass locally;
the same 19 focused tests pass in the isolated GH200 checkout. Persistent
session `drm_w2048_holderpo_two_stage_after_conjoint_20260811` waits after the
remaining conjoint AIRV-128 cell and before ODD. No two-stage accuracy result
exists yet.

The completed training telemetry narrows the mechanism. Averaged over the 50
matched rollout batches, static versus geometric changes decoded exact only
`0.11031 versus 0.11063`, reward `1.28048 versus 1.27704`, cell accuracy
`0.84144 versus 0.84311`, and group reward standard deviation `0.20097 versus
0.20765`. It therefore did not obtain visibly better or more varied online
rollouts. Instead it changed replay geometry: mean Holder ESS fraction is
`0.8909 versus 1.0`, maximum action weight `0.01725 versus 0.00318`, and
gradient norm `2.4567 versus 1.7710`. Static concentration is strongest in the
first half and relaxes later: ESS rises `0.8646 -> 0.9173`, maximum weight
falls `0.02193 -> 0.01257`, and gradient norm falls `3.3653 -> 1.5481`.
Because the three arms share the data order and seed, these paired descriptive
differences support a credit-reweighting explanation for the AIRV gain rather
than an exploration explanation. They also make a geometric consolidation
tail more defensible than simply lengthening static `p=+2`.

The prespecified treatment gate selected static `p=+2` because it has the
largest AIRV-32 combined and ARC-1.5 pass@32 coverage and the largest oracle
query count (`50`, versus `48` for both geometric and linear). This is a
label-informed mechanistic selection, not a deployable model-selection result.
Its full 272-query AIRV-128 evaluation is complete. Combined
pass@1/2/5/10/128 is `18.8636/20.1515/21.9697/23.1061/24.9242%`;
ARC-1.5 hard100 is `34/35/38/38/40%`; ARC-2 full120 is
`6.2500/7.7778/8.6111/10.6944/12.3611%`; valid-cell and shape accuracy are
`78.6547/10.1196%`. Against the matched ordinary 50k control at AIRV-128,
static Holder changes combined pass@1/2/5/10/128 by
`+4.0909/+1.8182/+1.8182/+2.0455/+1.8181` points. It gains two ARC-1.5
pass@2 points and `+1.6667/+3.3333` ARC-2 points at pass@2/pass@128 while
losing `0.8004` valid-cell point. This is the strongest completed single-
checkpoint full-suite pass@2 result, but the static arm was selected using
AIRV-32 labels. The prespecified geometric AIRV-128 control is now complete,
so the comparison can isolate the incremental aggregation effect at the same
candidate budget.

A queue audit caught that the original launcher would have
evaluated only this selected treatment at AIRV-128. That is not a defensible
confirmation, because the AIRV-32 control cannot isolate a treatment effect at
the larger candidate budget. The launcher now requires a matched geometric
`p=0` AIRV-128 evaluation, writes `airv128_summary.json`, and emits the new
`HOLDERPO_MATCHED_AIRV128_COMPLETE` marker only after both rows validate. Both
rows now validate with exact 220-task/272-query coverage. Geometric `p=0`
scores combined pass@1/2/5/10/128 of
`17.0455/19.6970/20.8333/21.7424/24.9242%`; static `p=+2` changes those by
`+1.8182/+0.4545/+1.1364/+1.3636/0.0000` points. ARC-1.5 ties at
`35/40%` for pass@2/pass@128, and ARC-2 changes only
`6.9444 -> 7.7778%` at pass@2 while tying `12.3611%` at pass@128. Thus most
of the gain over ordinary continuation belongs to repeated geometric replay;
positive power contributes a smaller observed ranking shift without adding
oracle coverage, and the linear exponent schedule remains rejected.

The 100,000-sample paired task-cluster analysis makes the uncertainty explicit.
Static-minus-geometric bootstrap 95% intervals at pass@1/2/5/10/128 are
`[-0.2273,+4.0909]`, `[0,+1.3636]`, `[-0.2273,+2.9545]`,
`[0,+3.1818]`, and `[-1.8182,+1.8182]`; paired sign-flip p-values are
`0.1420/1.0000/0.2489/0.1888/1.0000`. Pass@2 consists of one gain and no
losses. Mean correct rank among the 60 covered queries improves `8.15 -> 6.60`,
but mean correct votes do not (`44.82 -> 44.40`). This is the reason the
independent-seed static replication precedes further positive-power tuning.

The live dependency audit found one older, legitimate conjoint-evaluation
resumer that would otherwise have raced ODD when HolderPO released CUDA. The
50k conjoint run still lacks the prespecified continued-input-auxiliary
AIRV-128 negative-control cell and therefore has not written
`CONJOINT_50K_FULL_EVAL_COMPLETE`, despite the three primary AIRV-128 rows
already being available. The corrected serial order is now static HolderPO
AIRV-128, matched geometric HolderPO AIRV-128, that final conjoint AIRV-128
cell plus terminal summary, two-stage HolderPO, ODD, MDP multi-temperature frontier,
parameter-noise frontier, and conditional PSN. The conjoint resumer waits on
the new matched-Holder marker, two-stage Holder waits on the conjoint terminal
marker, ODD waits on the two-stage terminal, the MDP sampler waits on ODD, and
parameter noise waits on the MDP terminal marker. This eliminates the older
conjoint/ODD race and ODD/parameter-noise race without discarding promised
full-suite evidence.

A CPU-only AIRV-32 candidate replay confirms that geometric and static Holder
policies are complementary, but not enough for a clean deployment win. Using
only each checkpoint's retained top two, the materialized label-blind
equal-source-vote ensemble scores combined pass@1/pass@2
`16.7424/18.5606%`, versus `17.4242/18.3333%` for geometric and
`15.8333/17.8788%` for static. Equal-source RRF60 raises pass@2 to
`18.7879%` but lowers pass@1 to `16.2879%`; the label-informed union ceiling
is `19.2424%` at pass@2. On the materialized vote rule, ARC-1.5 changes from
geometric's `33/35%` to `32/36%`, while ARC-2 changes from
`4.4444/4.4444%` to `4.0278/4.0278%`. Thus the policies do contribute
different exact grids, but doubling checkpoint/candidate compute buys only
`+0.2273` combined pass@2 and loses `0.6818` pass@1 under the directly
materializable fixed rule. This is useful mechanistic evidence, not a current
deployment recommendation. Artifacts are
`analysis/geometric_static_{top2,fullpool}_ensemble.json` and
`analysis/geometric_static_top2_{submission,materialization}.json` under the
HolderPO run root.

### Co-GRPO suggests learning the commit-count schedule, not only cell order

[Co-GRPO](https://arxiv.org/abs/2512.22288) treats the denoising model and its
inference schedule as cooperative policy components. This exposes a real gap
in the current DRM RL formulation: token sampling and the Plackett--Luce cell
order have policy likelihoods, but each boundary's cumulative `keep_count` is
still determined by a historical quadratic timestep schedule. A learned
position order cannot compensate fully if the policy commits too many or too
few cells at the wrong stage.

Before adding another gradient-bearing policy head, run a frozen causal
diagnostic. `DiscreteScheduler` now exposes the historical exponent `2.0` as
the checkpoint-compatible
`diffusion_inference_timestep_skew_exponent`. The support-only frontier in
`scripts/run_gh200_w2048_timestep_skew_frontier.sh` compares exponents
`0.5, 1, 2, 3, 4` on 94 held-out official support prompts, balanced 47/47
between ARC-1.5 hard100 and ARC-2 full120 with at most one prompt per task. It
uses common prompts/seeds, dynamic complete augmentations, exact/cell quality
guards, and an automatic 4/8/16 rollout-batch throughput screen. Query labels
are not opened for schedule selection. The selected exponent and historical
`2.0` control then receive matched full-suite AIRV-32; only an early-rank or
coverage improvement opens matched AIRV-128.

This is **Co-GRPO-inspired schedule screening**, not a reproduction of joint
schedule RL. If the frozen frontier shows a stable non-default winner, the
paper implies a more specific implementation than a categorical head. Its
joint action factorizes into model and schedule policies; the schedule is a
fixed-variance multivariate Gaussian whose learned mean controls remask ratio,
remask temperature, sampling temperature, and guidance. It alternates model
updates and schedule-only updates because simultaneous optimization lets the
tiny, high-leverage schedule network destabilize the much larger denoiser.
The paper's ablation also varies a fixed mask-ratio exponent before introducing
the learned policy, so the frozen DRM skew screen is the appropriate first
gate.

For DRM, a paper-closer follow-up should sample a continuous latent increment
multiplier from a fixed-variance Gaussian, map it monotonically into the valid
remaining-mask interval, and then deterministically round to `keep_count`.
Retain the pre-round latent action and its behavior log probability, detach
denoiser-derived confidence/entropy features during schedule updates, and
alternate schedule-only and model-only phases rather than summing three
high-variance ratios immediately. The existing token and Plackett--Luce
position actions remain conditioned on the sampled schedule. First expose only
commit count; add token/position temperature actions one at a time if the
ablation supports them. If no fixed exponent wins, a learned schedule head is
not justified. The local scheduler/frontier/RL slice passes `456` tests. An
isolated GH200 checkout at
`repo_w2048_schedule_frontier_20260811` passes the same 456-test broad slice
and its preflight-only launcher pass (16 tests); it is intentionally not queued
ahead of the active ODD -> parameter-noise -> PSN chain.

#### APMPO is a conditional adaptive arithmetic-to-geometric follow-up

[Adaptive Power-Mean Policy Optimization](https://arxiv.org/abs/2605.04066)
combines two feedback rules rather than using HolderPO's fixed training-clock
schedule. Its PMPO exponent is `p = exp(-gamma * mean_reward)`, with
`gamma=0.8` in the paper: low-reward batches remain near the arithmetic mean
(`p=1`), while improving reward moves smoothly toward the geometric limit
(`p=0`). Its Feedback-Adaptive Clipping (FAC) computes
`FSS = mean_reward / (reward_std + delta)` and maps that score through `tanh`
to widen only the upper PPO clip for stable, successful batches. The lower
clip remains fixed. The paper's ablations identify PMPO as the larger effect,
with the combined PMPO+FAC arm best, but those results are autoregressive RLVR
evidence rather than evidence for DRM.

This is not equivalent to changing `--holder-p-start/--holder-p-end`. APMPO
clips each token-level advantage-ratio magnitude before applying the power
mean and restores the advantage sign afterward. DRM HolderPO first aggregates
selected-cell ratios and then applies sequence-level clipping. They coincide
in useful special cases but are not generally the same estimator, especially
for negative advantages. A faithful implementation must therefore be a new
opt-in surrogate with separate tests, metadata, and telemetry; it must not be
reported as APMPO by attaching a reward-dependent exponent to the existing
Holder surrogate.

The first DRM diagnostic requires no GPU update. Replay each completed
HolderPO rollout batch's saved `decoded_exact` mean and standard deviation
through the paper's `gamma=0.8` schedule and report the resulting exponent and
FSS distributions. Decoded exact is bounded in `[0,1]`, matching the paper's
reward assumption; DRM's shaped reward is not and must not be inserted without
a preregistered normalization. At the currently observed decoded-exact means
of roughly `0.10--0.23`, the implied exponent is only about `0.92--0.83`, so
the candidate treatment is closer to an adaptive arithmetic-mean arm than to
the much more concentrated static `p=+2` arm.

That trace diagnostic is now implemented in
`scripts/analyze_apmpo_holder_trace.py`. It reconstructs the population
standard deviation of binary decoded-exact rewards, applies the paper's exact
PMPO/FSS equations, summarizes candidate upper clips and the existing Holder
ratio/ESS/clipping telemetry, rejects noncontiguous or out-of-range traces, and
labels its output as a schedule-only zero-update diagnostic. The companion
CPU-only watcher
`scripts/run_w2048_apmpo_holder_trace_when_complete.sh` requires all three
`50/50` traces before writing `apmpo_trace_diagnostic.json`; persistent session
`drm_w2048_apmpo_trace_after_holder_train_20260811` completed successfully.
Ten local and ten isolated-remote focused tests pass. All three `50/50` traces
have nearly identical decoded-exact means (`0.1103--0.1113`) and implied APMPO
mean exponents: `0.9200` for geometric, `0.9202` for static, and `0.9196` for
linear. Thus reward feedback would select a stable, mostly arithmetic-like
power rather than reproduce either geometric `p=0` or static `p=+2`. Static
`p=+2` retained finite but sometimes concentrated weights: mean/median/minimum
ESS fractions are `0.891/0.999/0.520`, and its maximum single-cell weight is
`0.0732`; linear is slightly less concentrated on average (`0.923` mean ESS)
but has a larger `0.1653` maximum weight. The complete artifact is
`apmpo_trace_diagnostic.json` under the HolderPO run root. These are mechanism
observations, not a trained APMPO accuracy result.

Only promote code and a matched arm if the completed HolderPO replay has all
of the following: nonzero ratio dispersion, finite noncollapsed weight ESS,
and an accuracy or oracle-coverage difference that makes token-ratio
aggregation consequential. That gate now passes mechanistically: ratio
dispersion is nonzero, ESS is finite, and static `p=+2` changes AIRV-32 oracle
coverage from `48` to `50` queries while shifting combined pass@32 upward and
pass@1/pass@2 downward. This does not establish benefit, but it makes an
intermediate adaptive exponent a falsifiable interpolation rather than an
arbitrary sweep. Implement a two-stage factorial rather than a
four-arm sweep: first faithful adaptive PMPO versus the existing `p=0`
control; add FAC only if PMPO changes either held-out accuracy or a
preregistered mechanism statistic. FAC widths cannot copy the paper's
`0.2--0.4` values because DRM's length-normalized sequence-ratio clipping is
currently on the order of `1e-4`; calibrate candidate bounds from frozen
replay traces without query labels, then hold them fixed. Use the same source,
rollouts, optimizer-update count, full ARC-1.5 hard100 plus ARC-2 full120
AIRV-32 evaluation, and conditional AIRV-128 gate as HolderPO.
Keep this behind the active ODD -> parameter-noise -> conditional PSN chain;
it is not licensed to race the current queue.

The paper-faithful tensor estimator remains separately testable from trainer wiring.
`apmpo_feedback_schedule` requires a nonempty `[0,1]` reward vector and
implements `p=exp(-gamma*mean_reward)` plus the asymmetric FSS upper-clip
schedule. `apmpo_clipped_power_surrogate` separately clips every selected-cell
advantage-ratio term, aggregates its absolute magnitude with the positive
power mean, and restores advantage sign. It is deliberately separate from
`holder_clipped_surrogate`, which aggregates ratios before clipping. Tests
prove the paper equations, all-wrong/all-correct endpoints, equivalence to
Holder power aggregation when clipping is inactive, different positive versus
negative clipping behavior, exact zero-advantage inactivity, finite backward,
and invalid-input rejection. The focused APMPO/Holder/DRM tensor slice passes
`294` tests.

Trainer integration is now implemented behind `--apmpo-gamma`. It computes
the exponent from the current rollout batch's evaluator-faithful decoded-exact
reward, retains the behavior-policy selected-cell scores, and applies the
paper-faithful per-action clipped power surrogate only to token actions;
DRM's position-order term remains the existing length-normalized GSPO control.
`--apmpo-fac` separately enables the feedback-adaptive upper clip, so the
prespecified PMPO-first causal arm can leave FAC off and keep
`--gspo-clip-high` fixed. Metadata records the reward source, token estimator,
position control, gamma, delta, FAC switch, and candidate/active clip. A real
replay-backward test proves nonzero finite gradients and retained behavior
scores; validation rejects Holder/APMPO mixing, one-epoch replay, FAC without
gamma, invalid schedule bounds, and other policy-credit auxiliaries. The
focused integration slice passes `19` tests and the broader
APMPO/DRM/trainer/activity-audit slice passes `455` tests. This is tested
trainer infrastructure, not a CUDA smoke, trained arm, or accuracy result;
formal launch remains gated on queue priority and a throughput/memory smoke.
held-out result.

### Parameter-space exploration is the strongest new coverage-oriented RL direction

Two recent RLVR papers make the earlier Monte Carlo-dropout idea more precise.
[PSN-GRPO](https://arxiv.org/abs/2602.02555) samples rollouts from one Gaussian-
perturbed policy, holds that perturbation fixed for the complete trajectory,
updates the clean policy, and uses truncated importance sampling to correct the
noisy-sampler/clean-learner mismatch. [Perturbed Parameter Policy Optimization
(3PO)](https://arxiv.org/abs/2608.09805) instead learns a diagonal Gaussian
parameter posterior with IVON. Its most relevant variant, C3PO, divides one
GRPO group across multiple coherent parameter draws and computes advantages
over the combined group. The paper finds that two to four parameter draws are
enough, that C3PO needs sequence-level multiple-importance correction, and
that excessive noise can collapse training. These are parameter-space methods,
not ordinary temperature scaling and not Monte Carlo dropout with independently
changing masks inside one denoising path.

This direction has unusually good local motivation. The completed width-1280
paired perturbation experiment used coherent recurrent-matrix noise during TTT
and inference and increased best pass@max from `15.56%` to `22.78%`, although
best pass@2 fell from `13.89%` to `12.78%`. Inference-only parameter noise was
neutral. That does not prove a post-TTT RL benefit, but it is exactly the local
pattern PSN/3PO are designed to address: expose deeper correct candidates, then
use verifier learning to move useful trajectories upward. The existing DRM
implementation already has two essential pieces: nonpersistent RMS-scaled
Gaussian noise on recurrent attention/MLP matrices, coherent across tied
recurrent calls, and cached behavior-policy action log probabilities for
multi-epoch replay. It does **not** yet have an IVON posterior or C3PO's
sequence-MIS update, so a fixed-noise arm must be called PSN-inspired rather
than C3PO.

The later matched width-2048 pretraining treatment is an important negative
boundary. From the same ordinary step-1.75M source, ordinary continuation to
1.80M beat a branch with RMS-`0.001` coherent all-recurrent-matrix noise during
the same 50,000 pretraining updates. After identical 100k-example TTT and
AIRV-32, ordinary scored `14.62/16.67/18.03/18.94/20.76%` combined
pass@1/2/5/10/32 versus `12.42/13.48/15.08/15.76/16.67%`; cell accuracy was
`78.15%` versus `76.67%`. The branches were tied at 25k TTT and perturbation
was slightly ahead at 50k, but ordinary was clearly ahead at 75k and terminal
100k. Therefore retire that pretraining-noise schedule and require future
parameter-space work to retain the explicit sampler-on/learner-off lifecycle,
an unperturbed same-step control, and a TTT horizon of at least 75k before
selection. This result does not directly test PSN/C3PO because their noise is
used to diversify policy rollouts rather than alter the pretraining trajectory.

The next implementation should be gated in three stages:

1. Run a zero-update support-only sampler screen at relative recurrent-matrix
   RMS `{0, 3e-4, 1e-3, 3e-3}` and compare all recurrent attention/MLP
   matrices against MLP-only perturbation at every nonzero scale. The scope
   factor matters because PSN-GRPO's high-sampling ablation found MLP-only
   noise stronger than perturbing all parameters. Use identical prompts,
   augmentation views,
   action temperatures, and seeds; hold each draw fixed across every denoising
   boundary. Record decoded-exact mixed/dead groups, unique final grids,
   invalid and dimension accuracy, clean/noisy sampled-action log-ratio,
   truncated-weight ESS, and incremental exact coverage. Select the smallest
   nonzero scale that increases useful group diversity without a material
   validity or reward loss. This is the required throughput and safety screen,
   not an accuracy result.
2. If that gate passes, compare the existing clean geometric-ratio control with
   a fixed-PSN noisy-sampler/clean-learner arm. Disable noise before every
   gradient replay, use the cached noisy behavior scores for explicit truncated
   importance correction, and prove with tests that the zero-noise path is
   bitwise identical and the first clean replay ratio is non-unit only in the
   treatment. Match source, decoded verifier, rollouts, optimizer updates,
   SFT/entropy anchors, and the full ARC-1.5 hard100 plus ARC-2 full120 AIRV-32
   evaluation; open AIRV-128 only for prespecified pass@2 or oracle-coverage
   improvement.
3. Only after a fixed-PSN signal, implement paper-faithful C3PO with IVON and
   sequence-MIS. With DRM group size four, the first fair configuration is
   `N=2` coherent parameter draws with two trajectories per draw; `N=4` is a
   later ablation. Compare it against an equal-rollout fixed-PSN arm so any gain
   is attributable to within-group parameter diversity rather than simply
   adding parameter noise.

Do not substitute the current training-time weight-noise switch directly into
the RL trainer. That switch refreshes a batch-coherent perturbation from the
optimizer-step key and would also remain active during the learner replay. PSN
requires an explicit sampler-on/learner-off lifecycle, while C3PO additionally
requires distinct draws inside one advantage group. Those invariants need
unit tests before any GH200 run. This work is not inserted ahead of the live
HolderPO/full-suite chain; the Holder results determine whether the next scarce
GPU budget should target ratio aggregation or exploration.

The frozen first-stage diagnostic is now implemented and serialized **after**
HolderPO, not ahead of it. `coherent_recurrent_weight_noise_relative_std` and
`coherent_recurrent_weight_noise_seed` are explicit batch controls that work in
evaluation or training mode, require one coherent scalar/seed across the batch,
cache distinct Gaussian draws for each recurrent matrix, and remain
nonpersistent. Omitting them preserves the old path; the existing scheduled
pretraining perturbation cannot be combined with the explicit control. The
analyzer `scripts/analyze_drm_parameter_noise_frontier.py` freezes the annealed-
conjoint post-TTT source, holds 64 official support prompts out by whole task,
uses common dynamic augmentations and action RNG across all seven scope/scale
arms (one clean, three all-matrix, and three MLP-only), and
writes per-arm exact-group, quality, diversity, runtime, and realized-noise
metrics. No query label is loaded and there are zero optimizer updates.
Before the seven-arm screen it benchmarks prompt batches `16`, `32`, and `48`
with the clean frozen policy, records peak CUDA allocation, rejects candidates
with less than `10%` memory headroom, and selects only by prompts/second. Reward
metrics are explicitly excluded from this throughput decision.

The persistent GH200 session
`drm_w2048_parameter_noise_frontier_after_holder_20260811` waits for
`HOLDERPO_COMPLETE` and CUDA exit. Its isolated checkout passed all 35 scoped
preflight tests, Python compilation, shell parsing, and source SHA checks. The
self-aware scheduler is serialized behind the conditional formal PSN terminal
marker, preventing a race. A passing scale licenses the matched fixed-PSN
training arm; it remains distinct from C3PO.

The conditional second stage is now implemented in
`scripts/run_gh200_w2048_psn_grpo.sh`. A guarded nonzero frontier winner opens
a matched `clean_tis` versus `psn` comparison from the same annealed-conjoint
post-TTT checkpoint. Both arms use the established two-view generalized-GRPO
recipe, AdamW at `1e-6`, one policy epoch, identical seeds, and an upper
importance cap of `10`; only the treatment receives the selected coherent
rollout perturbation. The rollout noise is explicitly removed and its cached
matrices cleared before learner replay. Because DRM corrects separate
length-normalized token and position scores rather than an LM sequence score,
the treatment remains **PSN-inspired**, not paper-faithful PSN-GRPO.

Before formal training the launcher runs one-step gradient-bearing prompt
batches `{4,8,12}`, rejects failures and less than 10% VRAM headroom, and
selects only by steps per second. Both surviving arms receive fixed AIRV-32 on
the complete ARC-1.5 hard100 plus ARC-AGI-2 full120 suite; a prespecified
AIRV-128 extension opens only if the treatment improves combined pass@2 or
pass@32. The activity audit proves changed solver tensors, frozen conjoint
adapter tensors, finite nonzero gradients, the exact update budget, and a
nonzero clean/noisy behavior log-ratio for treatment. A clean or unsafe
frontier winner writes a skip marker instead of training. The launcher now
also rejects stale evaluation reuse unless the metrics name the
exact arm checkpoint and step, contain finite split scores, and include the
complete 220-task/272-query diagnostic inventory. After the selected AIRV
ladder validates, it retains both model endpoints and deletes only optimizer
recovery states before writing its terminal marker. The focused local
suite passes `481` tests plus Python compilation and shell parsing. The
self-aware scheduler is serialized after this terminal marker, so the two
experiments cannot race for the GH200.

### Closed-loop update verification is promising; self-revision is mostly redundant for ARC TTT

[Policy Improvement Policy Optimization (PIPO)](https://arxiv.org/abs/2604.00860)
targets a different failure mode than the estimator variants above: an RLVR
update is normally accepted without measuring whether it improved the policy.
PIPO retrospectively compares each update against a sliding historical
baseline and reinforces or suppresses it according to measured inter-iteration
improvement. This is relevant to DRM because exact accuracy oscillates while
cell accuracy and loss improve smoothly, and because our alternating TTT/RL
runs exposed sensitivity to update ordering.

The defensible ARC version must measure improvement on a fixed, whole-task,
support-only validation buffer with frozen augmentation seeds. Dynamic online
views remain appropriate for the update itself, but cannot define the
retrospective signal or stochastic augmentation noise will masquerade as
policy change. Start with a zero-update audit over the existing checkpoint
trajectory: compare fixed-buffer decoded exact, cell accuracy, and pass@2 for
each adjacent checkpoint against a window of the previous four checkpoints;
measure whether the sign predicts later held-out-support improvement. Only if
that signal is stable should a matched closed-loop run either downweight or
reject harmful updates. Query labels remain excluded. This is higher priority
than another arbitrary clipping sweep, but below the already queued PSN and
path-critic gates because it adds repeated validation forwards.

The ordinary copied-support probe is invalid for this purpose because the
held output remains in the same task's support context. A new builder,
`dataset/build_arc_support_leave_one_out_suite.py`, creates one pseudo-task per
official support pair and removes that pair from its own context. For an
original task with `n` pairs, each pseudoquery sees exactly the other `n-1`;
the original ARC query is never copied or read. The manifest marks
`contains_query_labels=false`, `held_pair_excluded_from_context=true`, and
`additional_ttt_permitted=false`, records source and pseudo-task counts, and
hashes the source challenge file. Unit and end-to-end conversion tests cover
held-pair exclusion, deep-copy isolation, one-pair rejection, missing-output
rejection, group counts, and exact train/test array shapes; all six focused
tests pass. The full corrected cohort is now materialized on the external
volume at
`arc2026-data/adaptive_support_leave_one_out/full220_aug0_seed20260811`.
It contains 758 pseudoqueries—400 ARC-1.5 and 358 ARC-2—and 1,994 context
rows. An independent reconstruction audit matched every pseudoquery input and
solution to its held official support pair and every context to the exact
remaining-pair list; train/test arrays are `(1994,900)` and `(758,900)`.
Manifest SHA-256 is
`11a536418b82da4319f20c5eaa7cf52bb817855b0a1c5a5ee50d133dff258e54`.
This supplies the label-safe fixed validation buffer needed for a future PIPO
checkpoint-trajectory audit, but does not itself queue GPU work.

The zero-update checkpoint audit is now executable in
`scripts/run_gh200_w2048_pipo_support_trajectory_audit.sh`. It pins the
annealed-conjoint no-RL source and all five corrected-geometry content-credit
checkpoints at updates `25/50/75/100/125` by SHA-256. A capacity-only,
equal-768-view screen compares inference batches `128/192/256`, rejects points
above the 86-GiB headroom limit, and cannot instantiate an ARC evaluator.
Formal evaluation then gives each checkpoint one deterministic prediction for
all 758 leave-one-out pseudoqueries. The analyzer strips each
`::support_loo_i` suffix, averages pair outcomes within each original task,
then averages the 220 task scores; it also reports a fixed hash-split A/B
direction-stability trace, adjacent and four-checkpoint rolling deltas, dense
accuracy, and every artifact hash. It always records
`closed_loop_training_authorized=false`: this is descriptive evidence needed
to specify a prospective PIPO rule, not permission to learn from the audit.

Builder, analyzer, launcher, shell, and end-to-end conversion checks pass 14
focused tests both locally and in the isolated GH200 checkout
`repo_w2048_pipo_support_audit_20260811`. The 16.4-MiB full probe is copied to
shared NFS as `data/adaptive_support_leave_one_out_full220_aug0_seed20260811`.
At the measured width-2048 rate, the three-arm capacity screen plus six formal
AIRV-1 checkpoints should require roughly 18 GPU-minutes. No persistent waiter
was started, so this audit cannot race the higher-priority conjoint/Holder
chain.

[Self-Distillation Zero (SD-Zero)](https://arxiv.org/abs/2604.12002) uses one
model as generator and reward-conditioned reviser, then distills the reviser's
dense token distribution back into the generator. It is attractive in settings
with only a binary terminal verifier. It is **not** a first-priority ARC TTT
experiment: every official support example already exposes the exact output,
so supervised TTT supplies denser and less biased token targets than a
self-reviser. A faithful port would also require representing the sampled grid
and reward bit as reviser conditioning. Revisit it only for label-free query
self-training or if exact support outputs are deliberately withheld in a
matched weak-supervision study; do not substitute it for ordinary support TTT.

### Rarity-aware credit needs denoising-path clusters, not final-grid clusters

[Cue-GRPO](https://arxiv.org/abs/2608.03467) partitions verified-correct
reasoning traces and multiplies each positive advantage by a normalized
`|cluster|^-alpha` factor, leaving negative advantages unchanged. Its reported
benefit is strongest at large repeated-sampling budgets, which superficially
matches DRM's pass@max-versus-pass@2 gap. A literal final-answer port is inert,
however: for one ARC query there is one exact target grid, so all verified-
correct final grids are identical and form one cluster. Color- or geometry-
augmented copies also canonicalize back to that same grid. Weighting exact-grid
multiplicity would therefore either do nothing or merely weaken the only
positive answer without representing distinct solution strategies.

A meaningful DRM analogue would cluster **successful denoising paths**. A
label-free path signature can concatenate augmentation-canonicalized boundary
change masks, first-commit times, remask counts, and coarse position-order
statistics; only the exact verifier determines which paths receive positive
credit. Rarity weighting with the paper's `alpha=0.8` can then redistribute a
fixed positive mass among genuinely different successful paths. Before adding
an objective, persist these signatures in a zero-update diagnostic and measure
how often a group contains at least two correct, nonidentical path clusters.
At the current group size four and roughly ten-percent decoded exact rate, that
event may be too rare for the method to activate. If fewer than `5%` of prompt-
view groups qualify, reject the arm or repeat the diagnostic at group size
eight/sixteen under a fixed rollout budget. No rarity-aware DRM arm is queued
and no accuracy claim exists.

### TEPO is a conditional multi-epoch normalization/KL factorial

[Token-Level Policy Optimization](https://arxiv.org/abs/2604.12736) is easy to
misread as supplying a distinct verifier bit to every token. Its Appendix C
instead defines the advantage by ordinary group-normalized response reward and
broadcasts that scalar to every token. The paper's actual policy update has
three relevant components:

1. a geometric mean of token importance ratios, identical to HolderPO at
   `p=0` and to DRM's length-normalized multi-epoch GSPO ratio;
2. normalization by the total number of valid token actions over the batch,
   rather than equal weighting of response/boundary means; and
3. `KL(current || behavior)` only where the broadcast advantage is positive
   and the current token distribution's entropy has fallen relative to the
   behavior policy. The reported Qwen2.5 coefficient is `0.001`, and the paper
   reuses every rollout for eight policy updates.

This is not already covered by token-exact credit: no correct target cell is
consulted. It also differs from TACO, which downweights risky positive sampled
actions, and Lp-Reg, which applies a stopped forward KL to plausible
low-probability actions from **negative** trajectories. TEPO instead anchors
the complete categorical distribution at entropy-contracting cells on
successful trajectories.

The valid DRM test is a three-cell factorial after the current HolderPO screen:

- `p0_boundary_mean`: geometric-mean sequence ratio with the existing equal
  replay-boundary token weighting;
- `p0_global_action`: the same ratio, but normalize token credit over every
  selected cell across all retained boundaries; and
- `p0_global_action_tepo_kl`: add coefficient `0.001` selective
  `KL(current || behavior)` without renormalizing the rare active mask to unit
  weight.

All three must retain the same position-policy term and its existing
boundary-level normalization so the factorial changes only token aggregation.
They must use identical repeated rollouts, optimizer updates, SFT/entropy
anchors, source, and seeds. Required telemetry is selected-cell count,
behavior/current entropy change, positive-advantage fraction, TEPO-active cell
fraction, masked KL per total selected cell, sequence ratio/clipping, and
gradient norm. A zero active fraction makes only the KL arm inert; a zero
importance-ratio dispersion makes the complete multi-epoch comparison invalid.

Do not queue this behind HolderPO yet. First inspect whether HolderPO's activity
audit shows meaningful non-unit ratios without collapse and whether `p=0`
itself is competitive. If that gate passes, evaluate the factorial on the same
fixed full ARC-1.5 hard100 plus ARC-2 full120 AIRV-32 suite, opening AIRV-128
only for a prespecified pass@2 or coverage gain. No DRM TEPO code or accuracy
result exists yet.

#### PUMA motivates a pretraining-state curriculum, not another RL objective

[PUMA](https://arxiv.org/abs/2602.10314) replaces independent random-mask
training examples with streaming teacher-forced unmasking chains.  The current
model ranks masked positions by confidence, selected positions are filled with
their ground-truth tokens, and the resulting partial state is reused by the
next optimizer step.  Thus the same forward pass supplies both the denoising
loss and the next chain state.  The paper's central benefit is alignment
between the partial states seen during training and the policy-dependent states
visited during inference; this is a pretraining-distribution intervention, not
reinforcement learning.

The mismatch exists in the present DRM code.  Absent an explicit training-state
override, `diffusion_state` draws an independent timestep and independent
per-cell mask noise for each example.  Evaluation instead starts fully masked
and repeatedly carries predictions through the fixed 16-boundary decoder.  A
PUMA-style curriculum is therefore plausible for a future continuation, but a
literal port would be misleading: PUMA's guarantee assumes monotone reveals,
whereas DRM's deployed random/confidence schedulers deliberately remask and
revise earlier commitments.

The first controlled experiment should be a **monotone PUMA output-state
curriculum**, not PUMA plus RL and not PUMA plus conjoint denoising at once:

1. start from the identical step-1.6M width-2048 source checkpoint and preserve
   the exact `80% NVARC v2 / 15% ARC Mega / 5% ARC Gen 2` realized mixture,
   optimizer, batch size, update count, and dynamic online augmentations;
2. compare an ordinary 50k random-mask continuation with a 50k continuation
   whose per-example output state advances through a streaming 16-stage chain;
3. use the model's current top-token confidence only to choose which masked
   valid cells to reveal, but teacher-force the selected cell values from the
   clean training target; never use query labels or held-out ARC solutions;
4. retain the ordinary denoising loss over the target and refresh an example
   only after its chain completes, while logging chain stage, revealed-cell
   count, confidence threshold fast-forwards, and realized dataset mixture;
5. evaluate source, matched random-mask control, and PUMA treatment with the
   same strict identity audit, 100k-example TTT, AIRV ladder, full ARC-1.5
   hard100, and full ARC-2; and
6. only after an output-only win, cross the curriculum with the already tested
   annealed conjoint input/output corruption.  That second factorial separates
   better output-state coverage from input-noise robustness.

A revocable extension is a separate hypothesis.  It could construct training
states using the deployed keep/remask quotas and overwrite every newly
committed or revised position with its clean target.  That would more closely
match DRM inference, but it no longer inherits PUMA's monotone-chain argument
and may train away recovery from wrong visible tokens.  Require the monotone
control first, then compare revocable teacher forcing with the existing
self-generated-error curriculum, which already exposes the model to its own
incorrect drafts.  Exact pass@1/pass@2 at matched NFE is the promotion metric;
faster loss reduction or higher cell accuracy alone is not enough.  No PUMA
training-loop integration or accuracy result exists yet, and it should not
preempt the running matched conjoint evaluation or conjoint-by-RL factorial.

There is now a strong reason **not** to make pure confidence-PUMA the default
next continuation.  [The Confidence Shortcut](https://arxiv.org/abs/2605.29123)
holds architecture and compute fixed across random masking, PAPL, and PUMA and
shows that confidence is often local predictability rather than logical
readiness.  Pure PUMA accelerates ordinary-distribution convergence but narrows
the training states around its own confidence trajectory.  On 32-digit
addition, its exact accuracy on carry chains of length at least 28 falls to
`0.908` versus `0.992` for random-mask training under confidence decoding, yet
returns to `1.000` under the dependency-correct least-significant-digit-first
order.  The same narrowing is harmful on long mazes, deep ListOps, and common
high-multiplicity Countdown instances; Sudoku is the important counterexample,
where confidence follows true constraint propagation and PUMA improves the
hardest cells substantially.

ARC contains both regimes.  Some local color fills behave like Sudoku
constraint propagation, while object correspondence, cropping, counting,
symmetry completion, and long-range relocation can make an easy-looking cell
depend on unresolved global structure.  Therefore revise the first study to a
coverage-preserving matrix:

| Pretraining-state arm | Purpose |
|---|---|
| ordinary independent random masks | matched state-coverage control |
| `75%` random / `25%` confidence-progressive | preregistered primary treatment |
| `50%` random / `50%` confidence-progressive | dose response |
| pure confidence-progressive | mechanism endpoint, not default winner |

Keep total optimizer updates, accepted examples, mixture, online augmentation,
and loss-token mass matched.  Stratify full-suite results by transformation
geometry and report random-remasking as well as confidence decoding at equal
NFE.  A pure-PUMA aggregate gain accompanied by a hard-family loss is not a
promotion result.  If the hybrid helps, the next scheduler should imitate a
support-derived ground-truth-margin or dependency planner rather than further
increasing confidence dose: [Where-to-Unmask](https://arxiv.org/abs/2602.09501)
shows that a frozen-denoiser learning-to-rank head can imitate a
ground-truth-margin order, which cleanly separates *where* to reveal from
*what* token to predict.  ARC can train such a head from support outputs and
dynamic transformations without reading evaluation-query labels.

The label-safe monotone transition and its resumable per-row streaming buffer
are now implemented in `models/puma_curriculum.py`, with focused tests in
`tests/test_puma_curriculum.py`.  It initializes only valid cells as masked,
computes confidence after excluding MASK from the clean-token vocabulary,
selects a stable top-K plus optional confidence-threshold fast-forward set,
teacher-forces targets only after selection, and maps realized mask fractions
to the nearest scheduler timestep.  A direct counterfactual test changes every
hidden clean token while holding logits fixed and proves that the reveal set is
unchanged.  This is deliberately only the pure transition primitive: no
50k launcher or accuracy result exists yet.  The buffer's tests prove that
each online-augmented row remains fixed within its chain, completed rows
refresh independently, and serialization preserves the exact next transition.
The disabled-by-default `pretrain.py` hook now requests the same forward's
training logits, advances only after a successful model call, logs reveal,
stage, refresh, and remaining-mask metrics, and serializes the complete buffer
inside ordinary checkpoints.  Five integration tests prove exact restore,
reject a missing buffer except at the explicitly declared ordinary source
step, reject accidental feature disable on resume, and reject unsupported
multi-rank state.  The first combined focused gate was `59 passed`; the
coverage-preserving mixer and launcher tests below supersede that count.  The
next gate is a real DRM GPU optimizer/checkpoint/resume smoke; do not start a
50k arm before it passes.

The coverage-preserving mixer is now implemented as a deterministic
**update-level** schedule.  At dose `0.25`, optimizer updates 4, 8, 12, ...
advance the buffered confidence-progressive chain, while the three intervening
updates retain the exact ordinary fresh-example/random-mask path.  Dose `0.5`
alternates ordinary and progressive updates; dose `1.0` is the pure endpoint.
This choice is important for the established exact mixture: every accepted
batch remains the launcher's realized `51/10/3` examples from NVARC-v2,
ARC-Mega, and ARC-Gen-v2 at batch 64.  A row-level split could accidentally
assign one source disproportionately to persistent progressive slots.  The
schedule has no RNG state and resumes from the global optimizer step exactly.

The focused gate is now `72 passed`.  A two-stage width-512 GPU smoke is queued
persistently behind the current decoder, CAPO, and draft/refine sequence as
`drm_w512_puma_pretraining_smoke_20260810`.  It trains to step 4, audits a
one-stage initialized buffer plus optimizer state, resumes to step 8, requires
stage two with the exact same online-augmented batch, proves strictly fewer
remaining masks, and proves model parameters changed after resume.  The
launcher is `scripts/run_local_puma_pretraining_smoke.sh`; its completion
marker will be
`/media/jcole75/8T/arc2026-runs/drm_w512_puma_pretraining_smoke_20260810/PUMA_GPU_SMOKE_COMPLETE`.

The guarded width-2048 continuation matrix is now staged in
`scripts/run_gh200_w2048_puma_50k_matrix.sh` with its matched config and
launcher tests.  It cannot start until both the real-GPU smoke marker and the
higher-priority conjoint-by-RL factorial are complete.  It reuses the exact
ordinary 50k checkpoint as the random-mask control and runs `25%`, `50%`, and
`100%` progressive-update doses from the same step-1.6M source.  Every arm
retains the established batch-64 `51/10/3` realized source allocation,
Adam-atan2 state, `3e-5` learning rate, online complete augmentations, 50k
updates, 5k checkpoint cadence, and W&B provenance.  A final checkpoint audit
requires the serialized 64-row progressive buffer and nonzero chain stage.
This is launch-ready infrastructure, not a completed pretraining result.
The isolated GH200 code snapshot has passed the same focused tests and session
`drm_w2048_puma_50k_matrix_20260810` is now waiting without owning GPU memory.
The local relay requires both step-4 and resumed step-8 checkpoints, hashes
them into `smoke_attestation.json`, and only then creates the remote smoke
marker. Thus a bare local completion filename cannot accidentally release the
50k matrix.
Because many older GH200 waiters form several post-factorial branches, the
PUMA launcher additionally requires an explicit `PUMA_QUEUE_RELEASE` marker.
That marker is not created by any predecessor; it is released only after a
live process/marker audit shows the established queue is quiescent. This
prevents PUMA from racing another arm merely because both descend from the
factorial completion marker.

#### Confidence-reference KL is a distinct conditional scheduler ablation

[Improving Discrete Diffusion Unmasking Policies Beyond Explicit Reference
Policies](https://arxiv.org/abs/2510.05725) supplies one missing control rather
than another scheduler architecture. It freezes the denoiser, keeps token
decoding greedy, learns only the position policy with GRPO, and anchors that
policy to a strong stochastic confidence reference through a small KL term.
Its reference is deliberately not uniform: the premise is that high-pass@N
confidence trajectories contain better orders than deterministic
max-confidence, and that RL should improve a good-supported policy rather than
rediscover it from random actions. The paper reports `beta=1e-4` and a
softened confidence reference with temperature `0.05` in its main recipe.

This differs causally from DRM's current revocable-scheduler pilot, whose
zero-output initialization is exactly uniform and whose objective has no
scheduler-reference KL. If the current head is unstable, fails to beat
confidence AIRV, or spends most groups rediscovering confidence order, run one
paired ablation:

- freeze the same post-TTT DRM and keep greedy token proposals;
- retain DRM's fixed per-boundary quota and revocable transition;
- define the reference as the same-quota Plackett--Luce policy over eligible
  cells with scores from top-token confidence divided by `0.05`;
- initialize/evaluate both `beta=0` and `beta=1e-4` from the identical
  confidence-reference policy;
- estimate the trajectory KL with the exact sequential Plackett--Luce
  log-probability at every retained boundary, never with independent-cell
  marginals;
- use the same support tasks, rollout seeds, group size, optimizer updates,
  AIRV count, and NFE as the existing head;
- report random, deterministic confidence, stochastic confidence reference,
  unregularized learned policy, and KL-regularized learned policy.

This should remain conditional until the already queued random-reference,
RemeDi-prior, and latent-UPM scheduler results exist. It is most informative as
a stabilization/source-support test, not as another winner selected after
looking at full ARC query labels. Because DRM can revise previously retained
cells and commits a scheduled prefix rather than one monotonic token, call it
**confidence-reference revocable scheduler GRPO**, not a paper-faithful
reproduction. Promote only on exact pass@1/pass@2 at matched NFE; a smoother
training reward or higher cell accuracy alone is insufficient.

The conditional mechanics are now implemented without changing the uniform
default. `--confidence-reference-temperature 0.05` initializes the scheduler
exactly as the fixed-quota confidence reference by adding
`top_token_confidence / 0.05` to its zero-initialized residual logits;
`--reference-kl-coef 1e-4` enables the paper's stopped, trajectory-level UPO
KL-gradient surrogate. The implementation records both the historical
quota-normalized PPO log probability and the unnormalized sum of every
sequential Plackett--Luce decision, so the reference ratio is a real trajectory
ratio rather than a product of averaged pseudo-likelihoods. Zero-advantage
groups receive only the reference-restoring update when KL is enabled. The
standalone artifact records the identity confidence transform, reference
temperature, coefficient, estimator name, and source DRM SHA-256, and the
production loader rejects a confidence-reference checkpoint that lacks those
semantics. The `beta=0` confidence-initialized arm and `beta=1e-4` arm can
therefore share the exact initialization while differing only in the
regularizer. This is implemented and tested locally, but deliberately not
inserted ahead of the already preregistered scheduler queue. The persistent
conditional launcher
`scripts/run_gh200_w2048_confidence_reference_scheduler_rl.sh` waits for the
uniform, RemeDi-prior, and latent-UPM terminal markers, then self-skips unless
none of their learned policies strictly beats deterministic confidence under
the prespecified pass@2/pass@1/pass@5/pass@10/cell key. If triggered, it trains
matched `beta=0` and `beta=1e-4` arms for 500 updates, verifies tensor equality
of their saved step-zero policies, selects checkpoints 100/250/500 at
AIRV-32/NFE-16, and runs AIRV-128 only if the winner strictly beats both
deterministic confidence and the stochastic step-zero reference. Its watchdog
session is `drm_w2048_confidence_reference_scheduler_rl_20260810`; no accuracy
result exists yet.

### SRPO-inspired self-localized reset suffixes

[Credit Assignment with Resets in Language Model
Reasoning](https://arxiv.org/abs/2605.25507) isolates a useful factor that is
not present in DRM's fixed-boundary tree pilot. It holds rollout compute fixed,
combines an ordinary base group with a second group resampled from one shared
failed-trajectory prefix, and applies policy gradients only to the divergent
suffix. Its strongest configuration uses four independent base rollouts plus
four suffixes from one self-localized reset; random reset tracks ordinary GRPO,
while self-localization concentrates samples on improvable states.

A literal port is impossible because DRM has no textual thought blocks to ask
itself to critique. The bounded analogue is therefore explicitly
**SRPO-inspired**, not SRPO: cache every recurrent denoising boundary and use
only the model's label-free posterior statistics to choose one reset. The local
`self_reset_boundary_scores` helper scores each non-endpoint boundary by mean
normalized entropy, positive regression in mean top-token confidence, and the
eligible-cell revision fraction. It chooses independently per rollout and has
no access to support or query outputs. A focused test proves that it selects
the intended uncertain, confidence-regressing, heavily revised boundary and
excludes deterministic endpoints.

Do not add another solver arm yet. First run a support-only, zero-update
sampling diagnostic at fixed eight-rollout compute:

1. eight ordinary independent rollouts;
2. four base plus four suffix rollouts from a uniform random interior reset;
3. four base plus four suffix rollouts from the label-free self-reset score.

Report suffix-group mixed-outcome frequency, exact success, maximum reward,
unique candidates, reset-index distribution, suffix calls, and total DRM
forward calls. Promote a 100-update training screen only if self-reset strictly
beats random reset on mixed-outcome frequency and does not reduce maximum
support reward. The training comparison must mask every shared-prefix token
and position action from the loss, retain identical total rollout compute, and
evaluate the frozen deployment sampler unchanged. This is distinct from the
existing two-level d-TreeRPO test, which branches at globally fixed boundaries
and assigns credit throughout its tree.

This diagnostic is now implemented end to end. `generate_rollouts` caches every
eligible recurrent boundary for eight ordinary base candidates;
`select_self_reset_suffix_sources` chooses a failed source among the first four
when one exists, localizes its reset without labels, and assigns the random
control a different interior boundary on that exact same source trajectory.
`generate_suffix_rollouts_from_records` restores row-local recurrent state and
batches prompts that selected the same boundary, cloning each into four fresh
stochastic suffixes without recomputing its shared prefix. The standalone
`scripts/diagnose_self_reset_suffixes.py` writes all three eight-candidate arms,
support exact/cell/shape rewards, mixed/all-wrong/all-correct group rates,
unique-candidate counts, reset histograms, and actual candidate-action counts;
it performs zero optimizer updates and opens only the training/support split.
Because suffixes are shorter, the report distinguishes equal candidate budget
from actual denoising-action compute rather than falsely calling them equal.

The fail-closed GH200 launcher
`scripts/run_gh200_w2048_self_reset_suffix_diagnostic.sh` uses the annealed
conjoint post-TTT checkpoint only after its full-suite provenance and clean
endpoint audits complete. It is serialized behind the MaskGRPO and conditional
confidence-reference scheduler terminal markers, then runs 64 support prompts
with `8 full`, `4 base + 4 random suffix`, and `4 base + 4 self-reset suffix`.
Its training-arm promotion gate is deliberately stricter than a favorable
mean: self-reset must strictly exceed both controls in mixed-outcome frequency
and match or improve both in mean maximum support reward. Four focused tests
pass locally and in the isolated GH200 checkout. Persistent waiter
`drm_w2048_self_reset_suffix_diag_20260810` is alive; no diagnostic result or
training result exists yet.

The reusable local mechanics are now implemented in `models/drm_rl.py` as
`RevocableSchedulerHead`, `revocable_scheduler_features`,
`sample_scheduler_actions`, and `scheduler_position_log_prob`. The head is a
zero-output-initialized one-block transformer, so its initial eligible-cell
policy is exactly uniform. Its six inputs are label-free confidence, entropy,
current mask state, normalized time, row, and column; the feature builder
detaches the frozen DRM logits by construction. The action sampler draws an
eligible ordered prefix and the scorer recomputes its exact masked
Plackett--Luce likelihood, while marginalizing irrelevant order when every
eligible cell is retained. A fail-closed standalone checkpoint loader now
requires the canonical feature schema, action semantics, architecture config,
and exact source-DRM SHA-256. The production evaluator can attach that frozen
head only to the matching DRM checkpoint, carries the exact discrete mask
state between denoising boundaries, and records both scheduler and source
provenance in its benchmark artifact. The standalone
`train_revocable_scheduler.py` now freezes the full DRM, keeps token proposals
greedy, samples only the scheduler's per-example eligible-cell prefixes, and
propagates group-relative terminal ARC reward through two clipped policy
epochs. Its defaults reproduce the paper-informed small-head settings: group
eight, hidden 128, two heads, one transformer block, feed-forward width 512,
`3e-5` cosine learning rate with 100 warmup steps, and PPO clip width `0.5`.
It writes atomic scheduler-only checkpoints bound to the exact source DRM
SHA-256 and preserves optimizer/training state outside deployable solver
weights. Ten focused tests prove uniform initialization, eligible-only
sampling, scalar and per-example keep-count likelihoods, exact likelihood
replay/action marginalization, frozen-solver gradients, clipped scheduler
updates, fail-closed artifact round trips, and control of the production
remasking transition. The complete local suite passes (`753 passed`).

The controlled launcher is now implemented as
`scripts/run_gh200_w2048_revocable_scheduler_rl.sh`, synced into an isolated
GH200 repo, and waiting behind the existing outcome-RL table's DGA terminal
marker. It trains scheduler-only checkpoints at 100, 250, and 500 updates,
selects on ARC-2 holdout30 AIRV-32 at the source model's native NFE-16 by
pass@2 then pass@1, pass@5,
pass@10, and cell accuracy, and compares random, confidence, and the learned
scheduler at matched AIRV-32 over NFE 8/16/24/32. If learned pass@2 matches or
beats both controls, it runs AIRV-128 confirmation against the stronger
control. Every learned evaluation verifies that the scheduler artifact's
recorded source SHA-256 equals the frozen post-TTT DRM checkpoint; query labels
are excluded from scheduler training. The persistent remote session is
`drm_w2048_revocable_scheduler_rl_20260809`; the independent restart watchdog
is `monitor_drm_w2048_revocable_scheduler_rl_20260809`.

A real local CUDA integration smoke additionally exercised the complete path
on an existing width-512 post-TTT checkpoint rather than a mocked model. One
prompt with two scheduler rollouts completed 16 frozen-DRM boundaries, two
clipped scheduler optimizer updates, durable JSONL logging, and an atomic
scheduler-only checkpoint in `1.3` seconds. The rollout had nonzero
group-relative signal (`active_group_fraction=1.0`) and a finite scheduler
gradient norm of `0.028`; no solver parameter was trainable. The resulting
artifact then loaded through the production evaluator with an exact
source-checkpoint SHA match and evaluated all 792 ARC-1 easy AIRV-32 views in
16 denoising steps. Its benchmark record reports the canonical six-feature
schema, revocable-prefix semantics, scheduler/source hashes, and NFE, with
`1.28 GiB` peak allocated CUDA memory. These are integration checks, not
evidence that a one-update width-512 scheduler improves accuracy. Artifacts are
under `/media/jcole75/8T/arc2026-runs/revocable_scheduler_smoke/`.

The first real width-2048 signal diagnostic exposed an important difference
from the paper setting before the queued GH200 pilot consumed training time.
On the exact post-TTT width-2048 source, a ten-update run with two prompts and
eight stochastic scheduler trajectories per prompt produced nonzero terminal
within-group reward variance on only one of ten updates. The other nine
updates had `active_group_fraction=0`, zero policy loss, and effectively zero
scheduler gradient. All token proposals were greedy as intended, so the
result means that changing only DRM's revocable ordering often leaves its
terminal prediction unchanged; counting 500 such batches as 500 useful policy
updates would be misleading. The artifact is
`/media/jcole75/8T/arc2026-runs/revocable_scheduler_smoke/w2048_group8_10step_20260809a/training_metrics.jsonl`.

The corrected primary scheduler objective therefore adds **boundary-local
retained-cell correctness credit** while keeping the frozen DRM and greedy
token proposals. At each remasking boundary, the scheduler receives a
group-relative reward for the fraction of cells it chose to retain that match
the support target, with an explicit penalty for retained cells outside the
target canvas. Still-masked cells contribute nothing. This is policy-gradient
training of a label-free correctness/order head, not label input to the head:
training labels are used only to score sampled scheduler actions on support
pairs and are absent from evaluation. The terminal ARC verifier advantage
remains in the objective, and the original terminal-only formulation is the
control. This directly attributes dense credit to the scheduler action and
avoids the higher-variance alternative of independently sampling frozen-DRM
tokens and accidentally crediting their noise to the scheduler. The launcher
uses boundary coefficient `0.5` and logs boundary reward, its standard
deviation, retained-cell correctness, invalid/out-of-canvas selection,
retained count, and the fraction of boundary/prompt groups with nonzero
credit. The primary paper centers reward within each group without dividing
by its standard deviation, so the corrected launcher now uses center-only
advantages as well; this avoids automatically magnifying an arbitrarily small
reward gap to unit scale. A real width-2048 ten-update validation must show
materially more active credit than the terminal-only 10% rate before the
revised 100/250/500 GH200 milestones proceed.

That real width-2048 validation passed. With the same source checkpoint,
prompt ordering, seed, two prompts, group eight, and ten updates, adding
boundary coefficient `0.5` raised mean active boundary/prompt-group credit
from unavailable under terminal-only training to `0.875` (every boundary that
selects a strict prefix), while terminal activity remained the same `0.10`.
All ten center-only corrected updates had gradient norm above `1e-4`, versus
one of ten in the terminal-only run. Their mean/median gradient norms were
`0.000490 / 0.000360`; terminal-only mean `0.00107` is misleading because a
single active update reached `0.0107`, while its median was only `3.41e-6`.
The earlier standardized diagnostic was much larger (`0.02838` mean) but is
not the queued primary because it amplifies reward gaps. The comparison
artifacts are `w2048_group8_10step_20260809a`,
`w2048_boundary05_group8_10step_20260809b`, and
`w2048_boundary05_centered_group8_10step_20260809c` under the external smoke
root above. This proves that the revised objective supplies
scheduler-attributable training signal at its natural reward scale, not that
the ten-update head improves held-out exact match.
It is a deliberate DRM-specific reward-shaping departure from Learning
Unmasking Policies, whose MDP supplies reward only at the first fully unmasked
terminal state; the terminal-only arm is therefore retained as the
paper-closest control.
The GH200 launcher now independently repeats this ten-update check and fails
closed unless mean active boundary credit is at least `0.5` and at least 80%
of batches both produce a real optimizer update and have gradient norm above
`1e-4`, before starting the 500-update arm. Like the released trainer, tied
all-zero-advantage batches skip the optimizer entirely rather than becoming
entropy-only updates; nominal and effective-update fractions are both logged.
Fourteen focused scheduler tests pass locally and in the isolated remote
checkout. The complete local DRM suite, including the final diagnostic
logging, center-only advantage rule, and zero-signal skip, passed `757` tests;
after the DiPOD addition, serialized-launcher regression, and zero-coefficient
invariance check, the expanded suite passes `760`. The corrected
persistent queue was restarted under its watchdog and
is waiting behind the prespecified DGA terminal marker.

A final two-update real-CUDA integration repeated the width-512 smoke with the
exact queued optimizer semantics rather than the earlier provisional defaults:
center-only advantages, boundary coefficient `0.5`, entropy coefficient `0`,
AdamW beta2 `0.99`, weight decay `0.1`, and gradient clipping at `0.2`. Both
prompt batches had nonzero terminal and boundary group-relative signal, both
performed an optimizer update, and the measured scheduler gradient norms were
`0.000162` and `0.00305`. The atomic step-2 checkpoint embeds those settings,
the zero-advantage skip contract, the canonical feature/policy schema, and the
exact frozen-source SHA-256. This remains an integration result rather than an
accuracy claim. Its artifact is
`/media/jcole75/8T/arc2026-runs/revocable_scheduler_smoke/w512_centered_boundary05_releaseopt_2step_20260809d/`.

If clipped importance-ratio training remains checkpoint-sensitive, test a
small **policy-mirror-descent target** arm. For candidates sampled from the
old policy, form a KL-regularized target proportional to
`pi_old * exp(advantage / temperature)` and fit the denoiser to that target.
This converts policy improvement into weighted distribution matching and is
motivated by the discrete diffusion policy method of
[Ma et al., 2026](https://arxiv.org/abs/2509.22963). For ARC it should retain
group centering, a temperature floor, and the same SFT mixture; otherwise one
rare exact rollout could dominate an update. This is a stability alternative,
not evidence that a learned value head is yet necessary.

### Additional diffusion-RL directions reviewed on 2026-08-09

Three newer methods sharpen the next decisions, but none should interrupt the
matched conjoint study or jump ahead of the already serialized RL table.

**Inpainting-guided exploration.**
[IGPO](https://arxiv.org/abs/2509.10396) activates partial ground-truth hints
only for all-wrong rollout groups, randomizes the hint amount and chunking,
and filters hinted positions by entropy. The paper uses this to restore
nonzero group advantages rather than replacing ordinary on-policy rollouts
universally. The closest ARC pilot is therefore an **inactive-group rescue**:
run ordinary exact-outcome GRPO first; only when every candidate is wrong,
reveal a small random subset of valid target cells at a randomly chosen DRM
boundary, inpaint the remaining grid, and replace at most a fixed minority of
the group with successful rescued candidates. Hint cells must contribute no
policy likelihood or gradient, all hints disappear at evaluation, and only
support-derived training labels may be used. Compare against both ordinary
GRPO and a compute-matched extra-rollout control. Log all-wrong-group rate,
rescue success, revealed-cell fraction, and unhinted exact AIRV performance.
Because DRM already has dense cell/dimension reward, queue this only if exact
groups remain inactive after the current cell/row objectives; otherwise it is
likely redundant supervision.

The first gate is now implemented as a frozen diagnostic rather than a policy
update. `scripts/analyze_drm_inpainting_guided_exploration.py` identifies
all-wrong groups from an ordinary support-only rollout, draws 5%, 10%, 20%, or
40% four-connected chunks from valid ARC color cells, activates them at a
random 25%, 50%, or 75% denoising boundary, and measures exact rescue on the
remaining cells. It includes an independent ordinary extra-rollout group with
the same compute and common sampling seed; promotion requires positive rescue
over that control. Padding, ignored cells, and non-color structural tokens are
never revealed. `generate_rollouts` supports fixed hints as conditioning state
and keeps them fixed after activation, but no hinted policy update is exposed:
the current experiment has zero model updates and is explicitly diagnostic.
The launcher `scripts/run_gh200_w2048_igpo_diagnostic.sh` selects batch size by
throughput subject to 10% VRAM headroom, then runs 47 ARC-1.5-hard and 47
ARC-AGI-2 held-out support reconstructions with dynamic online complete
augmentations. Local and isolated-GH200 focused preflights pass 13 tests. It is
serialized after the Co-GRPO-inspired timestep-skew frontier, not raced against
the active full-suite queue.

The canonical trainer now logs the diagnostic needed to make that gate
quantitative rather than inferring it from shaped reward variance:
`rl/exact_all_wrong_group_fraction`, `rl/exact_mixed_group_fraction`,
`rl/exact_all_correct_group_fraction`, and
`rl/exact_active_group_fraction`. A group is exact-active only when it contains
both correct and incorrect terminal grids; this is deliberately distinct from
the existing shaped-reward `rl/active_group_fraction`. The instrumentation is
present both in the pinned early-RL checkout and in the final queued UDM+DiPOD
arm, so the dead-group rate is visible before and after the broader credit
sequence. The early checkout's own trainer/model/view suite passes (`52
passed`) and a direct three-regime value check passes; the isolated DiPOD suite
passes `96`, while the broader local selection passes `113`. Promote
inactive-group rescue only if the measured all-wrong fraction remains high
while shaped reward is active. If exact groups are already frequently mixed,
extra ordinary rollouts or row/cell credit are a cleaner use of compute than
label-revealing inpainting.

**Spatio-temporal pruning.**
[STP](https://arxiv.org/abs/2602.08905) combines a constrained spatial search
prior with removal of redundant late denoising refinements. The current
revocable-scheduler pilot already tests the two safest DRM analogues: restrict
actions to predicted non-background cells and report a matched AIRV frontier
at NFE 8/16/24/32. It does *not* yet learn an adaptive stop action. Add a
continue/stop head only if the learned ordering beats random or confidence at
native NFE-16; then train it with an explicit per-NFE cost and report the full
accuracy/compute Pareto frontier. A fixed lower-NFE control is mandatory so a
learned halt is not credited for savings obtainable by simply shortening the
schedule.

**Attention-guided ordering.**
[AGDO](https://arxiv.org/abs/2606.12273) uses attention to unmasked context to
choose denoising order and emphasize critical tokens during SFT and RL. For
ARC, the appropriate diagnostic is incoming attention from each output cell to
support and currently committed query cells, separated from attention to
padding. First test whether that label-free score predicts next-boundary cell
stability better than confidence and entropy. Only then expose it as a seventh
scheduler feature or as a fixed attention-order control. This requires an
attention-export path and should not be approximated with hidden-state norms
under the AGDO name.

A fourth result, [Temporal Difference Learning for Diffusion
Models](https://arxiv.org/abs/2606.15048), is better classified as a
cross-time pretraining/post-TTT consistency regularizer than reward RL. A
categorical DRM adaptation would use nested masks at two noise levels, a
stop-gradient or EMA lower-noise target, and KL consistency on cells masked in
both states, with per-sample scale normalization. Its most relevant endpoint
is exact accuracy at low NFE. Keep it as a separate SFT-plus-consistency arm;
do not mix it into the reward-RL comparison or the active 50k conjoint arms.

**Draft--refine self-correction and self-generated-error training.** Four
recent results motivate a distinct experiment family that is more fundamental
than changing only DRM's remasking order. [Speculative
Correction](https://arxiv.org/abs/2608.02625) finds that a completed draft can
be a useful editable initialization for the same diffusion model, including
under latency-matched controls; [Training-Free Self-Correction for Multimodal
Masked Diffusion Models](https://arxiv.org/abs/2602.02927) likewise targets the
failure caused by treating early committed tokens as immutable. More directly
for training, [Self-Generated Error Training for Token Editing in Diffusion
Language Models](https://arxiv.org/abs/2606.17175) replaces random vocabulary
corruptions with the model's own fluent draft errors and supervises a second
pass to recover the target. [ReflectDrive-2](https://arxiv.org/abs/2605.04647)
then provides evidence that full decision--draft--reflect policy-gradient
credit can improve editing beyond supervised perturbation recovery in a
discrete diffusion planner.

This is not the existing learned revocable scheduler. The scheduler freezes
DRM's denoiser and learns only which proposed cells to retain or remask. The
new family first asks whether the denoiser itself can revise its own coherent
but wrong grids. Stage A is training-free and compute matched on the post-TTT
checkpoint: compare ordinary 17-NFE decoding with draft-8 plus one completed-
draft scoring call plus refine-8, and ordinary 33-NFE decoding with draft-16
plus score plus refine-16. The scoring and refinement passes must start from
the complete predicted grid rather than from a fully masked canvas.
Test global revision and a label-free local revision mask derived from model
confidence or instability. It must not use the gold query shape; predicted
shape/halt boundaries are the only deployable boundary signal. Report the
whole exact-accuracy/NFE frontier and edit precision: the fraction of edited
wrong cells corrected versus edited correct cells damaged.

Stage B is the preferred first trainable version because ARC support outputs
already provide exact supervision. For each dynamically augmented support
example, make a no-gradient draft, insert the model's own draft tokens into a
partially editable grid, and supervise a second pass back to the gold support
output. Compare it with ordinary random-mask TTT at the same support examples,
optimizer updates, and total model forward calls. Query labels remain excluded.
Use the conjoint-TTT consolidation rule here too: any input-side corruption or
auxiliary reconstruction loss anneals to zero, the final 10% of TTT is clean,
and all AIRV inference receives the uncorrupted input. A gain must survive both
ARC-1.5 hard100 and the full ARC-2 evaluation set, not just the ARC-2 holdout30
screen.

Only if Stage A or B produces a repeatable exact-accuracy gain should Stage C
train the full draft--reflect rollout with ARC reward. Credit both draft and
edit transitions with the final exact/cell support reward, retain a frozen
source KL or SFT anchor, and compare against (1) scheduler-head-only RL and
(2) terminal GRPO without a distinct edit pass at matched rollout NFE and
optimizer updates. The evidence gate prevents this larger arm from displacing
the already serialized post-conjoint queue. If supervised self-generated-error
TTT already captures the benefit, it is the simpler deployable result; full
rollout RL is justified only by additional final-grid exact accuracy or a
better accuracy/NFE frontier.

Stage A is now implemented as an opt-in evaluation path. The first trajectory
emits a complete draft. A separate frozen-model forward is then initialized
from that complete draft and supplies quality logits; only after those logits
are recorded is a label-free random or low-confidence subset of the full 30x30
canvas replaced by MASK. Recurrent scratchpad/ACT state is reset again around
the cleaned canvas, and a separate refinement trajectory regenerates the
selected cells with its timestep range scaled to the editable fraction. The
explicit scoring forward matters: using the final draft-trajectory logits
would score cells from a still-partially-masked context and would not implement
NAVIRA's score--remove--regenerate separation. Scaling the refinement horizon
is also essential because reusing a full-noise first boundary would erase the
draft and reduce the experiment to ordinary decoding. Token-zero cells remain
eligible so an undersized predicted shape can grow without consulting the gold
shape. Evaluation artifacts record the scoring pass, total calls, and edited,
corrected, and damaged cell counts.

The persistent local screen is
`drm_w2048_draft_refine_screen_20260809`, launched by
`scripts/run_local_w2048_draft_refine_screen.sh` after the earlier tau-budget
decoder screen. On the established step-1.6M, 3,500-step dynamic-online-TTT
checkpoint it compares, at AIRV-8, ordinary 17 calls against draft-8 plus one
score plus refine-8 and ordinary 33 calls against draft-16 plus one score plus
refine-16. Each refinement
budget has random-25%, lowest-confidence-25%, and stochastic-confidence-25%
arms at sampling temperatures `{0.05, 0.20}`. Selection is within compute
budget by pass@2, pass@1, pass@5, pass@8, then cell accuracy; only a refinement
arm that beats its ordinary-call control advances to AIRV-32 with a fresh
matched control. The expanded complete suite passes 895 tests. No accuracy
result existed at launch.

The screen is complete.  At AIRV-8 and the 17-call budget,
`draft8_refine8_random25` was the only treatment to clear the prespecified
ordering: versus `ordinary17`, pass@1/pass@2 rose
`7.7778% -> 9.4444%`, pass@5 rose `9.4444% -> 14.4444%`, and pass@8 rose
`11.1111% -> 14.4444%`, although cell accuracy fell
`84.3439% -> 83.9509%`.  Deterministic confidence and both stochastic-
confidence temperatures failed.  No 33-call refinement arm beat
`ordinary33`; the best 16+16 arm tied pass@1/pass@2 and lost at deeper
cutoffs, so spending twice the inference compute did not help.

The fresh matched AIRV-32 confirmation preserves the 8+8 signal:

| 17-call inference | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 | cell | shape |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary 17-step | 6.6667% | 12.2222% | 13.8889% | 15.0000% | 15.0000% | **84.5741%** | 12.0000% |
| Draft-8 + score + random-25% refine-8 | 6.6667% | **13.3333%** | **18.3333%** | **18.3333%** | **18.3333%** | 84.2297% | 12.0000% |

The paired query audit finds no losses at any cutoff.  One already covered
answer moves from rank 6 to rank 2, producing the pass@2 gain; one previously
missing exact answer appears at rank 5, increasing oracle coverage from
9/50 to 10/50.  Mean correct rank among covered answers improves
`2.222 -> 2.100`, while mean unique candidates changes only
`27.14 -> 26.54`.  This is therefore both rank promotion and one genuine
coverage addition, not merely a metric aggregation artifact.  It remains a
small, label-informed holdout30 selection: the task-clustered pass@5 interval
is `[0, 12.2222]` points and sign-flip `p≈0.50`.  Treat it as promising
evidence requiring a prespecified full ARC-1.5 hard100 plus ARC-2 full120
replication, not as a deployable win.  Raw summary and paired diagnostics are
under
`/media/jcole75/8T/arc2026-runs/drm_w2048_draft_refine_screen_20260809/`.
That replication is now materialized as
`scripts/run_local_w2048_draft_refine_fullsuite_confirmation.sh`.  It runs only
the selected 8+score+8 random-25% treatment and ordinary-17 control at the
same 17 calls per view, AIRV-32 seed, checkpoint, and batch size, then emits a
paired task-cluster audit over both full suites.

The prespecified full ARC-1.5 hard100 plus ARC-2 full120 confirmation is now
complete:

| Full-suite 17-call inference | pass@1 | pass@2 | pass@5 | pass@10 | pass@32 | ARC-1.5 p2 | ARC-2 p2 | cell | shape |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary 17-step | 1.3636% | 1.7424% | 2.1212% | 2.8030% | 2.8030% | 0.0000% | 3.1944% | **67.3593%** | 8.7790% |
| Draft-8 + score + random-25% refine-8 | **1.8182%** | **1.9697%** | **2.5000%** | **2.9545%** | **2.9545%** | 0.0000% | **3.6111%** | 66.7690% | **8.8792%** |

The direction from the small screen replicates at every exact cutoff, but the
evidence remains sparse.  At pass@1 there are two gains and no losses; at
pass@2 there are two gains and one loss; at pass@5 there are two gains and no
losses; and at pass@10/32 there is one gain and no losses.  Oracle coverage is
`10/272 -> 11/272`, mean covered-answer rank improves `3.10 -> 2.18`, and mean
correct vote count improves `8.50 -> 9.36`.  The task-clustered pass@2 interval
is `[-0.6818,+1.3636]` points with sign-flip `p=1`, whereas pass@5 is
`[0,+0.9848]` with sign-flip `p≈0.50`.  All exact gains occur on ARC-2; neither
arm solves an ARC-1.5 hard100 query.  Cell accuracy falls by `0.5903` points.
Thus draft/refine is a repeatable, compute-matched candidate-ranking
improvement for this weak checkpoint, not a statistically secure or broad
accuracy win.  It is reasonable as an inference ensemble component, but does
not yet justify full actor RL.  Raw metrics and paired diagnostics are under
`/media/jcole75/8T/arc2026-runs/drm_w2048_draft_refine_fullsuite_confirmation_20260810/`.

The stochastic arms are motivated by
[NAVIRA](https://arxiv.org/abs/2606.06031), which isolates a coupling failure
in revocable masked-diffusion decoding. If one pass both identifies a bad token
and supplies its replacement logits, that bad token still conditions the
purported correction. NAVIRA first scores the current sequence, remasks the
selected positions, and then performs a second forward pass from the cleaned
context. It samples positions without replacement from
`softmax(-quality / temperature)` to avoid repeatedly correcting the same
greedy subset. Our full-draft/refinement path supplies exactly that decoupling
for one whole-answer correction pass; the new selector implements the same
without-replacement rule.

This remains a **NAVIRA-inspired ARC adaptation**, not a paper-faithful
reproduction. DRM uses predictive confidence instead of a jointly trained
PRISM correctness head, and corrects once after a complete trajectory rather
than at every diffusion boundary. If stochastic decoupling wins, the next
causal test should substitute the support-trained revocable scheduler score
while holding the two-pass environment fixed. Only after that should the
scheduler be retrained inside the decoupled environment; otherwise a gain from
removing bad-token context could be incorrectly attributed to RL. If none of
the confidence-based correction arms beats the ordinary compute control, this
branch should wait for a held-out-calibrated cell-correctness head.

Stage B is also implemented and serialized behind Stage A as
`drm_w2048_self_generated_error_ttt_20260809`, with launcher
`scripts/run_local_w2048_self_generated_error_ttt.sh`. At every enabled TTT
update it samples a deterministic 15--75% ordinary DRM mask, runs one
no-gradient draft forward, excludes latent MASK from the predicted vocabulary,
fills the masked positions with those model predictions, and backpropagates a
second pass against the unchanged support target. Unmasked target cells remain
visible, matching the self-generated token-editing formulation rather than
turning the operation into another full generation rollout. The main pass
retains the original timestep and edit-fraction controls, so routing sees how
much of the grid came from the draft even though the filled cells are no longer
literal MASK tokens.

The June-v3 [Progressive Self-Correction
(ProSeCo)](https://arxiv.org/abs/2602.11590) paper sharpens this comparison.
Its training algorithm retains the ordinary masked-denoising loss, takes a
stop-gradient argmax prediction at **every** sequence position, feeds that
fully decoded draft through the same tied model, and adds a second
all-position correction loss. This is materially stronger than the partial
draft above: visible cells can also contain model-generated errors, so the
corrector cannot rely on the clean target outside the sampled MASK subset.
At inference ProSeCo interleaves correction loops with unmasking, allowing
already revealed tokens to change and using the last correction logits for
the next posterior step.

The local screen now includes a separately named `proseco_full_draft` analogue.
Its first masked DRM forward remains loss-bearing; the detached clean-token
argmax over every valid ARC cell becomes a fully visible second-pass state at
the same sampled timestep; and the second forward is supervised back to the
support target. The corresponding `dual_denoise_control` also receives two
loss-bearing forwards but retains the original masked state for the second
one. Thus ProSeCo is not credited merely for doubling supervised gradients.
Because DRM's baseline objective is normalized categorical CE rather than the
paper's continuous-time MDM variational integral, this is an architecture-
appropriate analogue, not a claim of exact loss reproduction.

The original `compute_control` executes the identical no-gradient draft with
the identical sampled mask but discards its predictions; its gradient pass
therefore sees the ordinary MASK corruption. This holds support examples,
optimizer updates, mask realization, and model-forward count fixed. The
initial screen starts every arm from the exact step-1.6M source and compares:

1. ordinary TTT for 1,000 updates (update-matched but half the calls),
2. ordinary TTT for 2,000 updates (total-forward matched),
3. the two-pass discard-draft control for 1,000 updates,
4. partial self-generated-error TTT for 1,000 updates,
5. dual loss-bearing denoising for 1,000 updates, and
6. ProSeCo-style full-draft correction for 1,000 updates.

All arms use batch 12, Adam-atan2, `3e-5` learning rate, 500-step warmup,
identical dynamic online dihedral/color/translation augmentation, and the same
ARC-2 holdout30 support/query separation. AIRV-8 ranks by pass@2, pass@1,
pass@5, pass@8, then cell accuracy. Each treatment is compared only with its
matched causal control; AIRV-32 runs if either treatment wins, and confirmation
includes both treatment/control pairs plus the 2,000-update ordinary forward-
cost control. Training logs additionally expose all-valid draft accuracy,
visible-cell error rate, full-draft activation, and the first denoising loss.
Unit tests cover deterministic mask construction, MASK exclusion, inactive-
schema stability, both causal controls, full-draft construction, custom DRM
state injection, and gradient flow through both real DRM losses. Ordinary
AIRV is the first evaluation: only a repeatable gain justifies implementing
ProSeCo's interleaved correction sampler and then reward-crediting its edit
transitions in Stage C. No Stage-B accuracy result exists yet.

The same scan rejected three tempting but non-incremental additions to the
active queue. [DARE](https://arxiv.org/abs/2604.04215) is a useful unified
dLLM post-training *execution framework*, not a new credit objective; adopting
it would replace tested DRM infrastructure without adding a causal arm.
[Conditional PPO](https://arxiv.org/abs/2603.04790) simplifies likelihoods for
continuous Gaussian diffusion policies in control, whereas DRM has a masked
categorical transition and already records its selected-token action
likelihood exactly. [MBDPO](https://arxiv.org/abs/2605.26282) optimizes action
trajectories inside a learned world model, which does not match supervised ARC
grid transformation. None is queued unless a later project changes those
problem assumptions.

A same-day arXiv rescan initially found no newer directly applicable masked-
language policy objective beyond ERILS above. [Masked
Diffusion Language Models are Strong and Steerable Text-Based World Models for
Agentic RL](https://arxiv.org/abs/2607.16204) uses the diffusion model as a
simulated *environment* for training a separate agent; it does not optimize the
masked denoising policy with ARC rewards. It is therefore evidence for a
different use of bidirectional generation, not another DRM post-TTT arm.

An expanded diffusion/flow search did identify one distinct direct-regression
objective: [GROW](https://arxiv.org/abs/2608.03215). Given a group of fresh
on-policy samples, GROW standardizes reward within the group and uses the
resulting signed, zero-mean advantage to weight the ordinary flow-matching
regression. Unlike positive exponential reward weighting, this removes the
group-common self-imitation term and leaves reward contrast. Because negative
weights can make squared regression unbounded, the paper anchors the updated
velocity to a frozen reference with a same-state Wasserstein-2 penalty.

The staged DRM arm is explicitly a **categorical GROW adaptation**, not a
paper-faithful continuous-flow implementation. It forward-masks sampled final
ARC grids at three uniformly drawn diffusion times, applies signed generalized
group advantage to masked-completion cross-entropy, and adds current-to-frozen-
source KL on the same masked cells. Query targets do not enter the update: the
supervised action is the model's own sampled completion and correctness enters
only through support-set verifier reward. Position and entropy losses are zero,
policy epochs are one, and every other credit auxiliary is rejected so the
objective remains identifiable. The common support SFT coefficient `0.25` is
retained to match existing DRM RL arms; this is an additional controlled ARC
adaptation relative to the paper.

Since continuous W2 and categorical KL scales are not transferable, the pilot
prespecifies frozen-reference coefficients `0.01`, `0.025`, and `0.1`, all at
200 updates with group four, two online augmentation views, prompt batch eight,
Adam-atan2 `1e-6`, and identical seeds. Each arm is checked at 25/50/100/200
with random AIRV-32; the lexicographic winner receives random and confidence
AIRV-32/128 confirmation. The comparison against DGA's positive Gibbs weights
tests the paper's central signed-versus-positive claim in the closest existing
DRM control. Focused local RL validation passes (`125 passed`) and the complete
local DRM suite passes (`797 passed`); direct remote
GROW tests pass, and local/remote source hashes match. The persistent launcher
and watchdog are `scripts/run_gh200_w2048_grow_rl.sh` and
`scripts/monitor_w2048_grow_rl_queue.sh`; they wait for
`LIFT_INSPIRED_TTT_COMPLETE`, so this work cannot contend with the conjoint or
existing RL queue. Intended run:
`runs/drm_w2048_step1600k_ttt5k_grow_rl_20260809/`.

## Width-2048 Step-1.6M Post-TTT Study, 2026-08-08

**Status:** the complete random/confidence AIRV-32/128 matrix, matched AdamW
screen, token-exact screen, independent training-seed replication, and
full-suite transfer diagnostic are available. Matched conjoint pretraining is
active; proper full-suite TTT evaluation and further credit/optimization arms
are queued persistently behind it.

This study forks the exact in-trajectory EMA snapshot at TTT step 5,000 from
the selected width-2048 step-1.6M dynamic-online trajectory. The fixed
ARC-AGI-2 holdout has 30 tasks and 50 query outputs. Training uses support-only
data, training seed `820081`, Adam-atan2 at `1e-6` with no warmup, eight
prompts, two coupled online views, four rollouts per view, four retained
gradient boundaries, and an SFT coefficient of `0.25`. Thus each update draws
64 logical trajectories. Evaluation uses batch 192 and an explicit seed of
`20260808`.

The combined arm adds local and cross-view generalized advantages with
coefficient 1.0 each. The local-only arm disables the cross-view advantage.
AIRV-32 selected combined step 200 by pass@2, pass@1, pass@5, pass@10, then
cell accuracy.

| Remasking | Views | Arm | p@1 | p@2 | p@5 | p@10 | p@max |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| random | 32 | control | 13.89% | 17.22% | 17.22% | 18.33% | 18.33% |
| random | 32 | combined RL step 200 | 13.89% | 17.22% | **18.33%** | 18.33% | 18.33% |
| random | 128 | control | **17.22%** | 17.22% | **18.33%** | 18.33% | 18.33% |
| random | 128 | combined RL step 200 | 13.89% | 17.22% | 17.22% | 18.33% | 18.33% |
| confidence | 32 | control | 13.89% | 17.22% | 17.22% | 18.33% | 18.33% |
| confidence | 32 | combined RL step 200 | 13.89% | **18.33%** | **18.33%** | 18.33% | 18.33% |
| confidence | 128 | control | **17.22%** | 17.22% | **18.33%** | 18.33% | 18.33% |
| confidence | 128 | combined RL step 200 | **17.22%** | 17.22% | 17.22% | 18.33% | 18.33% |

The random AIRV-32 pass@5 gain does not replicate at AIRV-128. Confidence
AIRV-32 is more encouraging: RL gains 1.11 points at pass@2 and pass@5 without
reducing pass@1 or oracle coverage. Per-query diagnostics localize the entire
change to `b6f77b65`, query 0, which is one of three queries in its task. The
same correct prediction hash exists under both models; it moves from rank 6 to
rank 2, its vote count rises from 2 to 3, and its mean candidate score rises
from `0.5283` to `0.6231`. Mean unique candidates per query do not collapse
(`25.34` control versus `25.50` RL). Thus this is candidate promotion rather
than added oracle coverage. This is the expected direction if policy training improves
confidence-based commitment ordering, but the larger-view confirmation does
not support a robust exact-match gain. At confidence AIRV-128, both arms cover
the same 10 of 50 queries and tie at pass@1, pass@2, pass@10, and pass@128;
RL loses 1.11 points at pass@5. The same `b6f77b65` answer is rank 3 under the
control and rank 6 under RL, reversing the AIRV-32 promotion. Mean unique
candidates change only from `90.06` to `89.42`, so this is not candidate
collapse. Mean correct rank among covered queries worsens from `1.2` to `1.5`.

The honest conclusion from this seed is therefore narrower than the AIRV-32
headline: generalized RL can materially reorder an already-present correct
candidate, and cell accuracy improves slightly at both 32 and 128 views, but
the exact-rank effect is unstable as inference compute changes. Treat the
AIRV-32 top-2 gain as a hypothesis, not a confirmed improvement. The
prespecified second training seed and token-exact arm are required before
claiming benefit.

Optimizer-control provenance: an initial AdamW attempt accidentally used
training seed `20260808` and reached step 25 before the mismatch was detected.
It is quarantined as `adamw_invalid_seed20260808_20260809T0411Z` and must not
enter optimizer comparisons. The replacement uses the original arm's exact
source config and training seed `820081`; its step-1 reward, exact fraction,
cell fraction, active groups, and gradient norm match the Adam-atan2 arm,
confirming matched trajectories before the first optimizer update.
At the valid step-25 checkpoints, all 29 model tensors and 103,392,099
floating-point parameters align by name. AdamW's update has RMS `6.124e-6`
versus `5.463e-6` for Adam-atan2 (1.12x), while the two update vectors have
cosine `0.480`. The optimizer arm is therefore both source-matched and already
exploring a materially different parameter-space direction.
The materialized training configs differ only in optimizer, run/checkpoint
identity, and retained-checkpoint count; all model, data, seed, schedule, and
RL-objective fields match.

### Matched AdamW optimizer screen

The corrected AdamW run completed all 200 updates and all eight fixed-seed
random AIRV-32 milestone evaluations. Values are task-weighted ARC scores.

| RL step | p@1 | p@2 | p@5 | p@10 | p@32 | cell accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 13.89% | 17.22% | 17.22% | 18.33% | 18.33% | 84.342% |
| 50 | 13.89% | 13.89% | 17.22% | 17.22% | 18.33% | 84.332% |
| 75 | 13.89% | 17.22% | 17.22% | 18.33% | 18.33% | 84.428% |
| 100 | 13.89% | 13.89% | 18.33% | 18.33% | 18.33% | 84.376% |
| **125** | 13.89% | **18.33%** | **18.33%** | 18.33% | 18.33% | 84.379% |
| 150 | 13.89% | 17.22% | 17.22% | 17.22% | 18.33% | 84.380% |
| 175 | 13.89% | 17.22% | 17.22% | 18.33% | 18.33% | 84.396% |
| 200 | 13.89% | 17.22% | 17.22% | 18.33% | 18.33% | 84.394% |

Step 125 wins the prespecified pass@2, pass@1, pass@5, pass@10, then cell
ordering and is the overall optimizer winner over Adam-atan2 step 200. It
moves `b6f77b65`, query 0, from control rank 6 to rank 2. Oracle coverage is
unchanged at 10 of 50 queries; mean unique candidates are `25.42` control and
`25.40` AdamW. Mean correct rank among covered queries improves from `1.6` to
`1.2`, with small increases in correct-candidate votes and scores. This is the
same borderline solution previously promoted only under confidence remasking,
now promoted under ordinary random AIRV.

The effect is nevertheless checkpoint-narrow: no other AdamW milestone gains
pass@2, and later steps revert to the control ranking. Treat step 125 as the
selected hypothesis for full-benchmark transfer, not as evidence of a broad
monotonic optimizer advantage. Artifacts are `optimizer_summary.json`,
`winner.json`, and `diagnostics/control_vs_adamw_step125_airv32.json` under
`runs/drm_w2048_step1600k_ttt5k_rl_adamw_full_eval_20260808/`.

A label-blind self-ensemble of the control, Adam-atan2 step 200, and AdamW
step 125 retained candidate pools gives `13.89 / 18.33 / 18.33 / 18.33 /
18.33%` at pass@1/2/5/10/32 for equal-source vote, reciprocal-rank fusion,
and the other tested source-balanced rules. This preserves AdamW's pass@2
gain but does not exceed the best single checkpoint. The oracle union is also
only `18.33%`: all three sources eventually cover the same 10 of 50 queries,
and AdamW contributes the sole source-unique pass@2 hit. Despite that identical
oracle coverage, the retained pools are meaningfully different (mean pairwise
candidate-set Jaccard `0.25` to `0.30`, same top-1 only `52%` to `60%`). Thus
these nearby checkpoints provide sampling diversity but not new solution
coverage on this holdout. This diagnostic ranks only retained candidates
(17--19 of 50 pools are truncated at the 32-candidate materialization limit),
so it is evidence about rank fusion rather than a directly deployable
submission. Artifact:
`diagnostics/control_atan2_adamw_holdout30_ensemble.json` in the same run.

### Full-suite transfer from the holdout30-adapted checkpoint

The fixed random AIRV-32 transfer evaluation contains all 100 ARC-1.5 hard
tasks and all 120 ARC-AGI-2 evaluation tasks (272 query outputs and 8,976
canonical/augmented views). It applies the holdout30-TTT control and its two RL
forks directly, without additional TTT on the larger suites. Values below are
task-weighted exact scores.

| Checkpoint | ARC-1.5 p@1 | p@2 | p@32 | ARC-2 p@1 | p@2 | p@32 | cell | shape |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| holdout30-TTT control | 0.00% | 0.00% | 0.00% | 3.06% | 4.58% | 4.58% | 65.917% | 8.824% |
| Adam-atan2 RL step 200 | 0.00% | 0.00% | 0.00% | **3.89%** | 4.58% | 4.58% | 65.925% | 8.623% |
| AdamW RL step 125 | 0.00% | 0.00% | 0.00% | 3.47% | 4.58% | 4.58% | **65.927%** | **9.303%** |

Both RL forks improve ARC-2 pass@1, with Adam-atan2 best by `+0.83` points
and AdamW intermediate at `+0.42`. Neither changes pass@2 or oracle coverage,
so this is again candidate promotion rather than discovery of new correct
solutions. AdamW's holdout30 pass@2 advantage does not transfer; the broader
ranking result favors Adam-atan2. The tiny cell changes and mixed shape results
are secondary to exact ranking.

This is deliberately a transfer diagnostic, not the requested proper
full-dataset adaptation result. The source checkpoint saw TTT only on ARC-2
holdout30, which plausibly explains zero ARC-1.5 exact matches and the ARC-2
pass@2 numerator matching the earlier holdout coverage. The queued conjoint
study separately performs 100,000-example dynamic-online TTT using support
pairs from the complete ARC-1.5/ARC-2 suite before evaluation. Artifact:
`runs/drm_w2048_step1600k_ttt5k_rl_adamw_full_eval_20260808/full_benchmark_summary.json`.

Artifacts:

- launcher: `scripts/run_gh200_w2048_step1600k_ttt5k_rl_improvement.sh`;
- run: `runs/drm_w2048_step1600k_ttt5k_rl_improvement_20260808/`;
- AIRV-32 selection: `airv32_summary.json` and `winner.json`;
- complete matrix: `final_summary.json`;
- confidence AIRV-128 rank analysis:
  `diagnostics/confidence_control_vs_combined_airv128.json`.

### Token-exact GRPO follow-up

The next arm adds dense terminal credit without replacing whole-grid reward.
For every valid target cell, final candidate correctness is normalized across
the four rollouts in its prompt/view group. Cells where all candidates agree
receive zero advantage; padding is excluded. At each replayed denoising
boundary, only sampled token log-probabilities for positions committed at that
boundary receive this auxiliary credit. The scalar terminal advantage still
trains whole-trajectory token probability and Plackett-Luce position choice.

The initial matched coefficient is `0.5`; coefficient zero executes the prior
objective. The implementation is in `models/drm_rl.py` and
`train_drm_rl.py`, with launcher
`scripts/run_gh200_w2048_token_exact_rl.sh`. This directly tests the proposed
"up to one correctness bit per token" idea while retaining exact-grid and
generalization objectives.

The coefficient-0.5 screen completed 200 updates and all eight fixed-seed
random AIRV-32 evaluations. Values are task-weighted ARC scores.

| RL step | p@1 | p@2 | p@5 | p@10 | p@32 | cell accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 13.89% | 17.22% | 17.22% | 17.22% | 18.33% | 84.413% |
| 50 | 13.89% | 17.22% | 17.22% | 17.22% | 18.33% | 84.418% |
| 75 | 13.89% | 13.89% | 17.22% | 17.22% | 17.22% | 84.428% |
| 100 | 13.89% | 13.89% | 17.22% | 17.22% | 17.22% | 84.422% |
| 125 | 13.89% | 17.22% | 17.22% | 17.22% | 17.22% | 84.470% |
| 150 | 13.89% | 17.22% | 17.22% | 17.22% | 17.22% | 84.508% |
| 175 | 13.89% | 17.22% | 17.22% | 17.22% | 17.22% | 84.478% |
| **200** | 13.89% | 17.22% | 17.22% | 17.22% | 17.22% | **84.523%** |

The matched control is `13.89 / 17.22 / 17.22 / 18.33 / 18.33%` with
`84.407%` cell accuracy, while scalar Adam-atan2 step 200 is
`13.89 / 17.22 / 18.33 / 18.33 / 18.33%` with `84.492%` cell accuracy and
AdamW step 125 is `13.89 / 18.33 / 18.33 / 18.33 / 18.33%`. Token-exact
credit therefore produces the clearest dense-metric movement of this screen
(`+0.116` cell-accuracy points at step 200 versus control), but it does not
convert that movement into exact-grid gains. It loses the control's pass@10
candidate at every milestone, and after step 50 it also loses the pass@32
candidate. The result argues against coefficient `0.5` as the next default:
the dense objective is learnable, but it is strong enough to trade away the
whole-grid ranking objective. If revisited, test a much smaller coefficient
(`0.05` or `0.1`) or gate dense credit to near-correct trajectories; do not
scale this exact setting merely because its cell score rises.

Training telemetry supports that interpretation. Under matched trajectories,
token-exact credit increased mean exact rollout fraction by about `0.60`
points and mean cell correctness by `0.038` points across the 200 training
updates, but increased mean gradient norm from about `1.39` to `2.17`.
Held-out AIRV exact ranking did not inherit the training-side improvement.
The authoritative artifact is
`runs/drm_w2048_step1600k_ttt5k_token_exact_rl_20260808/summary.json`.

Candidate-level diagnostics make the failure mode more specific. The control
covers 10 of 50 queries, while token-exact step 200 covers 9. The sole lost
answer is again `b6f77b65`, query 0: it is rank 6 with two votes under the
control and absent from the retained token-exact pool. Conversely, among the
nine still-covered queries, mean correct-answer rank improves from `1.6` to
`1.11`, mean votes rise from `12.9` to `15.11`, and mean score rises from
`0.735` to `0.837`. Mean unique candidates falls modestly from `25.42` to
`24.82`. Thus the dense reward primarily sharpens confidence around solutions
the model already solves, while deleting the one marginal correct mode; it is
not simply failing to learn. Artifact:
`control_vs_step200_candidate_ranks.json` in the token-exact run directory.

This token-local formulation also has a direct diffusion-RL precedent in
[Pixel-wise Policy Optimisation](https://arxiv.org/abs/2404.04356). PXPO
multiplies each pixel's transition log-probability gradient by feedback for
that same pixel, explicitly removing the global reward cross-talk present in
DDPO. DRM's token-exact auxiliary applies the corresponding categorical-grid
construction more conservatively: exact cell correctness is normalized within
each prompt/view rollout group, padding is excluded, and credit is attached
only to the sampled categorical action when that cell was committed. The
paper therefore supports the *local credit assignment* principle, but does
not overturn our empirical result. At coefficient `0.5`, localized credit
made covered correct modes sharper while deleting a marginal correct mode.
The next valid test is conflict-controlled dense credit—a `0.05/0.1` screen or
near-correct-only gating—rather than repeating the already negative `0.5`
arm. A gradient-surgery variant is a later option if diagnostics show the
dense and exact-grid policy gradients have consistently negative cosine, but
it should first be justified by measuring that conflict on fixed rollouts.
The trainer now logs the cheaper precursor on every token-exact replay:
local/global advantage-vector cosine, sign-agreement fraction, sign-conflict
fraction, and active selected-action count. These are explicitly credit-vector
diagnostics rather than gradient-cosine claims; they add no model pass and
cannot change the update. Five focused utility/replay tests pass. Promote an
actual two-backward gradient-cosine or PCGrad experiment only if this proxy is
persistently negative at the otherwise best small coefficient.

That next screen is now executable in
`scripts/run_gh200_w2048_token_exact_small_conflict_screen.sh`. It reuses the
factorial's prespecified matched-control post-TTT source and scalar AdamW-125
arm, then changes only cell-local credit: coefficient `0.05`, coefficient
`0.10`, coefficient `0.10` restricted to candidates with at least `0.98`
valid-cell accuracy, and coefficient `0.10` held through 50% of training then
linearly annealed to zero by 80%. The last arm leaves a 20% scalar-only
consolidation tail. It tests whether local credit is useful for early shaping
but conflicts with the deployed whole-grid objective near the final
checkpoint; fixed `0.10` remains its matched control. All arms retain the same
758 official support rows, dynamic online complete augmentation, two views,
group four, SFT anchor, seed, and full ARC-1.5 hard100 plus ARC-2 AIRV-32
evaluation over 272 queries. The threshold and schedule endpoints are persisted
in `rl_run.json`; default
endpoints `1.0/1.0` preserve the historical fixed token-exact objective
exactly. W&B records the anneal scale and effective coefficient every update.
The launcher is now persistently serialized after the joined self-reset
diagnostic, which itself waits for the full conjoint evaluation and both major
post-factorial branches. This gives the screen one terminal queue position
without racing an existing worker for the GH200. The monitor also waits for an
actually idle CUDA process table before launch. The expanded RL and launcher
suite passes 248 tests locally and in the isolated GH200 checkout.

Two follow-up sources do not justify widening that screen. [In Defense of
Unitary Scalarization](https://arxiv.org/abs/2201.04122) reports that tuned
weighted sums plus ordinary stabilization match or outperform substantially
more expensive per-objective gradient methods across supervised and RL
settings. That is not proof for DRM, but it supports testing `0.05/0.10` and
measuring conflict before paying for two backward passes or PCGrad. The newer
[Diffusion Policy with Behavioral Advantage
Correction](https://arxiv.org/abs/2608.02332) addresses offline-control
Q-function bias and behavior-policy transition mismatch. DRM post-training is
fresh on-policy generation with an exact terminal verifier, not offline
environmental control with a learned Bellman critic; importing DPBAC would add
two Q networks and a behavior critic without targeting the observed
cell-credit/coverage tradeoff. It is therefore recorded as non-transferable
for the current experiment rather than queued.

A separate 2026 source check strengthens the decision to preserve random
remasking as the primary AIRV path. [Re-evaluating Confidence Remasking in
Masked Diffusion Language Models](https://arxiv.org/abs/2606.12232) finds that
post-hoc confidence remasking supplies little benefit over a strong
confidence-unmasking baseline at ordinary decoding granularity and can reduce
diversity under stochastic decoding. DRM already permits revision rather than
using a monotone mask-only sampler, so this is not a direct negative result for
our architecture. It is nevertheless the same failure mode seen in prior DRM
candidate pools: confidence can sharpen common modes while losing rarer useful
answers. No redundant confidence-only GPU arm is added. Full evaluations must
continue to use random remasking as the primary path and report
unique-candidate count, pass@max coverage, correct-answer rank, and vote
concentration. Any matched remasking ablation must report random versus
confidence directly; a pass@2 gain with lower pass@max remains a failed
promotion gate.

### Conditional look-back correctness head

[BackPlay](https://arxiv.org/abs/2601.06428) identifies a useful causal
follow-up to the queued RemeDi confidence precursor. Both freeze the deployed
denoiser and train only a per-cell correctness head, but the training states
differ materially. The current DRM RemeDi adaptation independently masks cells
and inserts guaranteed-wrong random colors at one noise level. BackPlay instead
takes predictions made by the frozen model at an earlier, more corrupted state
and injects them into a later, richer-context state. The head therefore learns
whether a previously plausible commitment is still consistent after more of
the grid has been revealed.

For ARC, preregister a matched `synthetic RemeDi` versus `look-back` head-only
comparison only after the current RemeDi calibration result exists. The
look-back data path is now implemented behind an explicit
`--artifact-source lookback` option, while `uniform_remedi` remains the default.
It uses exactly nested absorbing masks, frozen-model categorical proposals,
the paper's top-confidence budget `ceil(valid_output_cells * delta)`, and
visible-only BCE; tests cover nesting, padding exclusion, proposal ranking,
invalid-state rejection, and the complete trainer collection contract. The
staged `scripts/run_gh200_w2048_backplay_confidence.sh` is deliberately not a
live waiter. It uses the same frozen checkpoint, whole-task split, 500 head
steps, batch 16, AdamW `3e-4`, seed, and 64-prompt holdout as RemeDi. It
promotes to a later compute-matched AIRV comparison only if it passes all
label-free baseline gates and strictly improves both held-out AUC and Brier
over RemeDi without reducing one-cell error recall. Draw
`t_early > t_late`; run the frozen DRM at `t_early`; sample its visible color
predictions; transplant those values into the corresponding visible cells of
the `t_late` state; and train BCE against exact support-output cell correctness.
Do not update the DRM, do not open query labels, and preserve whole-task
support holdout, dynamic online D4/color/translation augmentation, head width,
optimizer steps, learning rate, and inference candidate budget. Report AUC,
Brier, one-cell error recall/precision, and calibration separately for
transplanted mistakes versus ordinary visible cells. Before any AIRV run,
require the look-back head to beat current token confidence, margin, entropy,
and the matched synthetic-RemeDi head on the held-out support tasks.

This is not another solver-RL objective. Its only licensed RL use is as a
stopped prior for the existing residual remasking scheduler after the head-only
calibration and compute-matched inference gates pass. It is not queued now:
the current RemeDi result determines whether real model-error states solve an
observed calibration failure or merely duplicate an already successful head.

### Independent scalar-RL training-seed replication

The prespecified replication completed all 200 updates with training seed
`20260809`, while retaining evaluation seed `20260808` and every other setting
from the original scalar generalized-RL arm. Values are task-weighted scores.

| Views | Arm | p@1 | p@2 | p@5 | p@10 | p@max | cell |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | control | 13.89% | 17.22% | 17.22% | 18.33% | 18.33% | 84.417% |
| 32 | original seed `820081` | 13.89% | **18.33%** | **18.33%** | 18.33% | 18.33% | 84.504% |
| 32 | replication seed `20260809` | 13.89% | 17.22% | 17.22% | 18.33% | 18.33% | 84.419% |
| 128 | control | **17.22%** | 17.22% | **18.33%** | 18.33% | 18.33% | 84.337% |
| 128 | original seed `820081` | **17.22%** | 17.22% | 17.22% | 18.33% | 18.33% | 84.380% |
| 128 | replication seed `20260809` | 13.89% | **18.33%** | **18.33%** | 18.33% | 18.33% | **84.437%** |

The original AIRV-32 pass@2 gain does not replicate: the second seed exactly
matches control at every pass threshold. At AIRV-128 the second seed does move
`b6f77b65`, query 0, from rank 3 to rank 2 (`11` to `13` votes; mean score
`0.5793` to `0.6321`), but simultaneously moves `8f215267`, query 0, from rank
1 to rank 2 (`21` to `17` votes). This produces `+1.11` points at pass@2 but
`-3.33` points at pass@1. Oracle coverage stays 10 of 50 and mean correct rank
stays `1.2`; mean unique candidates changes only from `90.06` to `89.40`.

The AIRV-32 candidate pool shows the same sub-threshold tendency without an
exact-rank change. Mean correct-candidate score increases from `0.7312` to
`0.7608`, and the borderline `b6f77b65` candidate increases from `0.5283` to
`0.5777`, but remains rank 6 with two votes. Mean correct rank remains `1.6`,
mean correct votes remain `13.1`, oracle coverage remains 10, and mean unique
candidates slightly increases from `25.34` to `25.58`.

Training telemetry rules out a failed or collapsed replication. Across all
200 updates, original versus replication mean reward is `1.8769` versus
`1.8855`, exact rollout fraction is `0.5474` versus `0.5495`, cell correctness
is `0.99311` versus `0.99370`, and unique fraction is `0.9992` versus `0.9993`.
The replication has somewhat larger gradients (`1.65` versus `1.39`) and
entropy (`0.332` versus `0.308`) but remains stable.

The two-seed conclusion is therefore that scalar generalized RL consistently
changes confidence and candidate ordering, sometimes promoting the known
borderline solution, but it does **not** yet provide a robust Pareto
improvement. No tested endpoint improves top-2 across both inference budgets
without either failing to replicate or sacrificing another early-rank metric.
This supports proceeding with progress credit and clipped rollout reuse rather
than scaling the identical one-update objective. Authoritative artifacts are
`summary.json`, `candidate_rank_comparison_airv32.json`, and
`candidate_rank_comparison_airv128.json` under
`runs/drm_w2048_step1600k_ttt5k_confidence_rl_replication_20260809/`.

### Reward-guided inference search: distinct future direction

Three inference-time diffusion papers point to a direction that is not covered
by the current training queue. [Dynamic Search for Diffusion
(DSearch)](https://arxiv.org/abs/2503.02039) treats partial denoising states as
a search tree, estimates intermediate rewards, and adapts beam width and
lookahead with noise level. [Iterative Reward-Guided Refinement
(IterRef)](https://arxiv.org/abs/2511.05562) repeatedly noising and denoising
candidate states within a Multiple-Try Metropolis construction rather than
accepting one irreversible denoising pass. [LiDAR
sampling](https://arxiv.org/abs/2602.03211) estimates expected future reward
from lookahead marginal samples without differentiating through the reward.

The important ARC limitation is that exact query correctness is unavailable at
deployment. These methods therefore cannot be transferred by silently using
held-out query labels as a reward. A deployable DRM analogue would search over
partial AIRV candidates using only a prespecified label-free score: support-
pair reconstruction under the inferred transformation, candidate consensus,
the frozen path critic if it generalizes from support to query states, or a
calibrated combination of these. Query labels may be used only for post-hoc
evaluation of the search policy.

[Locally Confident, Globally Stuck](https://arxiv.org/abs/2604.00375) sharpens
this proposal. It reports that random-order decoding preserves exploration but
hurts single-sample quality, whereas low-confidence remasking improves local
quality while collapsing multi-sample diversity; an independent
Metropolis--Hastings sampler improves the tradeoff. That is a close qualitative
match to DRM's frequent oracle-coverage gains without p2 promotion. A
deployable ARC version should retain independent random-remasking AIRV proposals
and accept/reject complete candidates with a fixed label-free energy, initially
the canonical-view geometric-product log score plus a support-calibrated shape
term. For target `q(x) exp(beta S(x))` with proposals from the native DRM
distribution `q`, the unknown proposal density cancels and acceptance is
`min(1, exp(beta * (S_new-S_old)))`. Run several short independent chains so a
single early state cannot monopolize both submitted answers. Tune `beta`, chain
count, and burn-in only on official-support pseudoqueries, then compare random,
historical confidence, running confidence, and MH at exactly matched model
forward counts on the 220-task full suite. Query correctness must never enter
acceptance or hyperparameter selection. This follows the already implemented
view-product readout; it is not another free-running GPU waiter.

The first offline mechanism check is complete and rejects the obvious existing
energy. A deterministic, label-blind independent-MH reranker now consumes
aggregated AIRV candidate diagnostics, proposes candidates proportional to
their empirical vote counts, standardizes the requested score under that
proposal distribution, and records both finite-chain samples and the exact
tilted target. Eight focused tests verify determinism, beta-zero recovery of
the proposal, high-beta promotion, and invariance to flipped `is_correct` /
`correct_rank` fields; label-derived score names fail closed. On the fixed
ordinary-control full-suite AIRV-32 pool, one non-tuned `beta=1` run using the
historical candidate `mean_score` changes 185/272 sampled top-two lists and
moves raw query hits `31/35 -> 18/24` at rank 1/2. The exactly computed tilted
ranking changes 106/272 and reaches only `18/21`, proving the failure is the
energy rather than finite-chain mixing (mean acceptance `0.4868`, mean TV to
the exact target `0.1353`). Therefore `mean_score` is rejected and no MH GPU
arm is queued. The next eligible energy remains the not-yet-completed
canonical view-product score plus independently support-calibrated shape term.
Artifact:
`/media/jcole75/8T/arc2026-runs/drm_w2048_mh_reranker_diagnostic_20260811/control_beta1.json`.

[Entropy-Aware Reward Guidance (EntRGi)](https://arxiv.org/abs/2602.05000)
adds a differentiable alternative to branch-and-rank search. At every masked
position it interpolates between the expected soft token embedding and a
straight-through sampled hard embedding. The interpolation weight is normalized
token entropy: confident predictions expose the reward model to a more useful
continuous relaxation, while uncertain predictions remain closer to in-
vocabulary hard embeddings. A small number of inner gradient-ascent steps
updates the denoiser logits, not its parameters, before the next tokens are
sampled. The paper then self-distills these reward-guided completions under the
current diffusion model; its RGRL update is likelihood training on guided
samples rather than a scalar group-policy-gradient update.

For DRM this becomes viable only after a frozen support-trained correctness
critic passes a genuinely held-out whole-task gate. Exact query correctness is
not differentiable and remains unavailable at deployment, so it cannot be used
as the guidance reward. The current path critic is **not** directly suitable:
`path_state_features` and every feature-pool-bank output are explicitly
detached, and almost all of each feature vector is the pooled 2048-dimensional
recurrent latent. Updating an already-produced token-logit tensor, as EntRGi
does, cannot change that latent. Removing only the final detach would leave
gradient through nine global confidence/entropy/stability scalars, not a
faithful spatial token-reward gradient.

A valid DRM EntRGi adaptation therefore needs a separate guidance critic that
is trained on support outputs but consumes relaxed **per-cell** token
distributions or their expected color embeddings. The frozen critic can also
receive query-input/support context, but its reward gradient must reach every
currently masked categorical distribution without target labels. This avoids
the language paper's tokenizer mismatch because DRM and its critic share the
13-token ARC vocabulary. Keep the existing detached path critic unchanged for
ranking and calibration; do not silently make its training buffers retain a
model graph.

Do not queue EntRGi merely because pooled exact AUC is high. The current
terminal path-critic calibration improved exact AUC but missed the
preregistered recall-margin gate; the nested whole-task feature-pool screen is
the next authoritative test for **ranking**, not a proof of differentiable
guidance. If that outer confirmation passes, train the per-cell relaxed-input
critic on the same nested whole-task roles and first measure whether its
support-only reward gradient points toward the known correct color more often
than chance at masked cells. Only a positive outer-holdout gradient-alignment
gate licenses a zero-DRM-update diagnostic with `0/1/3` frozen-critic logit-
gradient steps and fixed DRM forward count. Report guided versus unguided
support exact, cell accuracy, entropy, critic score, critic-score/exact
calibration, and gradient-induced invalid-color or shape failures. Open a full
ARC-1.5 hard100 plus ARC-2 full120 AIRV comparison only if guidance improves
exact support outcomes rather than merely its own critic score. Only then
consider RGRL-style self-distillation of guided trajectories, with an unguided
self-distillation control and identical optimizer/SFT budget. This order tests
gradient usefulness and reward hacking before allowing the critic to alter
solver weights.

This remains distinct from the learned revocable scheduler. The scheduler
chooses which cells to commit inside one trajectory; DSearch-style AIRV would
allocate a fixed NFE budget across multiple partial candidate branches and
occasionally re-noise a low-scoring branch. The first defensible experiment is
a no-training replay study on saved trajectories: compare ordinary random
AIRV, fixed-width lookahead, and dynamic-width lookahead at identical total
model calls, then measure both exact pass@K and the label-free score's rank
correlation with correctness. Do not queue a full GPU run unless the surrogate
has positive held-out rank correlation and the accounting proves identical
NFE. This avoids spending compute on an oracle-only search method.

Two additional masked-diffusion results sharpen this inference proposal.
[Lookahead Unmasking (LookUM)](https://arxiv.org/abs/2511.05563) proposes only
two or three unmasking paths, scores their accumulated uncertainty, and uses
importance sampling to select a path without an external reward model.
[Energy-Guided Test-Time Scaling (ETS)](https://arxiv.org/abs/2601.21484)
estimates the energy correction to an RL-aligned masked-model policy with
online Monte Carlo rather than weight updates. For ARC, neither method makes
query correctness available: the admissible energy remains a frozen,
support-calibrated quantity such as accumulated trajectory uncertainty,
support reconstruction, or a quality head that passes held-out calibration.
The smallest new experiment is therefore a matched-NFE three-path replay gate,
not another solver update. Log the uncertainty integral at every denoising
boundary, choose among three paths without labels, and compare with three
ordinary independent paths. Promote it to full AIRV only if the label-free
path choice beats random selection on held-out support transformations and the
NFE ledger is exactly equal.

The bounded gate is now executable as
`scripts/analyze_drm_three_path_uncertainty.py`, launched by
`scripts/run_local_w2048_three_path_uncertainty.sh`. It freezes the established
step-1.6M plus 3,500-step-TTT width-2048 source, makes no model updates, and
draws exactly three stochastic trajectories for each of 96 dynamically and
completely augmented support prompts from a deterministic whole-task holdout.
Its label-free selector minimizes the sum, over denoising boundaries, of the
mean 30-by-30 token-distribution entropy. Trajectories retain the established
sampling temperature `0.05`, while verifier entropy is computed separately
from the model distribution at temperature `1.0`; using the sharpened sampling
distribution as a verifier would artificially collapse uncertainty. This is a
cheap completed-path gate inspired by LookUM, not its more expensive
per-boundary one-step lookahead/importance-sampling algorithm. Labels are opened only afterward to
report random-path expected accuracy, lowest-uncertainty accuracy, a
highest-behavior-likelihood baseline, oracle-of-three headroom, cell accuracy,
and the ROC AUC of negative cumulative entropy for exact correctness.

The promotion rule was fixed before seeing results: at least 10 mixed groups,
at least `+0.02` global exact accuracy over random selection, at least `+0.10`
exact accuracy over random within mixed groups, and trajectory correctness AUC
at least `0.55`. Because multiple online views of one ARC task are correlated,
the finalized pre-outcome rule additionally requires at least five held-out
tasks and positive lower bounds from deterministic 90% whole-task
cluster-bootstrap intervals for both global and mixed-group exact gains. Tasks,
not augmented prompts, are weighted equally. The launcher waits for the
structured group-leaveout quality diagnostic and an idle local GPU, so this
adds no queue collision. Ten focused tests cover successful and failed gates,
oracle accounting, independence from the likelihood baseline, the exact
three-path contract, task-cluster resampling, provenance fields, and serialized
launcher behavior. This is queued work, not a result; failure of the gate
should end the branch rather than trigger a full AIRV run.

Other newly reviewed work does not justify another arm. [MDPO and Running
Confidence Remasking](https://arxiv.org/abs/2508.13148) emphasize progressive
inference-state training and revisable confidence; DRM's current RL already
generates on-policy trajectories, records the exact recurrent boundary state,
and replays that state, while the revocable-scheduler line tests the remasking
component. [Consistency Trajectory GRPO](https://arxiv.org/abs/2509.23924)
likewise targets rollout/optimization trajectory mismatch; using its name for
our existing exact-state replay would add no new causal factor. Finally,
[dynamic CFG control](https://arxiv.org/abs/2605.07701) learns a per-step
guidance scale, but DRM has no matched conditional/unconditional CFG pair. A
future support-guidance analogue would require independently calibrated
support-on and support-ablated logits before policy learning and is lower
priority than the three-path uncertainty gate.

#### Label-free surrogate replay gate, 2026-08-09

The first no-training gate is complete on eight saved width-2048 candidate
pools: checkpoints 1.45M, 1.525M, 1.575M, and 1.6M, each at AIRV-32 and
AIRV-128 after matched dynamic-online TTT. Four pre-specified policies were
replayed without consulting labels while ranking: the deployed lexicographic
`(vote_count, mean_score)` rule, mean score first, log consensus plus confidence
odds, and confidence times square-root vote support. Ground truth was opened
only after ranking to calculate exact pass@K, MRR, and within-query pairwise
AUC. No coefficients were fitted to these outcomes.

The deployed vote-first rule was the most consistent policy. Across the eight
pools it achieved pass@2 of `16/14/16/18/10/14/12/14%` in chronological
AIRV-32/AIRV-128 pairs. Mean-score-first fell to
`12/6/2/2/6/4/0/2%`. The two fixed combined heuristics occasionally tied or
moved one query but regressed elsewhere: consensus-odds beat vote-first at
pass@2 in one pool, tied in three, and lost in four; confidence-support won in
one, tied in six, and lost in one. Mean pass@2 deltas were `-1.25` and `-0.25`
percentage points, respectively. Vote-first MRR beat confidence-support in
four pools, tied in two, and lost in two; its mean MRR advantage was `0.0034`.
Its covered-query pairwise AUC ranged from `0.793` to `0.980`, showing that
consensus is already a strong ordering signal when a correct candidate exists.

This is a **no-go for the current static DSearch surrogate**, not a rejection
of search itself. A branch allocator driven by these scores has no robust
evidence that it can improve on ordinary vote consensus at equal NFE. Do not
queue a GPU search run from these heuristics. Reopen the direction only when a
support-reconstruction or independently trained frozen path critic improves
held-out ranking across checkpoints and AIRV budgets. Reproducible analysis is
in `scripts/analyze_label_free_candidate_surrogates.py`; its current artifact
is
`/media/jcole75/8T/arc2026-runs/label_free_candidate_surrogate_replay_20260809/summary.json`.

A separate calibration now asks the stricter question needed before using
AIRV consensus as a TTRL-style pseudo reward: does an absolute consensus value
identify a *correct* answer, rather than merely rank candidates within a pool?
On the eight saved post-TTT pools, top-one vote-share AUC is `0.838--0.969`,
but the fixed `vote_share >= 0.5` pseudo-label rule ranges from `40%` to
`83.3%` precision across checkpoint/budget arms. Pooling the eight separately
gives `30/44 = 68.2%` precision. Requiring AIRV-32 and AIRV-128 to select the
same top answer and both reach the threshold improves this only to
`15/21 = 71.4%`; agreement without the threshold is `23/69 = 33.3%`.
The earliest full-suite TTT=0 AIRV-32 treatment is even less usable: despite
top-one vote-share AUC `0.931`, the `>=0.5` rule selects 21 of 272 queries and
only one is correct (`4.76%` precision), because correct pre-TTT AIRV answers are
extremely rare. Thus consensus is a useful ranking feature and possibly a
high-threshold *filter after strong TTT*, but it is not a sufficiently clean
standalone query pseudo label for immediate RL. The next matched full-suite
monitor repeats the analysis for every control/conjoint TTT arm and, when
AIRV-128 is triggered, for cross-budget agreement. A GPU pseudo-reward arm is
gated on materially higher precision or an independently calibrated
support-derived score. The reproducible artifacts are
`/media/jcole75/8T/arc2026-runs/label_free_candidate_surrogate_replay_20260809/consensus_calibration.json`
(SHA-256 `4aa657941be76bd4023e81eedf268df5aff63c890effe686d2a5d79f6f223094`)
and
`/media/jcole75/8T/arc2026-runs/drm_w2048_conjoint50k_treatment_early_full_eval_20260809/airv_consensus_calibration.json`
(SHA-256 `c539f9d082fb4146bee3ee1bf9062c842ebf0083eb455f6d0b34a2c60bdfcbca`).
This is a label-informed post-hoc calibration only; ground truth was not used
to rank candidates or train a policy.

**Confidence-conditioned generator/verifier TTRL is a future label-free
direction, not a current launch.**
[TTRL-CoCoV](https://arxiv.org/abs/2606.03608) partitions prompts by majority
confidence: high-consensus examples train a verifier and receive an
exploration bonus, medium-confidence examples use ordinary majority pseudo
labels without verification, and low-confidence examples update only when the
verifier accepts a candidate. It penalizes verifier false positives more than
false negatives and later anneals from exploration toward pass@1 exploitation.
For fixed-size ARC grids, its response-length bonus has no literal meaning;
the defensible analogue is diversity in unique decoded grids, colors, shapes,
or pairwise cell Hamming distance, applied only after a pseudo label passes a
purity gate.

Our saved AIRV calibration contradicts the prerequisite for a direct port:
top-one vote share at `>=0.5` has only `68.2%` pooled precision, cross-budget
agreement improves it only to `71.4%`, and the early no-TTT pool is `4.76%`.
That is too noisy for shared-weight verifier bootstrapping. Before any GPU
training, run a zero-update whole-task support gate with three prespecified
confidence regions. Fit or select thresholds only on leave-one-support-out
reconstructions; then report query-label-blind region counts, accepted
pseudo-label counts, unique-grid/Hamming diversity, verifier agreement, and
held-out-support false-positive rate. Open query labels only after freezing
the gate. Require at least `90%` held-out-support pseudo-label precision, a
nonempty low-confidence accepted set, and no reduction in exact-candidate
coverage on the held-out supports. If it passes, compare ordinary supervised
support GRPO, consensus TTRL, and confidence-conditioned TTRL at identical
rollout NFE, followed by a separately checkpointed exploration-to-exploitation
phase. Do not place this ahead of the current HolderPO, parameter-noise, and
PSN chain.

#### Support-calibrated AIRV view screen

The next surrogate gate uses known support outputs without touching query
labels. For every augmented AIRV view, run the adapted checkpoint on one
deterministically selected support input in the same D4/color frame, score its
known output, and use that support score to weight the corresponding query
view's vote. Two fixed policies are preregistered: weight
`0.25 + 0.75 * cell_accuracy` when the support output shape is correct (floor
`0.25` otherwise), and weight `0.25 + 0.75 * exact`. Weighted vote mass is the
primary ranking key, weighted generator confidence is the tie-breaker, and the
ordinary vote-first rank resolves remaining exact ties. The support probe is
shared across multiple queries from one task/view. Compute accounting therefore
reports query model calls and unique support-probe model calls separately; the
control is ordinary AIRV at the same total number of model calls, not merely
the same nominal query-view count.

This first gate is deliberately called **support reconstruction**, not
generalization. Ordinary TTT already saw every support label, so a post-TTT
support prediction is in-sample even when its row is omitted from the
inference context. A positive screen must be repeated with one adaptation
branch per held-out support example, where that example's label is excluded
from the branch's TTT data, before the method can be called leave-one-out or
promoted. The true LOO version is more expensive but causal: adapt on `K-1`
supports, score the omitted support, predict each hidden query from the same
branch, and ensemble the `K` branches using only their omitted-support scores.

The evaluator now has opt-in raw view provenance. `save_view_diagnostics=true`
writes `view_diagnostics.json` with task/input/view identifiers, candidate
hash, and generator score before ranking and without query labels.
`save_support_view_outcomes=true` additionally records exact, shape, and cell
outcomes but fails closed if any official query input reaches that evaluator;
it is intended only with `evaluate_checkpoint.py --split=train`. When view
diagnostics are enabled, candidate diagnostics retain the complete candidate
pool so post-hoc policies cannot silently miss a deep correct candidate.
`scripts/analyze_support_calibrated_airv.py` performs the fixed-weight replay,
verifies that raw unweighted votes reproduce the authoritative evaluator rank,
opens query correctness only for final metrics, and labels its output
`screen_only_not_true_leave_one_out`. Focused provenance/leakage tests pass;
the GPU screen remains pending behind the active full-suite and RL queues.

#### Value-guided backtracking on the masked-state graph

[MDM-VGB](https://arxiv.org/abs/2606.28301) gives a more principled successor
to the generic DSearch idea. Instead of allocating only forward branches, it
runs a random walk over arbitrary-coordinate masked states: a move may reveal a
small token block or remask a previously revealed block. Forward and backward
edge weights combine the reference-model transition probability, a partial-
state process value, and a depth correction that balances the much larger
number of possible forward moves. Its practical implementation shortlists a
bounded number of reveal/remask blocks and usually uses singleton blocks. The
paper trains lightweight process verifiers by regressing a partial state to
the terminal reward of a sampled completion; on Sudoku it can instead use an
exact partial-constraint checker.

ARC has no corresponding exact query-time checker. The relevant reusable
component is therefore the queued path critic, but its current causal test
deliberately discards the critic at inference. Do not attach that head to VGB
merely because its training loss falls. A separate frozen-DRM calibration
study now withholds complete support-task identifiers, trains a fresh critic
only on the remaining support tasks, and evaluates a fixed rollout buffer from
the held-out support tasks. It compares exact AUC, terminal-reward correlation,
and sibling top-1 exact recall against confidence, negative entropy, stability,
and agreement on identical partial states. Query examples and query labels are
never loaded.

The prespecified gate requires at least two exact-positive and two
exact-negative held-out trajectories, critic AUC at least `0.02` above every
label-free baseline, conditional top-1 exact recall at least `0.05` above every
baseline, and reward Pearson correlation strictly above every baseline. The
implementation and launcher are
`scripts/train_drm_path_critic_calibration.py` and
`scripts/run_gh200_w2048_path_critic_calibration.sh`. The launcher requires an
explicit terminal marker for the existing serialized queue and is staged but
not live, so it cannot race the active 50k continuation or already queued RL
screens. If this gate fails, VGB would amplify critic error and remains an
oracle-only diagnostic.

If the gate passes, the first deployable **DRM-VGB analogue** should keep the
post-TTT DRM and critic frozen, use singleton reveal/remask proposals, and
compare ordinary AIRV, the learned revocable scheduler, forward-only dynamic
search, and bidirectional value-guided backtracking at identical total DRM plus
critic calls. Query labels are opened only after every trajectory and ranking
decision is fixed. Report pass@1/2/max, correct-candidate rank, number of
backtracks, cells repaired versus damaged, and the complete accuracy/NFE
frontier. This differs from the learned scheduler because it can revisit
multiple partial states and spend extra calls conditionally; it differs from
draft--refine because the decision to backtrack is value-guided rather than a
fixed second pass. No GPU run is queued until the held-out-support critic gate
exists.

### Additional primary-paper triage after dOPSD implementation

[Temporal Difference Learning for Diffusion Models](https://arxiv.org/abs/2606.15048)
is a useful adjacent direction rather than another terminal-reward policy
gradient. It treats denoising as policy evaluation and penalizes disagreement
between the true one-step posterior-mean drift and the model/EMA-teacher drift.
The paper keeps the base denoising loss, uses a stop-gradient EMA target,
reweights timestep pairs, and reports its strongest gains at small sampling
budgets. That target matches our observed failure mode more closely than a new
whole-grid reward: token accuracy can improve while errors accumulate across a
short sequence of discrete remasking boundaries.

The published equation is **not directly paper-faithful for DRM**. Its state
and posterior-mean algebra is Gaussian/continuous-valued even when the time
index is discrete; DRM has absorbing categorical masks and a probability
simplex over ARC tokens. The implemented first analogue is therefore named
categorical temporal consistency, not TD loss. A student sees a noisier mask
and a same-step stop-gradient teacher sees a cleaner nested mask generated from
the same per-cell noise. KL is applied only to cells masked in both states, so
the teacher cannot win by copying a token newly revealed in its cleaner input.
Padding plus the latent MASK token are excluded, the ordinary supervised
denoising loss remains active, and weight zero is the exact historical path.
The same RNG state is replayed for student and teacher so recurrence noise does
not become the target. `categorical_temporal_consistency_loss` and
`_build_temporal_consistency_states` contain the isolated mechanics and
gradient/nesting tests.

The paper's actual default is a one-step return (`k=1`), temporal-grid stride
`0.25`, pairwise loss-scale normalization, base-loss mixing coefficient
`lambda=0.5`, and an EMA target with decay `0.999` updated every optimizer
step. Its ablations identify pairwise normalization as important and show the
largest benefits in the few-step sampling regime. The DRM screen's `0.01` and
`0.05` values instead multiply a categorical teacher--student KL; they are not
the paper's `lambda` and must not be compared numerically. A positive screen
therefore promotes an EMA-`0.999` target plus timestep-pair normalization as
the required fidelity follow-up, not a larger sweep of the detached-teacher
coefficient.

This initial implementation uses a same-step detached teacher, whereas the
paper uses an EMA target network. It is suitable for a bounded causal screen,
not a claim of paper reproduction. The obsolete ARC-2 holdout30 launcher is
superseded by `scripts/run_gh200_w2048_temporal_consistency_fullsuite.sh`.
It resets ordinary additional TTT and coefficients `0.01/0.05` from the same
SHA-bound width-2,048 ordinary-TTT-6250 source, gives each arm 500 support-only
dynamic online updates, and covers the complete ARC-1.5 hard100 plus ARC-2
full120 cohort. A real five-step treatment probe over batches `8/12/16`
selects examples per second before formal training.

All three arms receive corrected nested AIRV-16. That stage is futility-only:
a TD arm is discarded only when the control leads every primary pass metric by
more than one point. The survivors and control receive AIRV-32; AIRV-128 is
reserved for control plus the best TD arm if it improves pass@2 or deep
coverage while remaining within one point on both. Reused metrics are bound
to their exact checkpoint and the 220-task/272-query split. The local and
isolated GH200 implementation slice passes `12/12`, and persistent session
`drm_w2048_temporal_consistency_after_trafl_20260811` waits behind TraFL. If a
coefficient improves the exact frontier, the required fidelity follow-up is an
EMA-`0.999` teacher plus pairwise normalization—not a larger detached-teacher
coefficient sweep. If it only reduces KL or improves token accuracy without
exact gains, do not scale it.

[Discrete Tilt Matching](https://arxiv.org/abs/2604.18739) supplies a more
principled likelihood-free reward objective for masked categorical diffusion.
Instead of assigning terminal reward to an intractable sequence likelihood,
it targets the local unmasking posterior of the reward-tilted terminal law.
For a small tilt increment `h` and its variance-reducing control target `c=1`,
the gradient-bearing per-state objective expands to

`KL(pi_a || pi_theta) + (exp(h * r) - 1) * NLL(x_1)`.

This differs materially from categorical GROW. GROW uses a group-normalized
signed advantage and a tunable forward `KL(pi_theta || pi_ref)` anchor. DTM
uses exponential reward tilting plus the reverse local-posterior
`KL(pi_a || pi_theta)` with coefficient one; the latter is the control variate
that cancels ordinary self-distillation at the pre-update policy. Subtracting
the mean reward inside each prompt's rollout group before exponentiation is a
prompt-specific constant shift and leaves its tilted conditional target
unchanged while keeping the weights numerically stable.

The first DRM adaptation is now implemented as the `dtm` token objective, with
the phase semantics from the authors' reference implementation rather than a
per-update reference refresh. `pi_a` is frozen for a complete phase and
generates every fresh support-only rollout in that phase. The student
forward-masks those sampled completions at three ordinary diffusion times and
applies the `c=1` categorical target against that same fixed teacher. A `0.95`
EMA tracks the student; at the phase boundary the EMA is promoted into both
the deployable student and the next frozen teacher. Invalid padding and latent
MASK are excluded, and the ordinary support SFT anchor can remain active.

The paper amortizes rollout cost with a replay buffer and partially refreshes
it during each phase. The DRM pilot deliberately regenerates every rollout
from the fixed teacher, which is more expensive but avoids stale-buffer and
serialization confounds in the first causal test. It is therefore a
**fresh-buffer phasewise DTM adaptation**, not a claim that the original replay
schedule has been reproduced.

This is still a **DRM adaptation**, not an exact reproduction. DTM's theory
assumes a monotone masked CTMC, while deployed DRM repeatedly predicts and may
remask the complete canvas. Forward-masking the final online completion aligns
the optimization state with ordinary DRM pretraining but does not make the
deployed reverse path monotone. The bounded comparison should therefore use
two 100-update phases with a matched zero-increment control and per-phase tilt
increments `h={0.5,1}` (cumulative tilt `{1,2}`), identical fresh teacher
views and SFT, random AIRV-32 evaluation at both phase boundaries, and
confidence AIRV-128 confirmation. Promote it only on held-out exact ranks plus
preserved candidate diversity, not on the training reward or local posterior
loss.

The isolated launcher is
`scripts/run_gh200_w2048_dtm_rl.sh`. Local validation passes the complete DRM
suite (`866 passed`); the staged GH200 checkout passes the five focused DTM
tests with CUDA hidden. Session `drm_w2048_dtm_rl_20260809` is alive in
`/lambda/nfs/east-3/arc2026-drm/repo_w2048_dtm_rl_20260809` and waits for the
temporal-consistency marker before running, so it cannot alter or jump ahead of
the existing serialized queue.

The [continuous-time discrete-diffusion RL
framework](https://arxiv.org/abs/2607.14522) adds one mechanism that our
current queue does not actually test: a stochastic policy over the **entire
token-probability simplex**, such as a Dirichlet centered on the DRM posterior,
rather than only a categorical vertex action. ARC's 12-class vocabulary makes
that unusually tractable, and the Dirichlet concentration could provide
time-dependent exploration without shifting the mean denoiser. However, the
paper itself motivates vertex policies as the more stable practical choice.
Treat this as a later exploration ablation, not a replacement for the queued
mask-aware categorical policy. It becomes worthwhile only if current runs are
stable but show insufficient candidate coverage; first test concentration
values on identical rollouts and verify exact Dirichlet behavior ratios.

[The Flexibility Trap / JustGRPO](https://arxiv.org/abs/2601.15165) is more
immediately relevant. Its warning is that arbitrary-order policies can learn
to reveal easy/high-confidence tokens while postponing the uncertain tokens
needed for exploration. DRM explicitly optimizes a confidence-driven
Plackett-Luce position action, so the failure mode is plausible even though ARC
grids are not language chains. The new revealed-versus-retained confidence and
gold-probability telemetry is the correct first diagnostic. Queue a fixed
raster/geometry-order control only if the gap grows during RL; otherwise a
fixed order would discard spatial flexibility without evidence of the claimed
failure.

[AEGPO](https://arxiv.org/abs/2602.06825) allocates rollouts across examples
using changes in attention entropy and concentrates exploration at attention-
entropy peaks. This is distinct from our token-entropy boundary arm, but the
published evidence is for text-to-image diffusion and requires internal
attention extraction. Do not relabel token entropy as paper-faithful AEGPO.
The bounded ARC follow-up would first log attention entropy alongside existing
token entropy, measure whether either predicts exact-group activity, and only
then use the better label-free predictor for compute allocation.

[DiffusionOPD](https://arxiv.org/abs/2605.15055) suggests a longer-term ARC
meta-posttraining design: train task-specific teachers independently, then
distill them on the shared student's own trajectories. For DRM, the natural
teachers are support-only per-task TTT checkpoints on **training tasks**, never
held-out ARC evaluation tasks. This could amortize TTT knowledge back into a
single pretrained model, but it requires a teacher bank, strict train/eval
provenance, and a frozen-student-rollout protocol. It is more expensive and
less immediate than dOPSD because we do not yet have a demonstrably stronger
general teacher.

### SLIM-RL cumulative-risk decoding and trace-free RL

[SLIM-RL](https://arxiv.org/abs/2607.00208) contributes a particularly clean
inference hypothesis for DRM. Its `tau`-budget decoder first restricts commits
to cells with confidence above `tau`, sorts those candidates by uncertainty
`1 - p`, and retains only the largest prefix whose cumulative uncertainty is
at most `m * (1 - tau)`. If no candidate clears the threshold, it commits the
single most confident cell to prevent a stall. Unlike historical DRM
confidence remasking, this bounds a proxy for the **total expected error
committed at one boundary**, not merely the risk of each cell independently.

The implementation is now an opt-in, label-free, monotonic inference mode.
`tau_budget_commit_mask` contains the isolated selection rule, while
`RecursiveReasoningModel.update_drm_eval_carry` preserves cells once committed
and excludes the latent MASK token from valid output choices. Existing random,
historical confidence, and learned revocable-scheduler paths are unchanged.
Because this DRM uses a fixed 16-boundary horizon whereas the paper loops until
the active block is complete, the terminal boundary forces all residual MASK
cells to a clean prediction.

The paper algorithm and released implementation must be reported separately.
At public repository commit
`0c4960b612aeec5c536eef02b1a256c736d82208`, the SDAR scheduler computes the
paper risk-budget count but then floors it at the ordinary scheduled transfer
count. It also ranks the probability of the token actually drawn at
temperature 1, not the maximum probability in the vocabulary. The DRM code
therefore implements both a strict paper-rule arm and a released-code
scheduled-floor arm, and its stochastic rollout path now ranks sampled-token
probability. The focused conjoint/DRM-RL tests pass `190` cases and the complete
repository suite passes `821` tests after the SD-RL provenance, BACD, AGRPO
low-discrepancy-boundary additions, and cached-behavior SLIM update.

The first experiment is deliberately training-free. After the primary local
conjoint full-suite evaluation releases the RTX 3090,
`run_local_w2048_tau_budget_decoder_screen.sh` reruns random and historical
confidence controls plus strict `tau` in `{0.7, 0.8, 0.9}`, the released-code
`tau=0.9` scheduled-floor variant, BACD with bounds `0.6/0.9`, and the separate
entropy-budget analogue on ARC-2 holdout30 AIRV-32. All tau arms use `m=1`. It evaluates both the step-1.6M source and completed
step-1.65M conjoint checkpoint under the identical seed, selecting only by
pass@2, pass@1, pass@5, pass@10, pass@32, then cell and shape accuracy. The
summary also records mean unique candidates and top-vote share so a dense
improvement cannot hide AIRV diversity collapse. The persistent waiter is
`drm_w2048_tau_budget_decoder_screen_20260809`; no tau result exists yet.
The pass@32/shape tie-break and diversity fields are a transparent
post-source, pre-treatment amendment: five source aggregate arms were already
visible, but no conjoint-treatment arm had run and pass@2 remained unchanged
as the primary criterion. The durable amendment is
`provenance/selection_amendment_20260810.json` in the run root (SHA-256
`0f0dc0127689ad3f653d4a5491464e0e171e534e77d5f5b6c5cc78eaa7b6fd6a`).

The original waiter later acquired the local GPU and completed all nine
inference batches of its first control, but historical checkpoint metadata
omitted optional `diffusion_inference_iddm` fields and the evaluator crashed
while constructing its post-evaluation report. Because no terminal marker was
written, the draft/refine, PRISM, Gt-Margin, group-leaveout, three-path,
self-generated-error, and x-flow waiters remained serialized indefinitely.
`evaluate_checkpoint.py` now applies the recurrent model's exact defaults to
all optional IDDM, running-confidence, stability-weighted, and TAPS report
fields. Two regression tests cover both historical omission and explicit
values. The tau session was relaunched in place on the now-idle RTX 3090; this
is a queue-recovery event, not a decoder result.

The recovered source controls subsequently completed. Random and historical
confidence are both `0.00%` at every ARC-2 holdout30 AIRV-32 cutoff;
confidence improves valid-cell accuracy only from `31.4009%` to `31.6656%`,
while random has the slightly better internal shape accuracy (`12.0000%`
versus `11.6970%`). Strict `tau=0.7` then failed at its first batch because
the new masked assignments combined the evaluator's `int32` grid with
`int64` argmax/sample tokens. Tau, BACD, and entropy-budget decoding now cast
selected tokens to the incoming grid dtype, and five int32 integration tests
pass. The screen resumed at `tau=0.7` without repeating either valid control;
the corrected strict `tau=0.7` arm then completed. It is still `0.00%` at
every pass cutoff, but raises valid-cell accuracy to `32.5234%` from
`31.4009%` random and `31.6656%` confidence. Internal shape accuracy is
`11.8788%`, between the two controls, and LM loss improves to `3.41640` from
`3.59134`/`3.54103`. This is dense-quality evidence only: the fixed selection
rule still prioritizes exact pass metrics, and the remaining thresholds plus
the conjoint-checkpoint half of the screen must complete before choosing a
decoder. The screen advanced directly to strict `tau=0.8`.

Strict `tau=0.8` has now completed the same 30-task/50-query source protocol.
It also finds no exact answer at pass@1/2/5/10/32. Its valid-cell accuracy is
`32.3139%`: `+0.9130` point over random and `+0.6483` point over historical
confidence, but `-0.2095` point below strict `tau=0.7`. Internal shape accuracy
is `11.7576%` and LM loss is `3.42278`, likewise not a reason to displace
`tau=0.7` under the fixed exact-first selection rule. Coverage is complete and
contains 1,645 unique outputs among 1,650 sampled outputs; diagnostics retain
only the top 1,599 ranked entries because pass@32 is the largest requested
cutoff. The metrics and candidate-diagnostic SHA-256
values are
`c1bfeb5c356ee2c5abc836db10a3533f6a1d8ce49aff189e0306adeca0fc7034`
and `8587f6e4f0ddb3362a3a80ca4cc2072a85c34a9761cc3601bb0478c6a107d0d6`.
Strict `tau=0.9` has now completed too. It remains `0.00%` at every exact
cutoff and reaches `32.0562%` valid-cell accuracy: `+0.6553` point over random
and `+0.3906` point over historical confidence, but `-0.4672` point below
strict `tau=0.7`. Internal shape accuracy is `11.8788%` and LM loss is
`3.42938`. Coverage contains all 30 tasks and 50 queries, with 1,638 unique
outputs among 1,650 samples and 1,593 stored top-32 ranked entries. Metrics and candidate
SHA-256 values are
`ac1c6cb61cd2d1bb00c18d74dc258dc37f25dc50715bedcd43a651be7e976d7c`
and `8432b49d6a7019ea9457f39649b63a3b3aca01cbc72d3f5d92d89993c5f0fd8b`.
The six completed source arms do not show the diversity-collapse failure mode
reported for some confidence-remasking settings: mean unique candidates stay
between `32.74` and `32.90` of 33 sampled outputs, while mean top-vote share
remains only `3.27--3.76%`. Thus `tau=0.7`'s current dense gain is not explained by a
concentrated candidate pool, although it still has no exact solve.
The released-code `tau=0.9` progress-floor variant has now completed. It also
finds no exact answer at any cutoff and reaches `32.0566%` valid-cell accuracy,
only `+0.0004` point over strict `tau=0.9`; internal shape accuracy is
identical at `11.8788%`, and LM loss is `3.42937`. Coverage is again all 30
tasks and 50 queries, with the same 1,638 unique outputs among 1,650 samples
and 1,593 stored top-32 ranked entries. It preserves the exact ranked candidate order
on 47/50 queries; only three candidate sets change, with no exact candidate
gained. The progress floor therefore has essentially no effect at this fixed
16-boundary horizon and does not displace strict `tau=0.7` as the provisional
dense leader. Metrics and candidate-diagnostic SHA-256 values are
`1bc088cd9a46722c9503465c4f0ad70ac1c47a4e990103035eeb7b357482b5d2`
and `679854c7793a934b89e8d0b6385cd37adadbfeacf0fc97de2bfbcfa466951b7e`.
The matched conjoint-checkpoint floor ablation now reaches the same conclusion.
It remains zero at every exact cutoff; strict versus floor valid-cell accuracy
is `74.1616%` versus `74.1645%`, LM loss `0.941584` versus `0.941336`, and
shape accuracy is tied at `11.8788%`. Their top-ranked candidate agrees on
47/50 queries, with no exact candidate in either pool. This cross-check rules
out a checkpoint-specific benefit from the released-code progress floor and
leaves strict `tau=0.7--0.9` as a dense plateau rather than an exact-result
candidate.
The BACD `0.6/0.9` source arm has now completed with full 30-task/50-query
coverage. It remains `0.00%` at every exact cutoff and reaches `32.2942%`
valid-cell accuracy, below strict `tau=0.7` (`32.5234%`) but above random
(`31.4009%`) and historical confidence (`31.6656%`). Shape accuracy is
`11.8788%`, LM loss is `3.42920`, mean unique outputs are `32.78/33`, and mean
top-vote share is `3.64%`; there is no diversity collapse. Metrics and
candidate-diagnostic SHA-256 values are
`230456c606bec43a15f6e24e223899285ab4e042f10d3c9d40dfefb4dc9ae249`
and `8424db8de628cb1cabf95ce0e75dd6bb934934917d97377d2836eac52dc23c20`.
The screen advanced immediately into entropy-budget decoding. No decoder is
promoted until entropy-budget and the conjoint-checkpoint half finish.

The source `entropy01` arm has now completed the same full 30-task/50-query
protocol. It also remains `0.00%` at pass@1/2/5/10/32. Valid-cell accuracy is
`32.1321%`, above random (`31.4009%`) and historical confidence (`31.6656%`)
but below strict `tau=0.7` (`32.5234%`) and BACD (`32.2942%`). Shape accuracy
is `11.8788%`, LM loss is `3.57703`, mean unique outputs are `32.84/33`, and
mean top-vote share is `3.45%`; it neither creates an exact candidate nor
collapses diversity. Metrics and candidate-diagnostic SHA-256 values are
`6b711d3ffb1fa3eb524d4ca821dc6e377c16b4c7a6b95654b7146eca14c02e84`
and `7e1be0a1b05b5fe0c86831a590e9f4b9ad035998b7e911d7c1ad8a30577a243d`.
All eight source arms are therefore complete, with strict `tau=0.7` the dense-
metric leader but no exact evidence on this checkpoint. The session has moved
to the step-1.65M conjoint checkpoint; no decoder is promoted until those eight
matched treatment arms finish.

The first two conjoint-checkpoint controls have now completed. Random and
historical confidence remasking both remain `0.00%` at pass@1/2/5/10/32 on
all 30 tasks and 50 queries. Confidence changes valid-cell accuracy only from
`73.5187%` to `73.6177%`, changes internal shape accuracy from `12.0000%` to
`11.9394%`, and changes LM loss from `0.97644` to `0.97277`. Mean distinct
outputs are `27.54/33` under random and `27.44/33` under confidence, so the
two controls have essentially the same candidate concentration. Metrics and
candidate-diagnostic SHA-256 values are respectively
`5018c6b05286d75c9467303c216e8f908cb8f77153c850408cfb2401c0b4501b` /
`843305052c4572da7214be1e4694b410749b37f9c6a987be1dad4cf4317bfcb2`
and
`43d8273c248784f84116d049deeec2cc0c28a8ad39645294eb9a2e48df2d709d` /
`0614a842c3a4ece4739ea29443914655b2d0c4c0fff3ed32017b9701feacdf97`.
This is another exact tie, not evidence for confidence remasking; the treatment
screen has advanced directly to strict `tau=0.7`.

The conjoint-checkpoint strict `tau=0.7` arm has now completed. Every exact
cutoff remains zero, but valid-cell accuracy rises to `74.1354%`, compared with
`73.5187%` for random and `73.6177%` for confidence; LM loss improves to
`0.94987` from `0.97644/0.97277`. Shape accuracy is `11.9394%`, and mean
distinct outputs remains `27.40/33`, so the dense gain is not explained by
candidate collapse. This is useful decoder evidence but not promotion: the
preregistered exact-first gate remains unmet. Metrics/candidate SHA-256 values
are `5f1ef6f7e7cc4bab34837ed84c023c1c71ac8172b5578a64ed4c111b16ffaa13`
and `fd5a8374b962eead6738dc003d27cb11376f57439a76206add6cd0e4f9d7f233`.
The screen has advanced to strict `tau=0.8`.

The conjoint-checkpoint strict `tau=0.8` arm then completed the same 30-task,
50-query AIRV-32 evaluation with zero exact candidates at every cutoff. Cell
accuracy is `74.0464%`, below `tau=0.7` by `0.0890` point but above random and
historical confidence by `0.5277` and `0.4287` point. LM loss improves slightly
from `0.94987` to `0.94811`, while internal shape accuracy falls from
`11.9394%` to `11.8788%`. Mean distinct outputs remains `27.40/33` and mean
winning votes is `5.52/33`; this is not a broad diversity collapse, though a
small number of individual queries do concentrate strongly. Under the fixed
exact-first rule, `tau=0.7` remains the provisional dense leader and no decoder
is promoted. Metrics/candidate SHA-256 values are
`e55533a09cd8cac5b854b3ecd17a1d658ec828e7309862b5ee60f747144414b2`
and `98d26def025becabc9a90d7d74188f97066396d23bbf7654737a9a597b16937a`.
The screen advanced directly to strict `tau=0.9`.

Strict `tau=0.9` has now completed as well. Exact pass@1/2/5/10/32 remains
zero, while valid-cell accuracy reaches `74.1616%`, just `0.0261` point above
`tau=0.7`; LM loss improves to `0.94158`, shape accuracy is `11.8788%`, mean
distinct outputs is `27.38/33`, and mean winning votes is `5.42/33`. This is a
dense plateau, not exact-solve evidence or diversity collapse. Metrics and
candidate SHA-256 values are
`66d36792528a9ec904802558157255a07b467312b93a1dc95a9b76fc9d57fb26`
and `a069ca9c1cfc02f19427377fc3cdee5225ac28ee3a040f6ab0f019c23bf63f8e`.
The screen has advanced to the strict-`tau=0.9` floor ablation; no decoder is
promoted before the remaining arms and terminal validator complete.

The live launcher's original terminal summary was audited before it ran and
found to require exactly 33 unique candidates for every query. That is too
strict: `candidate_count` is the number of distinct outputs among the fixed 33
identity-plus-AIRV samples, so completed queries legitimately have 28--33
unique candidates while retaining full task/query coverage. The stored
`ranked_candidates` list is separately truncated at pass@32. This does not
affect inference or any saved metric. The on-disk
launcher now calls `scripts/summarize_tau_budget_decoder_screen.py`, which
requires all 16 matched arms, independently reconstructs task-macro pass@K from
all 50 query rank lists, validates rank/hash structure and exact 30-task
coverage, and hashes both evidence files. Because the already-running shell
may retain the old script inode, persistent session
`drm_w2048_tau_budget_summary_20260810` waits for every arm and the original
session to exit, then runs the corrected validator and writes the terminal
marker. Downstream diagnostics are therefore released only by validated
evidence, even if the stale summary assertion fails after all GPU work ends.

The corrected terminal validator has now passed all 16 arms. Every source and
conjoint decoder remains exactly zero at pass@1/2/5/10/32, so no inference
decoder is promoted. The exact-first dense tie-break identifies strict
`tau=0.7` on the source (`32.5234%` cell accuracy versus `31.4009%` random)
and released-code `tau=0.9` plus progress floor on the conjoint checkpoint
(`74.1645%` versus `73.5187%` random). The floor's advantage over strict
`tau=0.9` is only `0.0029` percentage point, while BACD and entropy budget reach
`74.0478%` and `73.9152%`; this is a broad strict-tau dense plateau, not an
exact result. Conjoint candidate diversity remains `27.36--27.54` distinct
outputs of 33. The authoritative summary SHA-256 is
`8eaa5d0cb0a34783fd4d66d430e982d0184912cd1207ff122d034d7bf8366d3d`.
The terminal marker released the support-only CAPO calibration diagnostic on
the RTX 3090. Random remasking stays the deployment control; tau decoding is
retained only for matched training diagnostics until it demonstrates an exact
gain.

Do **not** immediately use this decoder for trajectory-aligned DRM RL. The
SLIM-RL ablation found that tau-budget rollouts helped its trace-free
random-masking objective but hurt TraceRL when substituted into that
trajectory-aligned learner. The trace-free training path now mirrors the
released optimizer ordering: it first caches behavior scores for every rollout
and every three-node Gauss--Legendre forward-mask state, then partitions
rollout rows into sequential minibatches and takes an optimizer step after each
minibatch. Later minibatches consequently see nontrivial behavior ratios, so
clipping and the released `exp(-Delta)-1+Delta` k3 penalty are active rather
than algebraically inert. Metadata records the minibatch size and actual number
of optimizer updates. Checkpoint step names continue to count rollout batches,
while W&B `train/optimizer_updates` counts the potentially larger update total.
A regression with two minibatches proves that the first
update changes the second minibatch's ratio, clipping fraction, and positive k3
term while all old scores remain frozen.

The resulting pilot uses one view, three-node quadrature, raw within-group
centered exact rewards, and a length-normalized sequence score. The now-queued
causal screen compares ordinary scheduled DRM StepMerge, strict tau-budget
sampling, and the released-code tau budget with scheduled progress floor.
Every arm uses group eight, prompt batch four, minibatch eight, AdamW `1e-6`,
clip `0.1/0.1`, k3 coefficient `0.01`, 50 rollout batches, and exactly 200
optimizer updates; SFT, position, and entropy auxiliaries are zero. Checkpoints
at rollout batches 25 and 50 receive common random AIRV-32 evaluation, then the
lexicographic winner receives AIRV-128. This separates the training-time
decoder from evaluation-time decoding and makes scheduled remasking the direct
control. The launcher and watchdog are
`scripts/run_gh200_w2048_slim_rl.sh` and
`scripts/monitor_w2048_slim_rl_queue.sh`; live sessions
`drm_w2048_slim_rl_20260809` and
`monitor_drm_w2048_slim_rl_20260809` are waiting behind the dOPSD terminal
marker. The local label-free decoder screen remains important for interpreting
the tau arms, but no longer blocks this internally matched experiment.

### Conjoint-denoising TTT should consolidate on the clean task

The practical conjoint treatment now follows a deliberate train/test matching
schedule during TTT. Input corruption and its reconstruction-loss coefficient
remain fixed for the first 50% of adaptation, anneal linearly to zero from
50--90%, and are exactly absent for the final 10%. AIRV inference always uses
the original clean query input **and bypasses the input-denoising adapter**:
the adapter forward is training-only (`self.training`). An endpoint audit
fails closed unless clean probability is `1.0`, masked-input fraction is `0`,
reconstruction weight is `0`, and weighted auxiliary loss is `0` at the final
TTT step.

This schedule tests whether input denoising is a useful early adaptation
regularizer without making the deployed model depend on a corrupted-input
distribution. The matched causal arm disables input denoising for all TTT,
while a fixed-denoising arm deliberately retains the train/inference mismatch
as a diagnostic control. The annealed arm is the practical treatment. The
completed full-suite comparison below supports this choice: continued input
denoising loses to the clean-endpoint schedule, especially on ARC-2 coverage.

The follow-up dev50 sweep now brackets how much clean consolidation is needed
after the same 50%-onset anneal:

| Anneal endpoint / clean tail | p1 | p2 | p5 | p10 | p32 | ARC-1.5 p2 | ARC-2 p2 | Cell acc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 80% / 20% clean (`tail20`) | **16.67%** | 19.67% | 21.67% | 21.67% | **27.67%** | 45.00% | **2.78%** | 79.4712% |
| 90% / 10% clean (`tail10`) | 16.00% | 20.00% | 20.67% | 20.67% | 20.67% | 50.00% | 0.00% | 79.1020% |
| 95% / 5% clean (`tail05`) | 16.00% | **22.00%** | **22.67%** | **22.67%** | 22.67% | **55.00%** | 0.00% | **81.2280%** |
| 100% / no clean tail (`tail00`) | 14.00% | 18.00% | 18.67% | 18.67% | 18.67% | 45.00% | 0.00% | 79.3277% |

There is no single dev winner.  A 5% tail adds one ARC-1.5 task at pass@2 and
all later cutoffs relative to the 10% reference (`+2` combined points, no
losses), while a 20% tail discovers four additional oracle-covered queries
with no pass@32 losses (`+7` points, paired bootstrap interval `[+1,+14]`) and
is the only schedule to recover ARC-2 top-two coverage.  The latter also has a
much worse mean covered-answer rank because several gains enter deep in the
list.  Zero clean-tail consolidation is uniformly worse.  The scientifically
useful conclusion is therefore that a nonzero tail matters, while 5% may favor
promotion/cell accuracy and 20% may favor exploration/coverage.  Both are now
queued for full ARC-1.5 hard100 plus ARC-2 full120 AIRV-32 confirmation rather
than selecting between them on this small label-informed screen.

The 5% full-suite confirmation is now complete and does **not** reproduce the
dev50 top-rank result. Relative to the 10% tail, combined
pass@1/2/5/10/32 falls
`14.7727/16.3636/16.9697/17.4242/18.5606 ->`
`12.9545/14.6970/15.1515/15.6061/16.9697%`. Cell accuracy rises
`76.9734 -> 78.3659%`, and mean rank/votes among answers that remain covered
improve, but oracle query coverage falls `45 -> 40`. Pass@2 has six gains and
nine losses; pass@32 has seven gains and twelve losses. Thus the denser grid
fit is not a substitute for retained answer coverage, and 5% should not replace
the 10% default.

The prespecified 20% arm is now complete and also fails to reproduce the dev50
coverage signal. Relative to 10%, pass@1/2/5/10/32 changes
`14.7727/16.3636/16.9697/17.4242/18.5606 ->`
`12.9545/15.1515/16.9697/16.9697/18.5606%`; raw exact-query counts change
`34/38/40/42/45 -> 29/35/40/40/44`. At pass@2 it has nine gains and twelve
losses; at pass@32, nine gains and ten losses. Mean correct rank and votes both
worsen, and cell accuracy falls `76.9734 -> 76.7117%`. Although ARC-1.5
pass@32 rises `30 -> 32%`, ARC-2 pass@32 falls `9.0278 -> 7.3611%`. The 10%
tail is therefore the best defensible full-suite default among all three.

The same serialized full-suite launcher also evaluates TOPD `1e-6` step 25
and symmetric-dOPSD step 125, each against the existing no-RL conjoint/no-aux
control.  It reports all four arms, performs paired rank analysis, and cannot
trigger AIRV-128 from full-suite query labels.  The live dependency chain is
`spatial-frontier -> full confirmation -> path critic -> HolderPO ->
self-aware scheduler`, preventing the earlier path-critic/HolderPO GPU race.

The current-source path-critic gate now tests the user's literal correctness-
head proposal rather than only repurposing a reward regressor. The frozen DRM
feeds identical retained-state features to two 256-wide heads: Smooth-L1 shaped-
reward regression and class-balanced BCE evaluator-decoded-exact classification. Whole
tasks, not rows, are held out. At the prespecified step-200 endpoint, the exact
head must beat both the reward head and all four label-free scores by `0.02`
exact AUC and `0.05` conditional top-one recall; its reward Pearson must beat
the label-free scores as an additional sanity check. The DRM receives zero
updates. Twelve focused local and remote tests pass, and the waiting session
was restarted before it acquired the GPU.

Both RL inference rows are now accepted, although the clean-tail arms and
paired summary are still running.  Against no-RL combined pass@1/2/5/10/32
`14.0909/14.6970/15.8333/16.7424/18.1061%`, TOPD reaches
`12.7273/14.6970/16.5152/16.5152/16.9697%` and dOPSD reaches
`12.9545/14.4697/16.7424/17.1970/17.8788%`.  TOPD exactly ties pass@2 but
loses pass@1 and pass@32.  dOPSD loses `0.2273` point at pass@2 and
`0.2273` at pass@32, while gaining `0.9091` at pass@5 and `0.4545` at
pass@10.  dOPSD's ARC-2 pass@2/pass@5 improve
`4.4444/5.6944 -> 4.8611/6.5278%`, but ARC-1.5 pass@2 falls `27 -> 26%`.
This is not promotion evidence for either objective; it motivates the evaluator-
decoded and dense-verifier causal repairs rather than a longer run of the same
historical objective.

The next dOPSD ablation was revised after the evaluator-parity audit invalidated
the historical arm as a causal baseline.
`scripts/run_gh200_w2048_unverified_dopsd_diagnostic.sh` now trains three
fresh, matched arms from the same source: evaluator-decoded exact, padding-safe continuous
cell/validity, and no verifier.  Source, symmetric-JSD objective, seed,
optimizer, learning rate, 125-update budget, and dev50 AIRV-32 evaluation are
fixed.  The middle arm weights each support trajectory by
`cell_accuracy^2 * (1 - invalid_fraction)`; the endpoint arm
trains on every eligible future-state row with unit weight.  This brackets the
evaluator-decoded exact signal with a continuous verifier and a fully unverified
control.  Denser credit may fix the sparse-gradient problem, but the unverified
endpoint can self-reinforce incorrect future states.  Checkpoints 25, 75, and
125 are all reported; there is no historical-result gate and no winner-only
filtering.  If decoded exact produces no eligible rows, its audit records an
honestly inactive, byte-unchanged policy rather than falsely claiming that the
arm learned.  The historical content-only dOPSD row is excluded from the causal
factorial and retained only as contaminated context.

The diagnostic no longer ends at dev50. Regardless of development scores, all
three prespecified step-125 checkpoints receive AIRV-32 on the complete
ARC-1.5 hard100 plus ARC-2 full120 suite. This is three terminal confirmations,
not a dev-selected winner transfer. The launcher requires 272-query coverage,
compares each arm with the matched full-suite no-RL/no-aux source, and writes
`FULL_GPU_EVALUATIONS_COMPLETE` before CPU consolidation. The expanded local
preflight passes `14/14`; the isolated GH200 checkout passes `9/9`, the real
TTT/full-suite cohort audit passes, and its waiting shell was restarted before
ever acquiring CUDA.

On the historical dOPSD trajectory stream, content-only "exact" averages
`6.75%`, whereas bounding-box dimension match fires on only `2.20%` of rows
and outside-region invalid fraction averages `83.35%`.  Those numbers are now
evidence of canvas contamination, not an estimate of evaluator-decoded exact
baseline.  Cell accuracy is computed only inside the true output region, and
the multiplicative `1 - invalid_fraction` term penalizes emitted colors outside
it, so the soft verifier is padding-safe without imposing an all-or-nothing
dimension gate.  A dedicated audit validates decoded-exact metadata, frozen input-
denoiser tensors, optimizer-step coverage, and either genuine policy activity
or a rigorously inactive decoded-exact arm.  Local relevant tests pass `423`; the
isolated GH200 checkout passes its focused `25`-test preflight.  The restarted
persistent waiter targets
`drm_w2048_conjoint_noaux_strict_verifier_dopsd_20260811` after the self-aware
scheduler.

The matched zero-outside diagnostic is informative but was stopped before AIRV. The
completed 125-update historical arm genuinely changed 26 policy tensors, but
its mean content-only exact rate (`9.625%`) coexists with strict exact `0%`,
dimension match `1.4875%`, and outside-invalid fraction `83.2169%`. The false
exact bonus almost cancels the invalid-emission penalty. Across the first 30
strict updates, content-only exact still averages `8.28125%`; all of it is
shape-invalid, and no rollout is strictly exact. Shaped cell/validity reward
keeps `99.17%` of groups active, so this is specifically a zero-positive exact
credit problem rather than a zero-gradient run. It is not evaluator exact:
the deployed decoder crops an EOS/PAD-bounded rectangle and ignores irrelevant
latent canvas cells. The replacement `decoded` verifier matches that decoder
directly. Its formal update 1 has `7.8125%` exact rollouts and `18.75%` mixed
groups; update 10 has `17.1875%` exact and `37.5%` mixed groups. Thus the zero-
positive result was a verifier bug, not evidence that exact GRPO lacked samples.

PAPO is now the next dense process-credit experiment after the corrected dOPSD
factorial. The queued 2x2 design isolates sampled one-step process reward and
entropy-guided historical-state replay before combining them. It is explicitly
evaluator-decoded exact, uses dynamic complete online augmentation, and evaluates all four
arms on the same 272-query full suite. It uses evaluator-decoded exact, not the
discarded zero-outside canvas rule. The launcher fails closed on TTT/AIRV
lineage, proves each trained checkpoint changed, saves per-query diagnostics,
and performs a real CUDA memory/throughput smoke before formal training. Local
and isolated-GH200 focused tests pass `27/27`; the real full-suite lineage audit
passes. This queue status is not a score.

### BACD adaptive-confidence inference control

[Bounded Adaptive Confidence Decoding
(BACD)](https://arxiv.org/abs/2602.09555) provides a simpler alternative to
SLIM's cumulative-risk rule. It begins at upper threshold `0.9`; after cells
have been committed, each row uses the mean confidence recorded at those
earlier commits, clipped to `[0.6, 0.9]`. Every still-masked cell above the
adaptive threshold is committed, with the highest-confidence cell used when
the selection would otherwise be empty.

The DRM implementation is label-free and monotonic, retains confidence at the
time of commitment rather than recomputing history from later logits, and
forces a clean output only at the fixed 16-boundary endpoint. It is isolated as
`bacd06_09` in the same source/treatment ARC-2 holdout30 AIRV-32 decoder screen.
This is an inference control, not an RL result or a claim that the language
model's speedups transfer to ARC. The key comparison is accuracy at identical
forward calls; adaptive token throughput is secondary because DRM currently
uses a fixed number of outer boundaries.

### DiffusionGemma entropy-bounded inference and SD-RL implication

The 2026 [DiffusionGemma technical report](https://arxiv.org/abs/2608.00146)
adds a second, distinct inference control. Its sampler temperature-scales the
clean-token posterior from `0.8` to `0.4`, samples one token per canvas
position, ranks positions by predictive entropy, retains the low-entropy
prefix satisfying `sum(entropy)-max(entropy) <= b=0.1`, and uniformly renoises
the other positions. This
is **not** the SLIM-RL tau rule: it has no per-token confidence threshold, uses
entropy rather than `1-p`, samples token values, and recomputes a revocable
accepted set at every boundary rather than preserving commits monotonically.

The categorical DRM analogue is now an opt-in
`diffusion_inference_entropy_budget` path. MASK represents the uniformly
renoised latent state; the terminal boundary returns the clean-vocabulary
argmax. The implementation excludes latent MASK from sampling, uses the
paper's `b=0.1` and `0.8 -> 0.4` settings, and leaves random, historical
confidence, tau-budget, and learned-scheduler behavior unchanged. Four direct
selection/integration tests plus the existing five tau tests pass. The waiting
local screen now adds `entropy01` to the matched ARC-2 holdout30 AIRV-32
comparison for both the 1.6M source and 1.65M conjoint checkpoint. Because the
paper uses a learned expected-embedding self-conditioning projection and up to
48 steps whereas this DRM control uses its existing MASK state and 16-step
horizon, report it as a **categorical analogue**, not an exact reproduction.

The first implementation used the stricter but incorrect condition
`sum(entropy) <= b`. Inspection of the released
[EntropyBoundScheduler](https://huggingface.co/docs/diffusers/main/en/api/schedulers/entropy_bound)
showed that the actual joint-information upper bound subtracts the maximum
entropy in the accepted prefix—equivalently, the next token is accepted when
the cumulative entropy of its predecessors fits the budget. The selector and
tests were corrected before the waiting screen began, so `entropy01` always
makes at least one position of progress and now matches the released
acceptance rule modulo DRM's MASK representation and absent learned
self-conditioning projection.

Adaptive stopping is intentionally excluded from this first screen. The paper
requires both mean entropy at most `0.005` and identical consecutive argmax
canvases, but also shows that its SFT-only model can collapse into low-entropy
repetition and stop prematurely. Our model has not received the paper's joint
sampler-distillation/RL phase, and a batch-wide early exit would not establish
per-canvas compute savings. First determine whether entropy-bounded remasking
improves ARC accuracy at a fixed horizon. Only then add per-canvas stopping,
effective-step telemetry, and an accuracy-versus-NFE gate.

The more important training lesson is the report's joint **sampler
distillation and RL** stage: a high-step online teacher supplies trajectories,
while one objective raises reward and compresses quality into a few-step
student. The report describes the mechanism and learning dynamics but does not
publish enough objective detail to claim a faithful reimplementation. A
testable DRM version should therefore be explicit and controlled: generate
32-boundary online teacher trajectories; distill teacher clean-token
distributions into students at `{4,8,16}` boundaries on support-only online
augmentations; add the already audited exact/cell support reward; anchor to the
frozen source; and compare against reward-only and distillation-only arms at
matched examples and forward passes. The key promotion surface is a Pareto
curve over support reward, held-out pass@2, and inference NFE—not reward alone.

That controlled adaptation is now implemented and queued after categorical
GROW. `train_drm_rl.py` accepts a checkpoint-compatible
`--rollout-inference-steps` override and the new `sdrl` objective accumulates
ordinary group-relative exact-reward REINFORCE and verified dOPSD JSD in the
same optimizer update. The experiment uses 32-boundary online trajectories and
three matched 100-update arms: `reward_only32`, `distill_only32`, and
`joint_sdrl32`. Each arm saves steps `{25,50,100}`; selection is performed at
NFE 8 on ARC-2 holdout30 AIRV-32, then each within-arm winner and the frozen
source are evaluated at NFE `{8,16,32}`. This directly separates reward gain,
distillation gain, and interaction while measuring whether either actually
compresses inference. A direct joint-gradient test and launcher/config tests
pass locally and in the isolated remote checkout
`repo_w2048_sdrl_20260809`. Persistent sessions
`drm_w2048_sdrl_20260809` and `monitor_drm_w2048_sdrl_20260809` are live and
wait on `GROW_RL_COMPLETE`; they do not contend with the current conjoint
continuation.

The arms are example-, rollout-, and optimizer-update-matched, not literally
forward-call-matched. Reward-only and distillation-only each require a minimum
of 34 model forwards per update (32 rollout boundaries, one objective replay,
one SFT anchor); the joint arm requires 35 because its two objectives replay
different recorded states. `protocol.json` records this asymmetry, source and
data SHA-256 identities, the 94-support-pair/50-query-output split, and the
training loader's `split="train", test_set_mode=False` contract before any GPU
update. A future one-replay fusion is worthwhile only if this bounded screen
shows a joint benefit; silently giving the joint arm extra examples to equalize
forwards would confound the training-data budget more severely.

### Persistent x-prediction flow before learning another policy

[Masked Diffusion Decoding as x-Prediction
Flow](https://arxiv.org/abs/2606.29066) addresses the information loss that is
also visible in DRM's historical remasking loop. Rather than replacing a cell
by either one discrete token or the MASK embedding after every boundary, it
stores a persistent embedding state and a token-wise progress scalar. A new
prediction advances a fraction of the remaining embedding distance; a drop in
confidence can reset progress toward MASK, so earlier beliefs remain
revisable. The paper then hard-commits one high-confidence token per boundary
and trains a compact Beta step-size policy from top probabilities, entropy,
confidence margin, token progress, and global progress.

DRM already had a weaker soft-masked control: expected-embedding feedback at
cells that remain discretely masked. The new `x_prediction_flow_step` is
different because its state and progress accumulate across boundaries and can
move backward. The first controller is deliberately fixed and label-free:
`a = (1/256) ** (1 - confidence)`, which spans the paper's log-scale action
range without training a policy. This isolates whether the continuous state
mechanism itself is useful before GRPO can overfit a scheduler head. The final
boundary is forced to the clean predicted embedding, and x-flow is mutually
exclusive with random/confidence, tau, BACD, entropy-budget, learned-scheduler,
evidence-feedback, and historical self-conditioning paths.

A new geometry result changes the required mechanism control. [Lost in
Interpolation](https://arxiv.org/abs/2608.06529) reports that raw embedding
LERP degrades predictive feedback when MASK and predicted-token embeddings
occupy a near-constant-norm hypersphere, and replaces it with spherical
interpolation. DRM satisfies that premise unusually strongly. The reproducible
audit in `scripts/analyze_drm_embedding_geometry.py` measures MASK-to-color
angles of `90.1124 +/- 1.0339` degrees at step 1.6M and
`90.1124 +/- 1.0333` degrees after matched TTT; color-embedding norm
coefficients of variation are only `1.3239%` and `1.3233%`. TTT rotates the
thirteen label embeddings almost not at all (minimum matched-token cosine
`0.99999937`). The artifact is
`/media/jcole75/8T/arc2026-runs/drm_w2048_embedding_geometry_20260810/summary.json`,
SHA-256
`7f6c6477ffc152b9d02822c45f7d607592c1c3f02ca698f959d6e763e019e4ac`.

Consequently, the original x-flow is retained as an explicit **LERP control**,
not assumed to be the correct continuous state. A second default-off mode
SLERPs embedding direction while preserving the current state's native norm;
DRM's hard commits and terminal readout still use the exact predicted token
embedding. This is S-SM-inspired rather than a faithful copy of its top-k
Frechet-mean soft mask; it isolates only the geometry change inside DRM's
already implemented persistent state. The waiting screen now
compares `xflow_linear` and `xflow_spherical` at every matched checkpoint and
NFE. Any later Beta policy inherits the winning interpolation mode and the
evaluator rejects a policy checkpoint whose recorded mode disagrees.

The alignment objective is also implemented separately. From ordinary noisy
support TTT logits it computes the expected clean-token embedding and minimizes
MSE to the gold support-output embedding over valid cells, while retaining the
ordinary masked-token objective. The screen compares source weights, 100-step
ordinary TTT, and alignment weights `{0.01, 0.1, 1.0}`. Every checkpoint gets
random NFE-16 plus fixed-policy linear and spherical x-flow at NFE `{4,8,16}`
on ARC-2 holdout30 AIRV-8. An aligned x-flow arm must beat the update-matched
unaligned arm at the same NFE **and interpolation** under
pass@2/pass@1/pass@5/pass@8/cell ordering before AIRV-32 or a learned
Beta/GRPO controller is justified. Random NFE-16 simultaneously checks that
alignment did not damage ordinary decoding.

The implementation is checkpoint compatible and defaults off in
`models/drm_rl.py`, `models/recursive_reasoning/rm.py`, and `pretrain.py`. The
waiting launcher is `scripts/run_local_w2048_xflow_alignment_screen.sh`; it is
serialized after the self-generated-error TTT screen and never uses query
labels for training or scheduling. This is a mechanism/alignment screen, not
an x-flow RL result.

The conditional policy stage is now implemented in
`scripts/train_drm_xflow_policy.py` and
`scripts/run_local_w2048_xflow_policy_grpo.sh`. It starts only if aligned
x-flow beats its update-matched unaligned control on both AIRV-8 and AIRV-32.
The DRM is frozen; only a 128-hidden-unit Beta head is trained from the paper's
top-four probabilities, normalized top-four entropy, confidence margin,
token progress, and global progress. It uses group eight, token-trajectory
clipped GRPO, the matched winning NFE, and support-only exact/shape/cell reward
plus final-progress regularization. The paper does not publish numeric
`kappa_min`, `kappa_max`, or completion `lambda`, so the pilot explicitly
records the non-paper defaults `{2,20,0.1}` rather than presenting them as a
faithful reproduction. Eight policy milestones receive AIRV-8; a gain over the
fixed-policy aligned control must repeat at AIRV-32. The waiting session
`drm_w2048_xflow_policy_grpo_20260809` owns no GPU while its prerequisite is
absent. No full-DRM actor update is permitted in this first controller test.

### Commitment-order pathology suggests an equivariant spatial-frontier control

[Answer First, Reason Later](https://arxiv.org/abs/2608.05687) shows that an
any-order diffusion LM can commit answer positions before its still-masked
reasoning region, and that frontier-gated commitment recovers the loss without
fully reverting to autoregressive decoding. ARC has no answer-versus-rationale
token partition, so a raster or row frontier would be an unjustified literal
port and would conflict with D4 augmentation. The transferable question is
whether unconstrained global cell commitment similarly destroys partially
formed spatial structures.

The defensible zero-update ARC control is therefore **D4-equivariant spatial
frontier decoding**. Seed each predicted connected component with its highest-
confidence cell, then restrict the next commit candidates to a Chebyshev-one
dilation of the currently committed set. Preserve the original per-boundary
commit quota; if the frontier is too small, expand the dilation radius before
falling back to global confidence. This rule is color invariant and commutes
with translation, rotation, and reflection. Compare it at identical NFE and
AIRV against global random and global confidence remasking on a fixed post-TTT
checkpoint. Only a support-only gain that repeats on the full ARC-1.5/ARC-2
evaluation should justify a learned frontier/position policy. This is a future
inference diagnostic, not evidence for another RL arm yet.

The zero-update diagnostic is now implemented. The decoder computes an
8-connected non-padding support from its first clean proposal, selects every
confidence-maximal seed in each component (including all exact ties), and
then fills the historical fixed commit quota inside the smallest expanding
Chebyshev radius that can satisfy it. Confidence orders cells only within
that radius. Existing commits remain frontier anchors; a global confidence
fill is retained solely as a fail-safe for eligibility changes that eliminate
all reachable anchors. The terminal boundary is forced mask-free. This makes
the spatial rule D4-, translation-, and color-permutation-equivariant while
holding NFE and commit cardinality fixed.

`scripts/run_gh200_w2048_spatial_frontier_screen.sh` compares random,
historical confidence, and spatial-frontier decoding on the same post-TTT
checkpoint, seed, and fixed ARC-1.5 hard20 plus ARC-2 holdout30 AIRV-8 suite. A
label-informed early-pass gain with no pass@8 loss against either control is
required before matched random/frontier AIRV-32. Query labels never enter the
decoder. Core component, rotation-equivariance, quota, stateful-growth,
terminal, conflict, metadata, and launcher tests pass locally (`346`) and in
the isolated GH200 checkout (`343`; the differing count excludes unrelated
clean-tail tests). The isolated checkout is
`repo_w2048_spatial_frontier_20260810`; model, recurrent core, pretrain,
evaluator, and launcher SHA-256 values are
`2d6cbd145ce01b9fa7e92b5121bd117431d6c05dcf31eeaa9ae36a0b462b6ba6`,
`e738d7c74477728112947511771db9d8861804fe431d44d9a57809bf38d09830`,
`c8c06fd5ae4865cd33180b4e0ea28722b79ea04c971b89ca197c0b7c80777433`,
`ba1765559694baf6d6bf0b7a1463182541da049acafd2af51d728de7dc0d65af`,
and `705e4bbe445b60759c87c278ef25a7cc8ce00497058cc91f097d09fefc550eae`.

The AIRV-8 screen is now complete. Spatial-frontier exactly ties random at
every ARC-1.5 and ARC-2 pass cutoff; cell accuracy moves only from `81.1708%`
to `81.3847%`. Historical confidence instead adds one ARC-1.5 task at
pass@2/5/8 (`50% -> 55%`) while preserving the same ARC-2 result and reaches
`81.2651%` cell accuracy. The spatial rule therefore fails its preregistered
gate and receives no AIRV-32 run. This rejects the proposed geometric
constraint for this checkpoint: the computationally optimized implementation
is valid, but restricting commitment to connected frontiers supplies no exact-
match benefit over random remasking.

A batch-192 by 900-cell stress benchmark initially found `3.0955` seconds in
the seed/frontier helper, almost entirely from per-cell Torch scalar
synchronization. The exact same 8-connected traversal now transfers each
batch once and operates on host arrays. Runtime falls to `0.1430` seconds
(`21.6x` faster), of which frontier selection is `0.0240` seconds; quota
equality and all symmetry/model tests remain exact. This prevents a
training-free decoder comparison from paying avoidable multi-minute Python
overhead on the full suite.

The audit has now executed against the real remote artifacts and passed. The
step-5k TTT source checkpoint SHA-256 is
`f603c5d8033712b4df3a2a5260482b157b9fedb4c2a8993efa88a185ce2b4d0b`;
the audited cohort contains exactly 30 tasks, 94 support pairs, and 50 query
outputs. The reusable verifier is `scripts/audit_sdrl_protocol.py`, its two
fail-closed tests cover the valid training loader and a rejected query-loader
configuration, and the realized manifest is
`/lambda/nfs/east-3/arc2026-drm/runs/drm_w2048_step1600k_sdrl_20260809/protocol.json`.

### Score-entropy policy optimization: useful theory, no immediate DRM arm

[Score Entropy Policy Optimization (SEPO)](https://arxiv.org/abs/2502.01384)
derives a policy gradient for continuous-time discrete diffusion from the
model's concrete score. It estimates the otherwise intractable marginal mass
of neighboring states with self-normalized importance sampling, then applies
PPO/GRPO-style clipped advantages to `log s_theta(x,t)_y`. The paper uses four
importance samples in its reported discrete-sequence setup and optionally
adds a pretrained-policy KL term. This is a principled route when only the
terminal distribution and a CTMC score are available.

That motivation does not currently create a cleaner DRM experiment. DRM's
deployed sampler records the exact probability of each sampled color and the
exact sequential Plackett--Luce probability of every remasking decision. Its
trajectory-policy gradient therefore needs neither a marginal-likelihood
surrogate nor SNIS. Replacing DRM token probabilities with a quantity called
a concrete score would be an unfaithful reparameterization, while dropping
the remasking likelihood would regress from the joint action model already
tested by Mask-Aware Policy Gradients. SPG below is the more relevant
marginal-grid control because it explicitly tests whether optimizing final-grid
likelihood differs from optimizing the exact executed trajectory.

Do not queue SEPO on the present GH200 lineage. Revisit it only if DRM moves to
a genuine continuous-time absorbing CTMC sampler whose path probability is no
longer explicitly available. The appropriate test would then compare four-way
SNIS against exact finite-step trajectory replay at matched model calls and
must include the position/remasking policy rather than treating cells as a
fixed-order sequence.

### Sandwiched Policy Gradient for terminal-grid likelihood

[Sandwiched Policy Gradient (SPG)](https://arxiv.org/abs/2510.09541)
addresses a bias that is specific to masked-diffusion policy optimization. For
a positive group-relative advantage, it maximizes the usual variational lower
bound (ELBO) on the sampled completion's marginal likelihood. For a negative
advantage, simply minimizing that lower bound does not guarantee that the true
completion likelihood falls. SPG instead minimizes an evidence upper bound
(EUBO), or a convex EUBO/ELBO mixture, so the two reward directions sandwich
the marginal likelihood. The released
[implementation](https://github.com/facebookresearch/SPG) uses `beta=1.5`, a
`0.5/0.5` mixture, and two Monte Carlo times in its principal mixture setting.

This is not redundant with DRM's exact trajectory REINFORCE: the latter has an
exact likelihood for the *executed denoising actions*, while SPG approximates
the marginal likelihood of the final clean grid after integrating over
forward-corrupted states. It is closest to UDM-GRPO, but adds a different and
confidence-sensitive objective for negative advantages. In particular, its
tokenwise EUBO contains `log mean(p(x_i|z_t)^beta) / beta`, so high-probability
ways of reconstructing a bad completion receive more of the suppression
gradient than very unlikely ones.

The categorical DRM adaptation is now implemented as token objective `spg`.
It reuses pretraining-aligned forward masks and final sampled grids, applies
the ELBO to positive advantages, and applies a configurable EUBO/ELBO mixture
to nonpositive advantages. Because DRM exposes its masking schedule, the
implementation uses the exact Bernoulli mask probability and the exact
discrete cosine-schedule increment for the required `q'(t) I(mask_i)/q(t)`
hazard rather than assuming the released code's linear schedule or estimating
`q(t)` from the realized mask fraction. It uses uniform
spatial corruption rather than the paper's left-to-right text blocks; ARC
canvases have no privileged autoregressive block order, so this is explicitly
an adaptation. One on-policy update, zero position/entropy terms, and isolation
from other dense credit objectives are enforced. Direct tests cover coincident
ELBO/EUBO scores for identical full-mask samples, the stronger high-confidence
negative gradient, partial token coverage, and end-to-end DRM backpropagation.

The prespecified screen should change only the treatment of negative
advantages: `elbo` (`mixture_weight=0`), `mix` (`0.5`), and `eubo`
(`1.0`), all with `beta=1.5`, four uniform forward-mask samples, group four,
two online augmentation views, prompt batch eight, Adam-Atan2 `1e-5`, SFT
anchor `0.25`, and 100 updates. Checkpoints `{50,100}` receive common random
AIRV-32 evaluation; selection is pass@2, pass@1, pass@5, pass@10, then cell
accuracy, followed by random and confidence AIRV-128 confirmation. A beta
sweep is evidence-gated on the mixture beating the matched ELBO arm. This
screen is serialized after phasewise DTM so it cannot contend for the GH200.

### Direct Pass@2 policy optimization for the deployed metric

The current DRM objective rewards each rollout independently, which primarily
optimizes single-draw success even though the user-facing target is top-2.
[Pass-at-K Policy Optimization (PKPO)](https://arxiv.org/abs/2505.15201)
derives an unbiased combinatorial estimator of Pass@K and its gradient. The
later [unified analysis](https://arxiv.org/abs/2510.23049) shows that direct
GRPO_K multiplies ordinary binary GRPO advantages by a leave-one-out
Fail@(K-1) probability. For K=2, a rare correct rollout retains strong credit,
while redundant successes and wrong rollouts in already-covered groups are
downweighted. K=1 exactly recovers binary GRPO.

This is unusually well matched to the ARC deployment target: it directly asks
the policy to place at least one exact solution in a two-draw set. It is not,
however, a diversity reward by itself, and pure exact-verifier PKPO has no
gradient when all candidates in a rollout group are wrong. The first DRM
screen therefore compares three matched arms: ordinary shaped ARC reward,
`0.5` shaped reward plus `0.5` direct exact-grid Pass@2 advantage, and pure
exact-grid Pass@2. The hybrid is the practical primary treatment; the pure arm
tests whether dense cell/shape reward is still necessary.

The implementation computes the exact without-replacement combinatorial
Fail@1 weight among the other group members, rather than substituting the
biased population plug-in `(1-rho)`. It supports any `K <= group_size`, logs
the empirical Pass@K estimate and correct/wrong fail weights, and leaves
ordinary behavior bit-identical at coefficient zero. The prespecified pilot
uses group eight, prompt batch four, two dynamic online augmentation views,
100 updates, Adam-Atan2 `1e-5`, SFT anchor `0.25`, and checkpoints `{50,100}`.
After the verifier audit, every PKPO training call now explicitly uses strict
official-style exactness: target content, target bounding-box dimensions, and
zero colored emissions outside the target box.  Its manifest and checkpoint
validator assert those semantics, so the direct Pass@2 term cannot silently
fall back to the historical padding-blind content match.  The launcher and
metadata regression tests pass locally.
All three arms receive common random AIRV-32 selection by pass@2 first, then
pass@1/pass@5/pass@10/cell accuracy; the winner receives random and confidence
AIRV-128 confirmation.

If a Pass@2 arm beats the matched scalar control, continue its step-100
checkpoint for 100 ordinary shaped-reward updates. This implements the PKPO
paper's exploration-then-consolidation idea as a clean phase boundary rather
than silently changing K inside an optimizer run. Promotion requires the
continuation to retain the Pass@2 gain without degrading Pass@1. This matters
because [prompt-interference analysis](https://arxiv.org/abs/2602.21189)
shows that Pass@K optimization can sometimes improve K-sample success while
hurting pass@1. The screen is serialized after SPG and cannot contend with the
matched 50k conjoint study.

### Fixed-baseline binary Sign credit for dead exact-reward groups

The most direct unresolved weakness in exact-verifier GRPO is not the
transition likelihood but reward centering. [Mask-GRPO](https://arxiv.org/abs/2510.13418)
uses the sampled newly-unmasked token probability and, in its fuller variant,
the probability that remasked cells rank below retained cells. DRM already
uses both sampled token log-probability and an exact Plackett--Luce ordering
likelihood, and the queued boundary-subsampling arm already covers its replay
reduction idea. Reimplementing that likelihood under another name would not
be a distinct experiment.

The newer [binary-reward gradient-starvation
analysis](https://arxiv.org/abs/2605.07689) exposes a genuinely missing arm.
Group-mean centering gives zero exact-reward advantage when all candidates are
wrong (and also when all are right). Its fixed Sign estimator uses the
constant reward baseline `0.5`, equivalently `A = 2r - 1`: every wrong exact
grid receives `-1` and every correct grid receives `+1`. Thus all-fail groups
continue to push probability away from sampled failures instead of silently
consuming an update with zero exact credit. The existing partial ARC reward
and `0.25` SFT anchor make a 50/50 hybrid particularly plausible; pure Sign is
included to test whether dense shaping is still required.

The implemented screen holds the step-1.6M plus TTT-5k source, rollout seed,
prompt batch eight, group four, two complete dynamic online augmentation
views, Adam-Atan2 `1e-6`, position likelihood, entropy regularization, four
replay boundaries, and 200 updates fixed. It compares scalar (`0`), hybrid
(`0.5`), and pure Sign (`1`) coefficients at checkpoints 100 and 200. Every
arm receives random AIRV-32 selection by pass@2 first; a non-scalar winner
must strictly beat the matched scalar pass@2 before AIRV-128 confirmation.
Metrics explicitly report all-fail, all-pass, and mixed exact groups, and the
Sign arm must report active-group fraction `1.0` in its CUDA smoke test.

The user-proposed color-augmented row-wise groups remain a sensible follow-on
through the already implemented row-aligned TA-GRPO path. A second follow-on
should stratify source checkpoints by oracle top-max coverage: a checkpoint
with more exact solutions deeper in its candidate pool is a better test of
rank promotion, while the current source remains necessary as the matched
historical control. Neither idea is folded into the Sign screen, preserving a
single causal change.

[Advantage Collapse in Group Relative Policy Optimization: Diagnosis and
Mitigation](https://arxiv.org/abs/2605.21125) independently motivates the same
dead-group measurement through its Advantage Collapse Rate (ACR). Its AVSPO
intervention injects reward-only virtual samples when a binary group is
homogeneous, recomputes nonzero advantages for the real trajectories, and
adds no policy rollout. For DRM this is not yet a distinct first-line arm.
The paper-matched magnitude is fully specified for a later gate: with group
size `G`, current ACR, and `alpha=0.5`, it uses
`K=ceil(G * ACR^alpha)` clipped to `[1,G]`; all-correct groups receive `K`
virtual rewards descending below one, while all-wrong groups receive `K`
values descending from the paper's `0.1` anchor. Only the `G` real samples
receive gradients. Thus the remaining difference from fixed Sign is adaptive,
bounded magnitude rather than gradient direction or rollout compute.
The fixed Sign estimator already supplies nonzero, directionally equivalent
credit to every all-wrong or all-correct exact group, while the ordinary ARC
reward remains continuous enough to distinguish many all-exact-wrong groups.
Running AVSPO immediately would therefore conflate an adaptive magnitude rule
with a failure mode that may already be repaired by shaped reward and
transformed-view pooling.

The trainer now records the paper's diagnostic explicitly without changing
the optimizer: `rl/exact_advantage_collapse_rate` is the fraction of physical
rollout groups that are all wrong or all correct under the exact verifier;
`rl/shaped_advantage_collapse_rate` applies the same zero-variance test to the
continuous ARC reward before cross-view bundle credit; and the existing
`rl/active_group_fraction` records activity after the configured view-credit
estimator. This three-way decomposition can show whether transformed siblings
recover locally collapsed signal. Durable histories can be audited with
`scripts/summarize_advantage_collapse.py`; it accepts both the new direct ACR
field and the legacy all-wrong plus all-correct components, rejects disagreeing
evidence, and reports early/late windows separately. The matched Sign screen
should be read before adding AVSPO. Only if exact ACR is high and Sign improves
exact ranking should a second matched arm compare fixed `A=2r-1` against
AVSPO's adaptive virtual-sample magnitude at identical real-rollout and update
budgets. If shaped collapse is already low or Sign loses oracle coverage,
AVSPO is not a justified GPU allocation.

### Transform-Augmented and center-only GRPO

The user's proposed color-augmented, horizontally transformed row groups have
a direct recent precedent:
[Transform-Augmented GRPO](https://arxiv.org/abs/2601.22478) pools rollout
rewards across semantically equivalent transformed versions of one problem.
The paper's key motivation applies especially well to ARC: a view-local group
can be unanimously wrong or right and therefore yield no GRPO gradient even
when another color/geometry-equivalent view has mixed outcomes. Pooling all
views restores that signal and empirically produced gains that grew with
Pass@K in the paper.

The previously queued DRM generalized-view estimator couples candidate index
`j` across views when forming a minimum/mean/consistency bundle. Diffusion
samples at index `j` in two views are independent, so that pairing is
arbitrary. The newer
`transform_pooled` view-credit mode reshapes rewards only by
`[prompt, view * candidate]` and gives every transformed rollout the same
pooled prompt baseline. It never pairs candidate indices. Row-aligned views
use task-consistent color permutations and identity/left-right reflection,
with no translation, rotation, or vertical flip; this preserves canonical row
identity for the optional exact-row auxiliary.

An equation-level audit establishes an important boundary: this implements
TA-GRPO Equation 3's joint advantage normalization, but **not** Equation 4's
original-question likelihood anchoring. Replay still evaluates an action in
the transformed prompt/frame that generated it. For language rephrasings, the
paper can score the same response tokens under the original question. An ARC
color permutation or reflection changes the action vocabulary/coordinates, so
a valid anchored version must first invert the complete sampled action path
and then rebuild every recurrent state under the canonical prompt. Scoring the
raw transformed grid under the original prompt would be invalid. Consequently
the queued experiment is a **TA-GRPO-inspired symmetry-pooled** screen; it must
not be reported as paper-faithful TA-GRPO. A fully anchored arm is a separate,
more expensive follow-up, justified only if joint symmetry pooling first shows
useful signal.

There is a second useful control. Ordinary GRPO divides centered binary reward
by each prompt's reward standard deviation, while Dr. GRPO removes that
division. A recent exact
[group-standard-deviation analysis](https://arxiv.org/abs/2607.00152) shows
that these choices deliberately weight difficulty differently rather than
being interchangeable numerical details. For a fixed pooled group size,
center-only credit is proportional to the unbiased REINFORCE leave-one-out
estimator. DRM therefore exposes both `group_std` and `center_only` without
changing trajectory likelihood or action replay.

The prespecified screen holds 64 rollout rows per optimizer update fixed with
prompt batch four, four transformed views, and group four. It compares:

1. view-local standard GRPO under the same row-aligned transformations;
2. TA-GRPO-inspired symmetry-pooled GRPO with group-standard-deviation normalization;
3. symmetry-pooled center-only/Dr. GRPO;
4. pooled center-only credit plus exact-row coefficient `0.5`.

All arms use 100 updates, Adam-Atan2 `1e-6`, SFT anchor `0.25`, and checkpoints
`{50,100}`. Common-random AIRV-32 selects by Pass@2 first, then Pass@32,
Pass@1, Pass@5, Pass@10, and cell accuracy. The winner receives random and
confidence AIRV-128 confirmation. The source is the same coverage-first
checkpoint as the row-aligned pilot; because that source choice uses held-out
query labels, this remains an explicitly diagnostic experiment rather than a
deployable checkpoint-selection rule. The launcher is serialized after the
row-aligned predecessor and writes `TA_GRPO_COMPLETE`. The isolated GH200
checkout passes all seven focused transform/row-alignment tests. Persistent
session `drm_w2048_ta_grpo_20260810` is alive and waits
for the serialized PKPO predecessor; this is queued work, not a result.
The launcher and `rl_run.json` now explicitly record
`paper_equation_3_joint_advantages=true` and
`paper_equation_4_original_prompt_ratio_anchoring=false`, preventing the
partial transfer from being silently upgraded into a stronger claim.

A queue-wide normalized checkout/launcher audit found and removed one duplicate
TA-GRPO waiter before its predecessor completed. The canonical session above
is the only remaining waiter for `repo_w2048_ta_grpo_20260810` plus
`run_gh200_w2048_transform_augmented_grpo.sh`; no other identical
checkout/launcher pairs were present among the live sessions.
The reusable `scripts/audit_tmux_duplicate_launchers.py` now performs this
normalization and exits nonzero on duplicates. Three focused tests cover
unique pairs, aliases, and tmux's literal `\\t` format. The post-cleanup remote
artifact reports 50 parsed launcher sessions, 50 unique pairs, and zero
duplicates at
`runs/drm_w2048_step1600k_conjoint_input_output_50k_20260808/analysis/tmux_duplicate_launcher_audit.json`.
A refreshed live audit after adding and restarting the DPR, Step-GRPO,
Lp-Reg, and TACO waiters parses `57` launcher sessions, finds `57` unique
checkout/launcher pairs, and still reports zero duplicates. The remote GH200
has exactly one CUDA process: the active conjoint AIRV-128 evaluator.

### August 7 stage-aware and latent-reward paper triage

A fresh primary-source scan found three August 7 papers that were not in the
earlier queue. None justifies another immediate accuracy arm, but they sharpen
the interpretation of existing DRM experiments.

[Stage-Guided Per-Step Optimization
(SGPO)](https://arxiv.org/abs/2608.06768) detects early, middle, and late
denoising from SNR curvature and change in prompt/clean-prediction alignment.
It then uses three different rewards: distance from initial noise early,
terminal preference plus directionally modulated adjacent-clean-prediction
change in the middle, and proximity to the frozen pretrained output late. A
literal port is poorly identified for DRM. The ARC sampler commits a fixed
quota of cells at every boundary, so distance from the all-MASK initial state
is largely scheduler-determined rather than learned. Its middle-stage idea is
already bracketed by entropy/boundary selection, exact-progress credit, and
signal-rich timestep windows; its late-stage anchor is the frozen-reference
KL/rehearsal family. The genuinely distinct future ablation would be only a
three-stage *credit gate*: no terminal exact advantage at high mask ratio,
terminal plus adjacent-completion progress in the middle, and frozen-source
KL without terminal reward late. Run it only if current boundary diagnostics
show early/late terminal credit is harmful; otherwise it combines three
already queued variables and is not identifiable.

[PAST](https://arxiv.org/abs/2608.06794) jointly adds intrinsic progress reward
and prompt-adaptive episode termination. Its progress term has the same fixed-
quota degeneracy for DRM, while adaptive termination is already covered more
directly by the halt head and scheduler-policy experiments. It supplies no new
ARC arm unless the learned halt policy first demonstrates calibration beyond
the existing deterministic schedule.

An equation-level audit makes that rejection stronger. PAST defines its
intrinsic reward as squared distance from the initial noise state and then
downweights it with a learned clean/noisy classifier while increasing a frozen-
source KL term. For DRM, distance from the all-MASK canvas is dominated by the
prespecified number of committed cells; rewarding it would mostly pay the
schedule for advancing rather than distinguish correct transformations. Its
second termination signal is text/image semantic alignment, for which ARC has
no label-free analogue beyond the support-conditioned confidence and halt
signals already being measured. The only defensible transfer is therefore a
conditional compute-control study: if Step-GRPO shows calibrated early-exit
signal, use that signal to shorten *training rollouts* and compare equal-update
and equal-forward-call controls. Do not import the distance-from-MASK reward.

[Latent Reward Registers](https://arxiv.org/abs/2608.03929) prepend independent
readout tokens to a frozen diffusion transformer, train them to predict
terminal preference from noisy states, and use their gradients for on-policy
distillation or inference steering. DRM's path critic and Monte-Carlo Pass@4
critic already test the central claim with pooled recurrent decode latents,
and both discard the head for ordinary AIRV. Register-token capacity or
reward-gradient inference should be considered only if those heads show
useful high-noise calibration but pooling is the bottleneck. Until then, a
register arm would change head architecture and deployment simultaneously.

The paper's actual supervision is pairwise ranking, not calibrated scalar
reward regression: paired clean samples share the same noise level and noise
realization, the frozen backbone stays fixed, and a noise-aware Thurstone loss
trains only registers/readout. Its RG-OPD target then adds a detached reward
gradient to the frozen reference one-step mean, with the correction RMS-matched
to that reference displacement. A literal DRM port cannot add this vector to
the discrete grid transition. It could perturb the continuous recurrent
`decode_latent`, but that state feeds future generator calls, so the resulting
inference policy would no longer be a disposable training-only head.

If the existing critics pass their calibration gates, the next identified
experiment should therefore be two-stage and support-only. First compare
mean-pooled features against small position-free register readouts using
same-task correct/wrong rollout pairs, shared boundary/noise conditions, and
held-out-task pairwise accuracy at early/middle/late mask ratios. Only if
registers materially improve high-mask ranking should a second diagnostic
differentiate the score with respect to `decode_latent` and test whether a
small RMS-matched perturbation improves fresh suffix exact-success probability.
That suffix test supplies a causal gate before either RG-OPD training or
reward-guided AIRV changes the deployed sampler.

### JustGRPO-inspired fixed raster exploration

[The Flexibility Trap / JustGRPO](https://arxiv.org/abs/2601.15165) reports
that a diffusion language model can use arbitrary generation order to bypass
high-uncertainty branching tokens during RL exploration. Its remedy is to use
a fixed autoregressive order for GRPO training while retaining native parallel
diffusion decoding at inference. This is meaningfully different from DRM's
current policy, which samples both a color at every cell and a
Plackett--Luce position prefix at each denoising boundary.

A literal JustGRPO port is not appropriate for the width-2048 ARC model:
token-by-token raster generation would require up to 900 DRM calls per grid,
versus the current 16 denoising calls, and text's left-to-right logical order
has no canonical 2-D analogue. The bounded ARC adaptation therefore keeps the
existing 16-step mask schedule but deterministically commits each scheduled
row-major prefix. Token proposals remain stochastic and parallel. The fixed
position action has log-probability exactly zero; uncommitted proposals are
marginalized from its exact action likelihood. AIRV remains completely
unchanged and uses native random or confidence remasking, so this is a
training-only exploration scaffold rather than a slower deployed decoder.

Because augmentation translation would move a small target away from the
front of the raster scan, fixed-raster training is restricted to row-aligned
color permutations and identity/left-right reflection. Three matched arms
separate the causal effects:

1. sampled position order plus the usual position-policy loss;
2. sampled position order with token-only policy loss;
3. deterministic raster order with token-only policy loss.

All arms use faithful transform-pooled GRPO, four views, group four, prompt
batch four (64 rollout rows/update), 100 updates, Adam-Atan2 `1e-6`, and SFT
anchor `0.25`. Checkpoints `{50,100}` receive common-random AIRV-32 selection
by Pass@2, Pass@32, Pass@1, Pass@5, Pass@10, then cell accuracy; all arm
winners receive random and confidence AIRV-128 confirmation. The screen waits
for the TA-GRPO predecessor and writes `FIXED_RASTER_GRPO_COMPLETE`.

### ESPO sequence-ELBO replay

[ESPO](https://arxiv.org/abs/2512.03759) supplies a cleaner likelihood ratio
for discrete diffusion than multiplying ratios for DRM's many intermediate
token and position decisions. It treats the complete sampled answer as one
sequence action. For each answer, the ARC implementation estimates a
per-clean-token sequence log likelihood with forward-corruption Monte Carlo,
forms a ratio against a behavior score cached before any update, clips that
single ratio, and adds the paper's nonnegative k2 penalty relative to a frozen
copy of the source model. Credit uses the paper's leave-one-out reward baseline
without within-group standard-deviation normalization.

The implementation uses two-node Gauss--Legendre time quadrature with a fresh
Bernoulli corruption mask at each node. This is a variance-reducing ARC
adaptation of the paper's one-sample estimator; every selected token is still
weighted by the exact scheduler mask probability. A two-pass gradient replay
first differentiates the small sequence objective with respect to selected
token log probabilities and then replays one width-2048 corruption graph at a
time. This is first-order exact and avoids retaining all Monte Carlo activation
graphs simultaneously.

Four arms separate the useful parts of ESPO: one fresh sequence-ELBO update
per rollout batch with no KL, two cached updates with no KL, and the paper-like
two cached updates with frozen-source k2 coefficient `0.01`, plus a matched
two-update StableDRL treatment. The latter clips estimated log ratios
unconditionally to `[-5,5]`, normalizes them separately within every prompt's
group, detaches those weights, and averages the resulting per-prompt
convex-combination score gradients. It therefore implements the paper's
score-function direction without differentiating through the normalizer.

Before any formal arm, one-step CUDA probes run the exact StableDRL workload at
prompt batches `{8,16,24}` and record rollout rows/second plus peak
allocated/reserved CUDA memory. The launcher selects maximum throughput while
preferring at least 8 GiB of GH200 headroom. This replaces the earlier assumed
prompt batch 16 and makes all formal arms inherit the empirically selected safe
batch. They use 100 fresh rollout batches, group four,
Adam-Atan2 `1e-6`, no SFT or other policy auxiliaries, and checkpoints at
rollout batches 50 and 100. The one-update arm therefore has 100 optimizer
updates and each two-update arm has 200; both counts are recorded explicitly.
AIRV-32 selects each arm's checkpoint by Pass@2 first, followed by Pass@32,
Pass@1/5/10, and cell accuracy, then random and confidence AIRV-128 confirm all
four arm winners. The source remains the label-informed coverage-first DRM
checkpoint, so checkpoint-source selection is diagnostic rather than
deployable. The launcher waits for the fixed-raster screen and writes
`ESPO_COMPLETE`. Core StableDRL, metadata, launcher, and strict-PKPO focused
tests pass locally; no StableDRL accuracy result exists yet.

### wd1 ratio-free weighted policy optimization

[wd1](https://arxiv.org/abs/2507.08838) removes the noisiest part of diffusion
PPO/GRPO: it never estimates an old/current policy ratio. It centers verifier
rewards within each rollout group, forms positive weights
`softmax(psi * advantage)` and negative weights
`softmax(-psi * advantage)`, then raises the current diffusion likelihood of
the former while explicitly lowering the latter. If every completion has the
same reward, the two distributions coincide and the gradient is exactly zero.
The reported best setting uses `beta=0`, so it also omits a frozen reference
model. The implementation was audited against official repository commit
`1a2e254fa8d258822a63942fd7eac680100b1789`.

There is one important ARC-specific ambiguity. The released trainer normalizes
the positive and negative weights over the complete rollout batch, even though
advantages are centered per prompt. That makes unrelated ARC puzzles compete
for a fixed weight budget. The screen therefore retains this paper-faithful
`global` arm and adds a `group` arm that normalizes independently per puzzle.
Both score only the current policy. A fresh forward-corrupted final completion
provides a length-normalized categorical log likelihood; a one-cell fallback
prevents a zero-mask draw without changing any reward.

The paper's extension, wd1++, applies the same objective to intermediate clean
completions sampled during denoising. DRM supports a direct native version:
each rollout batch uniformly selects one of its 16 actual scheduled boundaries,
retains the full stochastic token proposal at that boundary, scores that grid
with the ARC verifier, and replays its log likelihood only on cells that were
still masked in the boundary state. This is not a forward-corrupted final-grid
surrogate and it does not introduce a position-policy likelihood.

Four arms separate global versus per-puzzle weights, one versus two optimizer
updates per rollout batch, and final versus intermediate completion training:
`wd1_global1`, `wd1_group1`, `wd1_group2`, and `wd1pp_group1`. They use 50
rollout batches, checkpoints `{10,20,50}`, prompt batch 16, group four (64
completions per batch), Adam-Atan2 `1e-6`, `psi=1`, and no SFT, reference, KL,
position, entropy, or auxiliary credit loss. AIRV-32 selects each arm's
checkpoint by Pass@2 first, then Pass@32, Pass@1/5/10, and cell accuracy;
random and confidence AIRV-128 confirm every arm winner. The source is still
the label-informed coverage-first checkpoint, so source selection remains a
diagnostic choice rather than a deployable rule. The launcher waits for ESPO
and writes `WD1_COMPLETE`.

### Ground-truth-margin order distillation: oracle-gate before implementation

[Where-to-Unmask](https://arxiv.org/abs/2602.09501) separates token choice
from position order and defines `Gt-Margin` as the probability of the gold
token minus the strongest competing token at each masked position. It then
distills the oracle order into a listwise ranking planner and uses that planner
only in the first half of generation. This is supervised planner distillation,
not RL, but it attacks the same position-action problem as DRM's mask-aware
policy gradient without on-policy reward variance.

It should not be queued blindly for ARC. The paper's learned planner improves
GSM8K and MATH but is worse than ordinary Margin on Sudoku (`0.085` versus
`0.110`), the closest reported structured-grid task. Its controlled decoder
also commits one token per step, whereas DRM commits a scheduled subset over
16 boundaries. A literal 900-step port would be compute-irrelevant to the
deployed ARC sampler.

Use a cheap oracle gate first. On whole-task-held-out support transformations,
run the existing 16-boundary DRM schedule with identical greedy token choices
and commit counts, changing only the position score among random, ordinary
margin, and gold-token margin. Labels are permitted only in this explicitly
oracle diagnostic and never on official query outputs. Compare exact, shape,
and cell accuracy plus the fraction of early committed cells that are correct.
If Gt-Margin does not materially beat ordinary margin, reject the planner. If
it does, train a frozen-DRM scalar ranking head on dynamic online support
augmentations, supervise only masked positions with listwise targets, and use
the planner only during the first 50% of inference before switching to
ordinary margin. Require whole-task held-out ranking NDCG and AIRV-8 gains
before AIRV-32. This gate avoids spending a GH200 run on a planner whose own
paper already exposes a structured-reasoning failure mode.

The oracle gate is implemented in
`scripts/analyze_drm_gt_margin_order_gap.py`. It samples mask ratios
`{0.25,0.50,0.75}`, compares random, top-probability, ordinary-margin, and
Gt-Margin prefixes at commit fractions `{0.10,0.25}`, and reports both all-cell
and structural-cell (`gold != 0 or prediction != 0`) precision. The promotion
gate is a mean structural early-commit advantage of at least three percentage
points over the better label-free heuristic with at least 200 selected cells.
Its data is the canonical aug0 support set with fresh online augmentations and
a whole-task 80/20 split; its manifest asserts zero query-label loading, zero
DRM updates, and that oracle scores are not deployable. The persistent launcher
`scripts/run_local_w2048_gt_margin_order_gap.sh` is live behind
`PRISM_SCREEN_COMPLETE`, so it cannot race the existing local queue.

### FreeCorrection cumulative likelihood: useful idea, unsafe cheap proxy

[Training-Free Self-Correction](https://arxiv.org/abs/2602.02927) reports that
deterministically remasking cells with the lowest *accumulated* reevaluated
token likelihood outperforms current-step or stochastic scores. The important
detail is that the likelihood of an already generated token `x_i` is evaluated
with position `i` masked, conditioning on the rest of the current state. A
single ordinary DRM forward conditions on `x_i` itself, so accumulating those
logits would be a leakage-prone copy-confidence proxy rather than the paper's
criterion. Exact leave-one-out scoring would require up to 900 counterfactual
states per boundary and is not competitive with AIRV.

Do not add a misleading one-forward approximation. PRISM's trained scalar
quality head and NAVIRA's explicit completed-draft score/remask/regenerate
path are the more defensible first test. Revisit FreeCorrection only if a
batched row/block leave-out diagnostic shows that 30 row-masked states retain
the error-ranking advantage over current confidence at tolerable cost.

That gate is now implemented in
`scripts/analyze_drm_group_leaveout_quality.py`. It generates two genuine
native 16-step DRM drafts for every whole-task-held-out, dynamically augmented
ARC-2 support prompt. It then measures each current draft token after masking
its entire row, its entire column, or its non-overlapping 5-by-5 block. Thus
the token being judged is never present in the context used to score it. This
avoids the invalid shortcut of leaving the uncorrupted portion of a gold
support target in the completed-draft context. Completed-draft current-token
probability, top probability, and margin are retained as the actual deployed
confidence baselines, even though their self-conditioning may be optimistic.

The diagnostic is zero-update and support-only; official query labels are
never loaded or used for selection. It tests 32 held-out prompts with two
stochastic drafts each and bottom-quality fractions `{0.10, 0.25}`. Promotion
requires the best structured leave-out score to beat the best completed-draft
confidence baseline by at least `0.02` correctness AUC and `0.05` mean
selected-error precision, with at least 200 structural cells.
Rows and columns cost 30 counterfactual states each and 5-by-5 blocks cost 36,
far below exact 900-cell leave-one-out scoring while preserving the essential
no-self-conditioning property. Only a passed gate justifies adding cumulative
leave-out scores to an AIRV decoder; a failed gate rejects the approximation
rather than weakening the criterion post hoc.

The persistent launcher is
`scripts/run_local_w2048_group_leaveout_quality.sh`. It writes only under the
external 8-TB run volume, validates the established post-TTT checkpoint hash,
and waits for `GT_MARGIN_ORDER_GAP_COMPLETE`, keeping the local queue strictly
serialized behind PRISM and the oracle order diagnostic. Five focused tests
cover mask partitions, MASK-class exclusion, batched partition restoration,
low-quality ranking, and the support-only queue contract; the current complete
local DRM suite, including the later three-path uncertainty gate, passes 995
tests.

### PRISM quality head plus decoupled NAVIRA correction

[PRISM](https://arxiv.org/abs/2510.01384) supplies a direct version of the
earlier proposal to train a head that predicts whether each generated cell is
correct. Its target is not a learned task-level reward: for a support output
`x`, a masked state `z`, and a model-sampled token `y_i`, the scalar target is
`1[x_i = y_i]`. The resulting BCE-trained head estimates per-cell quality from
the frozen DRM's final hidden state. This is supervised post-training rather
than RL, but it provides a stronger state-dependent critic for later remasking
or policy optimization than the model's own maximum softmax probability.

The first ARC implementation deliberately freezes every DRM parameter and
trains only a zero-initialized LayerNorm-plus-linear scalar head. Whole task
identifiers, not augmented rows, are split 80/20 between training and
calibration. It uses support outputs only, never query labels, and applies one
fresh complete ARC augmentation online per prompt. Following the paper's best
fixed-compute ablation, each source state uses `k=4`, `n_y=8`, and nucleus
sampling `p=0.9`. Checkpoints every 25 steps through step 200 are calibrated
against generation-time token probability, current-state probability,
confidence margin, and negative entropy.

Because the deployable decoder performs one explicit score pass on a complete
draft, its primary head-training distribution masks exactly four valid cells,
samples all four, and scores the resulting completed draft at diffusion time
one. This is a documented ARC/NAVIRA hybrid rather than a literal reproduction
of PRISM's partially masked inference loop. A `paper_masked` diagnostic remains
available in the trainer. Keeping the distributions explicit prevents a head
that looks calibrated on heavily masked states from being silently used on a
completed grid.

Promotion is fail-closed. A milestone needs at least 20 correct and 20
incorrect held-out sampled cells, AUC at least 0.02 above every label-free
baseline, one-cell error recall at least 0.05 above the best baseline, and
lower Brier score. Only then does the launcher test deterministic and
stochastic learned-quality remasking at forward-call budgets 17 and 33 on
AIRV-8. The learned selector must beat ordinary decoding plus random,
confidence, and stochastic-confidence NAVIRA controls at the identical budget
before AIRV-32 confirmation. Inference uses
[NAVIRA](https://arxiv.org/abs/2606.06031)'s decoupled score--remask--regenerate
sequence, so erroneous draft cells cannot remain in the context used to
regenerate themselves.

The implementation is in `models/drm_rl.py`,
`models/recursive_reasoning/rm.py`, `pretrain.py`, and
`scripts/train_drm_prism_quality.py`. The serialized launcher is
`scripts/run_local_w2048_prism_quality.sh`; its artifacts live on the external
8-TB volume and it waits for the existing local x-flow policy terminal marker,
so it cannot race another GPU job. A passed head may later be used as a critic
feature or remasking action score in GRPO, but this calibration experiment is
not itself counted as an RL result. The focused PRISM/refinement/model tests
pass 147 cases. The later complete suite, including the support-only Gt-Margin,
structured leave-out, and three-path uncertainty gates plus the conjoint-to-RL
transfer contract, passes 995 cases after adding the matched endpoint-geometry
launcher and factorial interaction analyzer.

### Conjoint-to-RL transfer must be factorial, not winner-selected

The existing post-conjoint RL queue is deliberately **not** redirected to a
conjoint checkpoint. “Post-conjoint” in those launchers describes queue order;
the arms retain the established step-1.6M post-TTT source so their objectives
remain comparable with the earlier control and with one another. Silently
replacing that source after reading the full conjoint results would conflate a
new policy objective with a different pretraining and TTT lineage.

The useful follow-up is instead a two-source factorial. Take both the
matched-control post-TTT checkpoint and the practical
`input_denoising_lite_annealed_aux` post-TTT checkpoint, apply the identical
prespecified RL recipe to each, and measure within-source RL-minus-no-RL
deltas. The causal quantity is then the interaction of those deltas: whether
conjoint pretraining changes the benefit of RL. Choosing only whichever
checkpoint has higher AIRV-32 query accuracy before RL is forbidden, because
that would make the source label-informed and would not answer the interaction
question.

`scripts/select_conjoint_rl_transfer_sources.py` implements the fail-closed
handoff. It consumes the completed full-suite `combined_summary.json`, requires
query-label-free TTT provenance and the clean annealed endpoint, extracts both
AIRV-32 post-TTT step-6,250 sources, validates their architecture flags and
distinct SHA-256 identities, and records their query metrics only as the
no-RL baselines. It always returns both sources and declares
`winner_selected_before_rl=false`. Four focused tests cover the paired-source
contract, query-label isolation, matched TTT step, and architecture identity.
No transfer training is launched before the real full-suite summary exists;
the established fixed-source RL queue remains unchanged and cannot be
accidentally converted into this separate experiment.

The matched ordinary-continuation control has now completed its 6,250-update,
100,000-support-example TTT stage and its full AIRV-32 evaluation. ARC-1.5
hard100 pass@1/2/5/10/32 is `26.00/29.00/29.00/30.00/32.00%`; full ARC-2 is
`3.7500/4.0278/4.4444/4.4444/5.6944%`. The evaluator's ARC-2 metric averages
query exactness inside each task before averaging 120 tasks; the stricter
all-query task-solve count is four tasks through top two and five through top
32. Coverage is exact: 100 ARC-1.5 queries and 172 ARC-2 queries, 220 task
identifiers, and 272 diagnostic rows. Combined valid-cell accuracy is
`79.3986%`, mean best shape-aligned cell accuracy is `73.9581%`, and ranked
top-two shape coverage is `91.00%` on ARC-1.5 and `81.9767%` on ARC-2. The
metrics and candidate-diagnostic SHA-256 values are
`0bf2e1cc41dbffe8d928f6941e8b41fc65e97936916d1d23da005a17adeccbe3`
and `dbb602f720c8d1305cc12344d09d162f5b228aa58ed51cd02ac17b9b752ab758`;
the step-6,250 checkpoint is 413,575,954 bytes with SHA-256
`5cacc9fc0d16321914c6f6276a6f291e62b87db8bea6c80a616f2054f6fdeea1`.
The complete four-arm matched result is now:

| Post-TTT AIRV-32 arm | Combined p1 | p2 | p5 | p10 | p32 | ARC-2 p2 | ARC-2 p32 | Cell acc. | Oracle queries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Step-1.6M source, matched TTT | **15.8333%** | 16.2879% | **18.1061%** | **18.7879%** | **20.3788%** | 4.0278% | 6.5278% | 78.3415% | **48/272** |
| Matched ordinary control | 13.8636% | 15.3788% | 15.6061% | 16.0606% | 17.6515% | 4.0278% | 5.6944% | **79.3986%** | 41/272 |
| Conjoint, clean/no-aux TTT | 14.0909% | 14.6970% | 15.8333% | 16.7424% | 18.1061% | 4.4444% | 6.5278% | 78.5312% | 43/272 |
| Conjoint, annealed TTT | 14.7727% | **16.3636%** | 16.9697% | 17.4242% | 18.5606% | **5.8333%** | **9.0278%** | 76.9734% | 45/272 |
| Conjoint, continued input auxiliary | 12.5000% | 15.3788% | 16.7424% | 16.9697% | 17.6515% | 4.0278% | 5.6944% | 78.6515% | 41/272 |

The continued-auxiliary arm is a completed negative control. Its raw exact-
query curve is `28/35/38/39/41`; it ties the ordinary control at pass@2 and
pass@32 but falls at pass@1, with six gains and six losses inside the pass@2
tie. Relative to annealed TTT it loses `6/3/2/3/4` queries at the five cutoffs
and returns ARC-2 pass@32 to the control value. Clean endpoint consolidation,
not permanent input corruption, is therefore part of the promoted conjoint
recipe. The final source-TTT control has also completed AIRV-32. It is stronger
on ARC-1.5 (`30/31/34/35/37%`) and on combined pass@1/pass@32, whereas
annealed conjoint is stronger on ARC-2 (`4.5833/5.8333/6.1111/6.9444/9.0278%`)
and narrowly stronger on combined pass@2. Annealed minus source ARC-1.5
pass@32 is `-7` points with task-clustered interval `[-13,-2]`, while ARC-2
pass@32 is `+2.5` points with interval `[-0.8333,+6.25]`. This suite split
makes policy retention and ensemble coverage part of the RL decision rule.
The triggered AIRV-128 confirmation is complete.  At the full budget the
matched comparison is:

| Post-TTT AIRV-128 arm | Combined p1 | p2 | p5 | p10 | p128 | ARC-1.5 p2 | ARC-1.5 p128 | ARC-2 p2 | ARC-2 p128 | Cell acc. | Shape acc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Matched ordinary control | 14.7727% | **18.3333%** | **20.1515%** | 21.0606% | **23.1061%** | **33.00%** | **40.00%** | **6.1111%** | 9.0278% | **79.4551%** | 8.3183% |
| Conjoint, clean/no-aux TTT | 13.6364% | 15.3788% | 17.1970% | 18.1061% | 20.1515% | 28.00% | 36.00% | 4.8611% | 6.9444% | 78.5696% | 8.0300% |
| Conjoint, annealed clean-tail TTT | **15.4545%** | 17.2727% | 19.5455% | **21.5152%** | **23.1061%** | 31.00% | 38.00% | 5.8333% | **10.6944%** | 76.8584% | **9.9027%** |

The clean-tail treatment is therefore not a uniform accuracy winner.  Against
the matched ordinary control it changes combined pass@1/2/5/10/128 by
`+0.6818/-1.0606/-0.6061/+0.4545/0.0000` percentage points.  Its strongest
direction is ARC-2 breadth: ARC-2 pass@1/5/10/128 changes by
`+2.0833/+1.3889/+2.5000/+1.6667` points, while ARC-1.5 loses one to three
points at the same depths.  The paired 100,000-sample task-cluster bootstrap
interval for combined pass@2 is `[-4.0152,+1.8182]` points.  ARC-2 pass@10 is
the sharpest positive diagnostic at `+2.5` points with interval
`[+0.4167,+5.4167]`, although the paired sign-flip test remains inconclusive
(`p=0.1253`).  Candidate coverage changes from `55/272` to `56/272`; mean
correct rank among covered queries improves slightly from `6.82` to `6.61`,
but the treatment also creates and loses individual top-two solutions.

This supports the user's train/deploy-matching rule more strongly than it
supports conjoint denoising itself: if input corruption is used during TTT,
anneal both its rate and auxiliary coefficient to zero, reserve a genuinely
clean consolidation tail, and run inference with the original clean input and
no input adapter.  Permanent input corruption remains rejected by the
AIRV-32 negative control.  Whether early conjoint corruption beats ordinary
clean TTT remains unresolved and should be tested by the prespecified
factorial rather than inferred from this heterogeneous ARC-1.5/ARC-2 tradeoff.
The factorial remains gated on the final summary plus strict identity audit.

The corresponding outcome analysis is implemented in
`scripts/analyze_conjoint_rl_interaction.py`. It requires the four complete
candidate-diagnostic cells `{control, conjoint} x {no RL, identical RL}` to
have the same AIRV count and exactly the same ARC-1.5 hard-100 and full ARC-2
query identities. It reports task-averaged pass@1/2/5/10/max, paired-bootstrap
RL effects within each source, and the paired interaction of those effects;
the prespecified primary statistic is the full ARC-2 pass@2 interaction. This
keeps a possibly stronger conjoint baseline from masquerading as an RL gain.
It also decomposes each within-source change into new and lost oracle coverage,
promotion of an already-covered answer into top-2, demotion out of top-2,
mean correct-answer rank and vote changes on common-covered queries, candidate
diversity, and rank-bucket transitions. This directly distinguishes solution
discovery from the candidate promotion seen in earlier DRM RL experiments.
The report now also emits the four actual factorial-cell scores for every
cutoff and a combined 220-task row, alongside the separate ARC-1.5 and ARC-2
rows. This makes the interaction auditable in the same full-table context as
the source experiments instead of exposing only derived deltas. Six focused
tests cover a positive interaction, mismatched queries, mismatched
AIRV counts, invalid correct ranks, diagnostic-row order invariance, and an
existing candidate's rank/vote promotion.

The executable factorial is now
`scripts/run_gh200_w2048_conjoint_rl_transfer_factorial.sh`. It fixes the RL
recipe *before* reading the conjoint results to the prior top-2-selected
generalized-GRPO AdamW step-125 setting: batch 8, group 4, two complete online
augmentation views, local and cross-view coefficients 1, SFT coefficient
0.25, four retained boundaries, learning rate `1e-6`, and seed `820081`.
Both sources train on the same 758 support rows and receive identical fixed
AIRV-32 evaluation over all 100 ARC-1.5 hard tasks and all 120 ARC-2 tasks.

Conjoint checkpoints exposed one necessary integration detail: their full
training-mode forward requires explicit input-reconstruction controls, while
ordinary RL rollouts and inference intentionally use clean inputs. The RL
trainer now supplies a separate clean SFT batch with a zero corruption mask,
zero input-auxiliary scale, and effective clean probability one. A real
30-by-30 conjoint-model backward test verifies finite shared-solver gradients
and no input-denoiser gradients. The adapter is temporarily frozen during this
forward rather than merely multiplying its loss by zero: otherwise AdamW would
still apply decoupled weight decay to explicit zero-gradient tensors and alter
an unused module. A regression test now takes a nonzero-weight-decay optimizer
step and requires every adapter tensor to remain bitwise unchanged. This
preserves the identical `0.25` SFT
anchor instead of weakening only the conjoint cell of the factorial.

The isolated remote checkout is
`repo_w2048_conjoint_rl_transfer_20260810`; its trainer, pretrain core, DRM-RL
module, and recurrent-model hashes match the validated local sources. Fourteen
focused remote tests and syntax/compile checks pass. The persistent tmux
session `drm_w2048_conjoint_rl_transfer_factorial_20260810` waits for a new
strict identity-only pre-TTT audit, which itself waits for the conjoint
full-suite completion marker, and remains the immediate RL successor.
The denoising-progress launcher waits for this factorial's terminal marker,
so the reordering preserves exactly one GPU-producing frontier. This promotes
the direct conjoint-by-RL causal question ahead of unrelated objective screens
without changing either experiment's data, checkpoints, hyperparameters, or
selection rule. Intended artifacts live under
`runs/drm_w2048_conjoint50k_rl_transfer_factorial_20260810/`. This is queued
work, not a result.

The practical annealed source has now completed its prespecified AIRV-32
evaluation and justifies retaining this factorial. Against the matched
ordinary source it raises full ARC-2 pass@2 `4.0278% -> 5.8333%` and pass@32
`5.6944% -> 9.0278%`; combined pass@2 rises `15.3788% -> 16.3636%` and oracle
query coverage `41 -> 45`. It also lowers cell accuracy
`79.3986% -> 76.9734%` and ARC-1.5 pass@32 `32% -> 30%`. Identical RL on both
sources can now answer a concrete question: does rank-promoting generalized
GRPO preserve or amplify the annealed source's ARC-2 coverage advantage, or
does it merely trade away a different set of ARC-1.5/dense behaviors? The
factorial remains necessary; selecting the annealed source alone would
confound a stronger no-RL baseline with an RL effect.

The fixed-denoising TTT mismatch control has now completed as well. It keeps
input corruption and reconstruction supervision active for all 6,250 TTT
updates but bypasses the adapter at clean inference. Combined
pass@1/2/5/10/32 is
`12.5000/15.3788/16.7424/16.9697/17.6515%`; ARC-2 is
`2.0833/4.0278/4.8611/5.2778/5.6944%`. It exactly ties the matched ordinary
control at pass@2 and pass@32 and covers the same 41/272 exact queries, while
lowering cell accuracy `79.3986% -> 78.6515%`. Thus fixed conjoint corruption
does not explain the annealed arm's gain. The evidence specifically favors
annealing corruption and auxiliary reconstruction to zero, finishing on clean
inputs, and using clean inference. The task-level paired audit finds six
pass@2 gains/six losses and ten pass@32 gains/ten losses; both deltas are zero
with sign-flip `p=1`. Top-two shape coverage also falls by `1.1029` points.
Metrics and candidate-diagnostic SHA-256
values are
`ef13d22fea4feaa86cbf0e6769a91b05c161c447b505f9afd3d63f99164367d2`
and
`ed4711d8b4121c655715c90f2ff3b147921adcba2794a3e5552e7720b50b714c`.

### Live serialized-queue integrity audit, corrected 2026-08-10

The post-conjoint queue was re-audited against live tmux sessions, launcher
wait paths, and remote terminal markers. The August 9 snapshot was not fully
serialized: both the tree branch and TA-GRPO could wake directly from the
row-aligned marker. Neither downstream branch had begun GPU work when this was
found. The idle TA-GRPO waiter was stopped and relaunched after changing its
predecessor to PKPO. The corrected dependency graph is acyclic and has one
GPU-producing frontier:

1. conjoint full evaluation -> strict identity-only pre-TTT audit ->
   conjoint-by-RL factorial ->
   denoising-progress -> entropy-boundary ->
   trajectory-delta -> GSPO-4 -> path critic -> conditional GSPO-12;
2. GDSD/TLC -> conditional EGSPO-SA -> pairwise DPO -> TraFL -> RSPO ->
   consolidated outcome-RL table;
3. row-aligned GRPO -> tree-TMPO -> DiSPO -> compute-matched random-boundary
   control -> UDM-GRPO;
4. conditional continuous-time RTG, which always writes either
   `CONTINUOUS_TIME_RTG_RL_COMPLETE` or `CONTINUOUS_TIME_RTG_SKIPPED`;
5. DGA -> learned revocable unmasking scheduler -> UDM+DiPOD -> matched
   GDPO-inspired quadrature DiPOD;
6. compute-matched LIFT-inspired TTT, then GROW and matched-component SD-RL;
7. evidence-gated dOPSD, which preserves its denoising-progress/GDSD evidence
   gate but cannot run until the final SD-RL marker, then either runs from its
   isolated checkout or writes a skip marker;
8. cached-behavior SLIM-RL scheduled/strict-tau/progress-floor screen, which
   waits for either dOPSD terminal marker;
9. PKPO -> TA-GRPO -> fixed-raster control -> ESPO -> wd1/wd1++;
10. conditional d-TreeRPO positive-sibling distillation, which accepts the
    final wd1 marker and writes either a complete or skipped marker;
11. RemeDi dense confidence SFT and compute-matched remasking screen, which
    accepts either d-TreeRPO terminal outcome and performs no solver update.
12. conditional RemeDi-prior residual scheduler GRPO, which runs only after
    both held-out confidence calibration and AIRV-32 precursor gates pass;
    otherwise it writes a terminal skip marker without using the GPU.
13. latent-UPM scheduler GRPO, which waits for both scheduler predecessors and
    changes only the controller representation from logit summaries to frozen
    final DRM cell states.
14. fixed-baseline binary Sign exact-verifier RL, which waits for latent UPM
    and compares matched scalar, 50/50 hybrid, and pure Sign credit without
    changing rollout generation or the pretrained/TTT source.
15. Monte-Carlo Pass@4 exact prefix-critic RL, which waits for fixed Sign and
    compares learned adjacent-state progress credit with the already matched
    shaped-reward GAE critic while discarding the head at inference.
16. TP-GRPO-inspired retained-boundary credit, which waits for the Pass@4
    critic and compares adjacent one-shot completion changes alone against the
    same local rewards with sign-defined turning-point aggregation.
17. after the final self-reset diagnostic, a frozen-source rehearsal control
    compares no reward tilt with a fixed `h=0.5` reward tilt while preserving
    the exact source as both rollout policy and forward-KL reference.

### Frozen-source forward-KL rehearsal control

[Diversity-Preserving Hybrid RL](https://arxiv.org/abs/2509.07430) separates
near-perfect reference-policy trajectories from exploratory trajectories. Its
rehearsal side applies forward `KL(reference || policy)` to preserve successful
behavior, while its exploratory side receives policy optimization without the
same divergence penalty. The transferable point for DRM is not simply “use
forward rather than reverse KL.” A later analysis,
[KL-Regularized Reinforcement Learning is Designed to Mode Collapse](https://arxiv.org/abs/2510.20817),
shows that regularization strength and the reward/reference probability scale
still determine whether modes are retained. ARC also has one deterministic
official output per query, so MARA-style multiplication of equally correct
language modes is not the first intervention to test.

The queued categorical DTM adaptation already contains the relevant anchor:
on every forward-masked state it computes
`KL(pi_reference || pi_policy)` plus a reward-tilted sampled-completion term.
Its telemetry had incorrectly called that quantity `dtm_reverse_kl`; the code
now reports the mathematically correct `dtm_forward_kl` and keeps the old key
as a compatibility alias. The existing DTM default is unchanged: its teacher
and student are replaced by an EMA student at each 100-update phase boundary.

The new causal control instead sets `dtm_reference_update=frozen_source`.
The exact step-1.6M plus TTT-5k source generates every rollout and remains the
forward-KL teacher for the complete 200-update run. Two matched arms use
`h=0` and `h=0.5`; therefore their difference isolates reward tilt over the
same support SFT anchor, while comparison with phasewise DTM tests whether
teacher promotion is necessary for exploration. Both retain prompt batch
eight, group four, two complete dynamic-online views, three uniform
forward-corruption samples, Adam-Atan2 `1e-5`, SFT `0.25`, and fixed-seed
random AIRV-32 selection at steps 100/200. The selected checkpoint receives
random/confidence AIRV-32/128. Exact pass@2 is primary; pass@max coverage,
unique candidates, and correct-answer rank are mandatory diagnostics. A
pass@2 improvement accompanied by lost pass@max coverage fails the gate.

This is called **frozen-source rehearsal**, not paper-faithful DPH-RL: DRM does
not yet maintain separate near-perfect and exploratory replay buffers. It is
the smallest controlled test of the paper's coverage-preservation mechanism
against the failure observed in token-exact RL, where one marginal correct
candidate vanished while already-solved candidates became more confident.

The completed full-suite conjoint study supplies stronger empirical support
for this gate. A label-blind equal-source ensemble of the matched control,
clean/no-aux conjoint, and annealed-conjoint post-TTT top-two pools improves
combined pass@2 from the best single arm's `16.3636%` to `18.8636%`. It
recovers 44 of the 48 exact queries present in the retained top-two union,
through seven gains and one loss relative to annealed alone. The paired
task-cluster delta is `+2.50` points with bootstrap interval
`[+0.2273,+5.0000]` and sign-flip `p=0.0711`. This does not prove that an
ensemble always wins, but it demonstrates that independently adapted DRM
policies hold complementary useful modes. Consequently, the conjoint-by-RL
factorial and frozen-source rehearsal must report both within-checkpoint
pass@2 and cross-checkpoint retained-union coverage. An RL arm that improves
one row while shrinking the matched policy ensemble's top-two union is a
mode-concentration tradeoff, not an unconditional promotion.

The materialized grid-valid benchmark artifact and paired comparison are
`equal_source_vote_nonempty_top2_submission.json` and
`nonempty_top2_ensemble_vs_annealed_pass2.json` under
`/media/jcole75/8T/arc2026-runs/drm_w2048_conjoint50k_post_ttt_self_ensemble_20260810/`.

After the matched step-1.6M source TTT evaluation completed, the same
label-blind rule was replayed over the four saved top-two pools `{source,
ordinary-50k control, clean-conjoint, annealed-conjoint}`. The materialized
two-attempt result is combined `17.5000/19.4697%` at pass@1/pass@2,
ARC-1.5 `30/34%`, and ARC-2 `7.0833/7.3611%`. Relative to source, pass@2
gains `+3.1818` points with task-clustered interval
`[+1.1364,+5.6818]` and sign-flip `p=0.0089`; relative to annealed conjoint it
gains `+3.1061` points with interval `[+0.6818,+5.6818]` and `p=0.0246`.
Although the four-source composition is post-hoc, ranking is label-blind and
the result is strong evidence that the source's ARC-1.5 modes and annealed
conjoint's ARC-2 modes are complementary. The RL factorial should therefore
preserve the source pool as an additional frozen ensemble reference, not only
the `{control, annealed}` two-policy interaction already required by the
launcher. Reproducible artifacts are under
`/media/jcole75/8T/arc2026-runs/drm_w2048_source_posttt_ensemble_20260810/`.

The waiting conjoint-by-RL launcher now enforces that requirement. After the
four factorial cells finish, it runs the same locked equal-source-vote replay
on `{control, annealed conjoint}` before and after RL, materializes nonempty
top-two benchmark artifacts, and writes `ensemble_interaction_summary.json`
with pass@K, retained-union oracle coverage, and RL-minus-no-RL deltas. The
idle waiter alone was restarted after the isolated checkout passed 16 focused
tests; the active conjoint evaluation and identity waiter were untouched.

Implementation is in `models/drm_rl.py`, `train_drm_rl.py`,
`scripts/run_gh200_w2048_dtm_rl.sh`, and
`scripts/run_gh200_w2048_frozen_source_rehearsal_rl.sh`. Six focused tests and
the complete 228-case model/trainer suite pass both locally and in the isolated
remote checkout. The isolated checkout is
`repo_w2048_frozen_source_rehearsal_rl_20260810`, and persistent session
`drm_w2048_frozen_source_rehearsal_rl_20260810` is alive. It waits for both
`DTM_RL_COMPLETE` and the final
`SELF_RESET_SUFFIX_DIAGNOSTIC_COMPLETE`, preventing the earlier DTM-to-SPG
fan-out from creating a second GPU frontier. Intended artifacts live under
`runs/drm_w2048_step1600k_ttt5k_frozen_source_rehearsal_rl_20260810/`. This
is queued work, not a result.

### Cross-view particle correction is an inference complement, not an RL arm

[Discrete Feynman--Kac Correctors](https://arxiv.org/abs/2601.10403) derives
Sequential Monte Carlo samplers for masked discrete diffusion. The useful
mechanism is interaction among particles during denoising: particles receive
incremental weights under a target distribution and are resampled, rather
than remaining independent until a final vote. The paper supports annealed
sampling, products or geometric averages of multiple diffusion marginals, and
external-reward tilting without updating model parameters.

For ARC, exact query correctness cannot be the inference reward. The current
static label-free candidate surrogates are also inadequate: across eight saved
AIRV pools, vote-first was more consistent than mean score, consensus odds, or
confidence-support combinations. Therefore an external-reward DFKC arm is
**not queued** until a support-derived leave-one-out scorer or frozen path
critic improves ranking across checkpoints and AIRV budgets.

The label-free part worth screening is a product of augmentation-conditioned
marginals. There is an important ARC-specific constraint: the augmentation is
applied to the variable-size grid before it is top-left encoded into the
30x30 EOS/PAD canvas. A rectangular rotation therefore cannot be aligned by
rotating the full padded logit canvas. Each particle must first sample or
condition on a concrete output-shape hypothesis; its cropped content logits
can then be spatially and color de-augmented into the canonical frame, while
shape probability is combined as a separate factor. Only after that alignment
may the view log probabilities be combined by a geometric mean and used as an
incremental product potential for propagation/resampling. This differs from
AIRV, which runs every view independently and votes only after completion.

The shape-conditioned inverse is implemented in
`dataset/build_arc_dataset.py::inverse_aug_content_logits`; the focused tests
cover all eight rectangular D4 transforms, a nontrivial color permutation,
hard-grid agreement, malformed specs, and the full-canvas failure mode. A valid
pilot must also pass an end-to-end equivariance audit on official support pairs:
inverse spatial transforms, color-permutation inversion, output-shape
boundaries, and padding masks must all agree exactly. Compare
`{no resampling, ESS-triggered resampling}` against ordinary independent AIRV
at the same total model-forward count; report effective sample size, ancestor
count, unique final grids, pass@1/2/max, and correct-answer rank. Resampling is
rejected if it raises early rank by deleting pass@max coverage. This is an
inference-time particle-control experiment, not evidence for RL, and it should
follow the existing full conjoint evaluation rather than opening another GPU
frontier.

The first equal-forward-count screen is now implemented as evaluator ranking
mode `view_product`. It requests only each view's final logits, converts the
GH200 bfloat16 tensor to float32 at the CPU boundary, conditions on the hard
view's decoded shape, crops before de-augmentation, and accumulates canonical
color `log_softmax` values by shape. One geometric-product candidate per shape
is placed ahead of a deduplicated ordinary vote-ranked fallback pool. The
machine-readable candidate artifact labels product versus independent sources
and records that the readout uses no query labels and adds zero model forwards.
`scripts/run_gh200_w2048_view_product_readout.sh` compares it with the exact
matched-control post-TTT AIRV-32 baseline after the full conjoint evaluation,
checks checkpoint/step/NFE/query equality, and advances to ESS resampling only
if pass@1/2 improves without pass@32 loss. Seventy-eight focused evaluator,
checkpoint, summarizer, and candidate-comparison tests pass locally; the
isolated remote checkout
`repo_w2048_view_product_20260810` passes its corresponding 70-test suite and
the launcher syntax check. The launcher is ready but deliberately not started
as another free-running waiter: the GH200 already has a serialized
post-conjoint queue, and adding a second consumer of the same completion marker
could race for the GPU.

[Re-evaluating Confidence Remasking in Masked Diffusion Language Models](https://arxiv.org/abs/2606.12232)
adds an important control requirement. It finds that confidence remasking can
offer little over confidence unmasking under shorter blocks and can worsen
diversity collapse under stochastic decoding. That is directionally consistent
with DRM's inference-budget-sensitive confidence results. Random remasking
therefore remains the primary selection protocol; confidence results are
reported as a separate secondary matrix, never substituted after inspecting
which one wins.

[Interpolating Discrete Diffusion Models with Controllable Resampling](https://arxiv.org/abs/2604.17310)
suggests a second inference control after the view-product screen. IDDM
interpolates among retaining the current state, resampling from a marginal, and
moving toward the predicted target, explicitly addressing irreversible early
unmasking errors. A closer derivation shows that DRM's ordinary independent
random remasking is already the useful hard-goal analogue of IDDM's
fully-forgetting endpoint, `lambda=1`, for the current linear absorbing-MASK
schedule. The novel direction is therefore **lower** lambda: at each boundary,
sample among retaining the current token, returning to the MASK prior, and
flipping to the current model prediction using the paper's marginal-consistent
weights. This introduces persistence without making tokens permanently
absorbing.

That transition is implemented behind
`arch.diffusion_inference_iddm=true` and
`arch.diffusion_inference_iddm_lambda`. The first call begins at mask mass one,
the decoder checks that mask mass is nonincreasing, and the evaluator records
the exact mode/lambda. At lambda one, a seeded unit test is bit-exact with the
historical random-remasking branch; lambda zero tests the expected stay/flip
mixture. IDDM is mutually exclusive with confidence, entropy, BACD, tau,
x-flow, evidence, self-conditioning, and draft/refine during the pilot.
Sixty-nine relevant local tests and 63 tests in isolated checkout
`repo_w2048_iddm_20260810` pass. A validated full ARC-1.5 hard100 plus ARC-2
full120 AIRV-8 suite now exists remotely, and
`scripts/run_gh200_w2048_iddm_lambda_screen.sh` is ready to compare
lambda `{0,.25,.5,.75,1}` on the matched post-TTT checkpoint with identical
seed and model-forward count. The screen is label-informed research selection,
not a deployable per-task selector; a lower-lambda arm advances to AIRV-32 only
if pass@1/2 improves with no pass@8 loss on either suite. It must still be
called IDDM-inspired rather than paper-faithful because DRM uses a hard goal
prediction and was trained with its existing masked-denoising objective.

[Layer Collapse in Diffusion Language Models](https://arxiv.org/abs/2605.06366)
raises a separate pre-RL diagnostic. The paper reports highly redundant early
representations dominated by a critical activation outlier and argues that the
effect can arise from overtraining rather than undertraining. Before escalating
full-model DRM RL, measure recurrent-call centered-kernel similarity, effective
rank, activation max/median ratio, and change from source to RL checkpoints on
a fixed support-only batch. The call-level qualification matters: DRM reuses a
small bank of physical layers, so shared weights are architectural and cannot
be evidence of layer collapse. The relevant failure would be successive
invocations producing increasingly low-rank, outlier-dominated, almost
identical states with vanishing update magnitude.

The inactive diagnostic is now implemented in
`scripts/analyze_drm_recurrent_collapse.py`. It hooks only the physical
recurrent `Layer` modules and records every invocation at controlled decoder
mask ratios `1.0`, `0.5`, and `0.1`. Deterministic, evenly spaced activation
sketches bound memory while preserving a matched row/feature basis across
calls. Each call reports centered effective/stable rank, 90%/99% spectral
rank, top-one/top-five singular-energy concentration, RMS, and maximum versus
median feature RMS. Every adjacent call reports centered linear CKA, mean row
cosine, and relative update RMS. The output identifies its use of support
labels to construct masked states, disables augmentation, records checkpoint
SHA-256, and declares that it is a label-informed representation diagnostic,
not an ARC evaluation or a deployable selector.

Six focused tests distinguish rank-one from full-rank activations, detect a
single dominant feature, verify CKA invariance to an orthogonal feature
rotation, detect repeated versus changed calls, and prove deterministic
bfloat16 sketching and mask-ratio validation. Together with the IDDM and
checkpoint-evaluation regression tests, `75 passed` locally. The isolated
GH200 checkout `repo_w2048_recurrent_collapse_20260810` passes its corresponding
dependency-complete set (`69 passed`); the analyzer SHA-256 is
`acc142da2029377b50ee705377d00ac0a77a62ddb9e6b62962eab2c39b73bdf3`.
The real comparison
should run the step-1.6M source, matched 50k control, conjoint 50k treatment,
and any promoted RL checkpoint on the identical support batch after the
full-suite evaluator releases the GH200. If candidate coverage loss coincides
with increasing call-level collapse, prefer the already queued frozen-source
rehearsal or head/LoRA-only policies over more full-model GRPO. This remains a
diagnostic hypothesis, not evidence that DRM currently exhibits the paper's
phenomenon.

### Monte-Carlo Pass@4 correctness critic

The user's earlier idea of training a head to determine whether an answer is
correct now has a cleaner recent formulation. [Learning with a Single Rollout
via Monte Carlo Pass@k Critic](https://arxiv.org/abs/2606.25451) trains a
prefix-value head from the final binary outcome at every prefix, directly
parameterizes the probability that at least one of `k` continuations succeeds,
and assigns local policy credit from adjacent value changes plus a terminal
calibration residual. Its primary `k=4` setting is more selective than Pass@1:
already-solvable states saturate, while hard but reachable states retain
gradient. Unlike ordinary GAE, the critic is trained on Monte-Carlo outcomes
without TD bootstrapping.

This is distinct from the queued CAPR-inspired path critic. That arm predicts
the continuous shaped ARC reward, uses a Polyak target and GAE, group-normalizes
the boundary residuals, and blends them into terminal credit. The new arm
predicts exact-grid Pass@4 directly. Its inverse-implied Pass@1 probability
`1 - (1 - q4)^(1/4)` receives BCE plus Brier calibration against each rollout's
binary exact label. For retained DRM boundaries, action credit is the next
retained value minus the current value plus `exact - q4_final`; the final
retained state is the terminal-value proxy. No query label enters training,
and the disposable head is absent from AIRV.

The support-rollout label supply is adequate: the completed two-seed scalar
study averaged exact rollout fractions `0.5474` and `0.5495`, so this is not an
all-negative verifier-head experiment. The bounded arm holds the step-1.6M
plus TTT-5k source, seed `820081`, prompt batch eight, group four, two complete
online augmentation views, four replay boundaries, Adam-Atan2 `1e-6`, and SFT
`0.25` fixed. It replaces 10% of terminal policy credit, matching the earlier
GAE-critic coefficient, and evaluates steps 50/100/150/200 with random AIRV-32.
AIRV-128 requires pass@2 to beat both the scalar and GAE-critic controls. The
implementation intentionally retains grouped rollouts for the matched terminal
objective; it is an SR-PPO-inspired credit ablation, not a claim of matching
the paper's one-rollout compute protocol.

The isolated checkout
`repo_w2048_passk_mc_critic_rl_20260810` passes 217 model/trainer tests. Session
`drm_w2048_passk_mc_critic_rl_20260810` is live and waiting behind
`BINARY_SIGN_RL_COMPLETE`. This is queued work, not a result.

### TP-GRPO-inspired adjacent and turning-point process credit

[TP-GRPO](https://arxiv.org/abs/2602.06422) addresses two limitations of
terminal-reward diffusion RL. It deterministically completes every stochastic
intermediate state, uses the change between adjacent completed-state rewards
as the local action reward, and detects sign-defined turning points where a
locally adverse trend flips back into alignment with the overall trajectory.
Only at those turning points does it replace the local increment with the
longer terminal-minus-current completion reward. It then group-normalizes
rewards separately at every diffusion time. This differs materially from the
existing EGSPO-style DRM arm, whose boundary reward is terminal reward plus a
coefficient times `terminal - current one-shot completion`; EGSPO never uses
adjacent completion changes or detects trend reversals.

The bounded categorical adaptation is intentionally not labelled exact
TP-GRPO. DRM currently caches four stratified retained boundaries and greedily
fills every remaining MASK from that boundary's current logits in one shot;
it does not run a full deterministic multi-step suffix analogous to the
paper's ODE completion at all 16 steps. Within that declared approximation,
the implementation computes adjacent retained-boundary completion changes,
closes the last interval with the sampled terminal reward, applies the paper's
strict previous-opposed/current-aligned/remaining-aligned sign rule, and logs
local, aggregated, effective, and turning-point-rate diagnostics.

The required component ablation is preregistered rather than omitted. An
`adjacent_one_shot` arm uses only local completion differences; a matched
`turning_point_one_shot` arm adds the turning-point replacement and the
optional aligned-initial-boundary rule. Both use replacement coefficient one,
the same step-1.6M plus TTT-5k source, seed `820082`, prompt batch eight, group
four, two complete online augmentation views, Adam-Atan2 `1e-6`, SFT `0.25`,
four batch-shared stratified boundaries over all 16 actions, and checkpoints
50/100/150/200. Random AIRV-32 selects within each arm. AIRV-128 is permitted
only if the turning-point winner strictly beats both the adjacent-only and
matched scalar controls on pass@2.

The isolated checkout `repo_w2048_tp_grpo_inspired_rl_20260810` passes all 222
model/trainer tests. Persistent session
`drm_w2048_tp_grpo_inspired_rl_20260810` is alive and waiting for
`PASSK_MC_CRITIC_RL_COMPLETE`; it cannot contend with the current conjoint
study or earlier RL stages. This is queued work, not a result.

The two arms also log a zero-update diagnostic motivated by
[OTCA](https://arxiv.org/abs/2604.19234). Each retained decode latent is pooled
over the non-prefix grid, its cosine similarity to the final retained latent is
computed, and adjacent cosine progress is correlated with the adjacent
exact-verifier completion-reward change. This does not alter policy credit or
add a third arm. Promote latent cosine progress to an objective only if its
correlation is stably positive across updates and both matched arms; a weak,
negative, or highly unstable correlation rejects the premise for DRM. OTCA's
multi-objective component is deferred because exact, shape, and cell rewards
are nested ARC correctness measures rather than demonstrably independent
objectives.

The related [MaskFocus](https://arxiv.org/abs/2512.18766) result sharpens the
conditional follow-up. It embeds every intermediate and final generated image,
defines step value as the absolute adjacent change in cosine similarity to the
final embedding, selects the top six of 64 steps, randomly shuffles the saved
mask at each selected ratio, and optimizes all remasked final tokens. Thus its
credit path is closer to DRM's final-grid UDM/GROW reconstruction than to
trace-exact trajectory policy gradients. Its separate dynamic router splits a
rollout group by entropy: the high-entropy half retains ordinary confidence
sampling, while the low-entropy half receives an entropy-dependent temperature
increase.

Do not queue a combined MaskFocus arm. First use the already-queued OTCA
telemetry to test its premise. If adjacent latent-cosine information gain has a
stable positive association with adjacent verifier progress, add one matched
`information_gain_topk` boundary-selection ablation to UDM-GRPO: select two of
16 boundaries by the absolute adjacent cosine change to the final retained
latent, compare with two stratified boundaries, and hold remasked-final action
construction, rollout count, forward calls, optimizer updates, and AIRV fixed.
Two of 16 approximately preserves the paper's six-of-64 selection fraction.
Only after that causal selector wins should entropy routing be tested
separately. The selector is label-free but hindsight-dependent; record this
explicitly and never use the ARC target grid to calculate boundary value. This
is a source-audited conditional experiment, not a queued run or result.

### Joint time/group gain normalization from Stepwise-Flow-GRPO

[Stepwise-Flow-GRPO](https://arxiv.org/abs/2603.28718) identifies a specific
credit-assignment detail not isolated by the adjacent-one-shot control above.
It scores clean predictions at intermediate denoising states, takes adjacent
reward gains, and normalizes those gains **jointly over rollout members and
denoising time**. Separate normalization at each time erases the observed fact
that some boundaries carry much larger reward changes and inflates weak
late-step noise to unit scale.

DRM already had the right categorical analogue of the paper's intermediate
clean prediction: the cached greedy one-shot completion from each retained
boundary. It also already computed the telescoping adjacent gains. The trainer
now adds `stepwise_credit_mode=joint_adjacent_one_shot`, which changes only the
normalization: for each prompt and online augmentation view, one mean and
population standard deviation are computed over all retained boundaries and
all group members. Views remain separate transformed initial states. A zero
joint variance produces zero advantage, and coefficient `1` is required so
the arm cannot silently blend terminal reward back into the paper-motivated
gain objective. W&B receives the raw gain, joint advantage, mean, standard
deviation, and active-group fraction.

This is a bounded categorical adaptation, not a paper-faithful reproduction.
The existing TP screen retains four stratified DRM boundaries rather than all
16 actions, uses a one-shot categorical completion rather than the paper's
Tweedie estimate with optional deterministic suffix steps, and its two ARC
views are different transformed inputs rather than repeated stochastic paths
from one continuous-noise tensor. The first clean experiment is therefore a
single normalization ablation against the already-prespecified
`adjacent_one_shot` arm with identical source, seed, sampled boundaries, and
rollout budget. Do not alter or jump ahead of the active conjoint/full-suite
and TP queues to run it. The runnable launcher is
`scripts/run_gh200_w2048_stepwise_flow_joint_rl.sh`; it stages checkpoints at
50/100/150/200 and permits AIRV-128 only when the joint-normalization winner
strictly beats the matched adjacent arm at pass@2 without falling below the
scalar control. The isolated remote checkout is
`repo_w2048_stepwise_flow_joint_rl_20260810`; local/remote hashes match and its
focused remote preflight passes (`8 passed`). It has deliberately not been
launched. The implementation, rollout integration, independent-view
normalization, algorithm naming, unchanged historical modes, evaluator gates,
and conjoint factorial checks pass the combined local suite (`339 passed`).

### MaskGRPO-inspired visual truncation for ARC grids

[MaskGRPO](https://arxiv.org/abs/2510.02880) derives a discrete-diffusion
importance estimator from differences in denoising losses on forward-reversed
completions. Its modality ablation is directly relevant to ARC: for visual
tokens, low-mask states contributed little informative variation and could
produce unstable estimates, so the paper truncates the reverse distribution at
mask ratio `gamma=0.8`. This is more aggressive than the existing UDM-GRPO
arm, which samples the high-noise half of DRM's cosine timestep schedule and
therefore covers mask ratios of roughly `0.5..1.0`.

The new matched arm changes only that estimator support. The trainer now
accepts `udm_timestep_region=very_high_noise`, examines the checkpoint's actual
masking scheduler, finds the first state whose mask ratio is at least `0.8`,
and samples all three forward reconstructions from that suffix. It records both
the realized corruption fraction and scheduler mask ratio. This avoids treating
`80%` of timestep index as `80%` masking under a nonlinear cosine schedule.

All causal factors remain fixed against the completed high-noise UDM arm:
step-1.6M plus TTT-5k source, support-only ARC-2 holdout-30 training data,
prompt batch eight, group four, two dynamically augmented views, 200 updates,
Adam-Atan2 `1e-6`, SFT coefficient `0.25`, three corruption samples, no
explicit position/entropy term, and random AIRV-32 checkpoints every 25 steps.
The selected checkpoint receives AIRV-128. Exact pass metrics rank checkpoints
before cell accuracy, and the summary imports the immutable high-noise UDM
winner for a direct comparison.

This is deliberately called **MaskGRPO-inspired truncation**, not full
MaskGRPO. At one on-policy epoch the UDM loss is the first-order GRPO update at
behavior ratio one; it does not implement the paper's repeated current/old
importance-ratio optimization or reference KL. The arm tests the paper's most
ARC-specific claim—where useful reverse states lie—without confounding it with
a new policy optimizer. The isolated launcher
`run_gh200_w2048_maskgrpo_truncation_rl.sh` is serialized after
`SIGNAL_RICH_TTT_COMPLETE`, and its watchdog preserves the queue if the waiting
session exits. This is queued work, not a result.

### JAGG is an efficiency diagnostic, not another reward arm yet

[JAGG](https://arxiv.org/abs/2607.17572) reduces a window of `W` diffusion
backward passes to two endpoint backpropagations by interpolating intermediate
parameter Jacobians and aggregating their upstream gradients. The paper routes
only trajectory regions whose approximate-versus-exact gradient cosine is at
least `0.5`; its reported approximation is strongest in early high-noise
regions and degrades near the clean endpoint.

This is potentially useful for DRM throughput, but it is not a new alignment
objective and should not enter the accuracy queue as if it were one. Current
DRM RL already replays only four retained boundaries rather than every one of
16 denoising steps, and we have not established that the recurrent categorical
solver's Jacobians interpolate linearly across those states. The defensible
next step is a zero-update support-only profile: measure exact versus
two-endpoint-interpolated gradient cosine and norm ratio across four temporal
groups, plus the fraction of wall time actually spent in boundary backward.
Only groups with mean cosine at least `0.5`, acceptable norm ratio, and a real
backward bottleneck should be eligible for a later compute-matched JAGG run.
No GPU arm is queued from this paper yet.

The relevant downstream stages have live waiting sessions with advancing
status lines. The earlier audit found that dOPSD and EGSPO could both wake from the
GDSD marker; dOPSD had not reached that marker or started GPU work. Its idle
session was replaced with the strengthened final-SD-RL wait, eliminating that
branch before release. Independent watchdogs cover the early outcome queue, the late
row/tree/DiSPO/UDM/DGA queue, the revocable scheduler, UDM+DiPOD, and its
quadrature follow-up. The path
critic is also live; unlike the other early stages its launcher writes to the
run-local `launcher.log`, which explains its absence from the shared
`run_logs/` glob. The DGA wait correctly accepts either continuous-time
terminal marker, preventing a prespecified component-gate skip from deadlocking
the queue. The later TA-GRPO collision is now also removed: its live log
explicitly waits for PKPO, while d-TreeRPO waits for wd1 and RemeDi waits for
either d-TreeRPO terminal outcome. This audit proves the handoffs are armed; it
is not evidence that an unevaluated queued method improves accuracy.

### Running Confidence Remasking as a training-free post-TTT control

[MDPO](https://arxiv.org/abs/2508.13148) includes Running Confidence
Remasking (RCR), a training-free inference rule that is materially different
from DRM's historical confidence remasking. The historical rule replaces every
cell with the current call's argmax and ranks only the current confidences. RCR
instead records a token and confidence only when a currently masked cell is
filled. Previously committed cells retain both values, but the next global mask
budget may revoke the lowest stored-confidence cells. This directly targets
answer backsliding without adding a learned head or another RL checkpoint.

The implementation is
`diffusion_inference_running_confidence_remasking` in
`models/recursive_reasoning/rm.py`. It excludes MASK from the clean-token
softmax, stores `rcr_running_confidence`, logs how many old commits were
re-edited, and guarantees a mask-free terminal boundary. The evaluation loop
uses that persistent boundary grid as the deployed prediction; using the final
model call's unconstrained argmax would silently erase RCR's defining state.
RCR is initially isolated from evidence feedback, self-conditioning, x-flow,
and draft/refine so the first result has one causal change.

The controlled launcher
`scripts/run_gh200_w2048_running_confidence_remasking.sh` compares random,
historical-confidence, and running-confidence remasking on the same matched
control after 100,000 online-augmented TTT examples. All three arms use the
full ARC-1.5 hard100 plus ARC-2 full120 suites, AIRV-8, seed `20260808`, and an
equal number of forward calls. RCR advances to AIRV-32 only if it improves
pass@1 or pass@2 over random while losing no pass@8 coverage on either suite.
This gate uses query labels and is therefore an experiment-selection rule, not
a deployable per-task selector.

The current full-suite pre-TTT diagnostic also changes the historical framing:
DRM previously had no exact answer at all without per-task TTT in this project.
The source, ordinary-50k control, and conjoint-50k checkpoints now provide the
first observed exact DRM answers at TTT=0. Because benchmark-derived task families occur in the
pretraining pools—and because the identifier-absent ARC-2 slice remains zero—
these are first **pre-TTT exact solves**, not demonstrated held-out zero-shot
generalization.

### Adaptive depth-versus-breadth allocation from support-only evidence

[dVLA-RL](https://arxiv.org/abs/2606.23623) optimizes joint denoising-path
probability rather than an intractable final marginal and uses that formulation
to vary denoising-step count with task complexity. The useful ARC translation
is not to copy its robotics reward, but to learn how a fixed inference-call
budget should be divided between **denoising depth** and **AIRV breadth**.
For example, `4 steps x 32 views`, `8 x 16`, `16 x 8`, and `32 x 4` all spend
128 model calls per query while producing very different exploration.
Here “views” includes the identity candidate. The offline dataset builder's
`num_aug` values must therefore be `31`, `15`, `7`, and `3`, respectively;
using `32/16/8/4` would silently spend `132/136/144/160` calls. The selector
now validates `offline_augmentations + 1 == candidate_views` and
`denoising_steps * candidate_views == model_calls_per_query` for every action.

The first experiment should be a support-only contextual-bandit controller,
not query-label-selected hyperparameter tuning. On training tasks, cross-fit
official support pairs: adapt on all but one pair, measure held-out support
exact/cell reward under every equal-call depth/breadth action, and train a tiny
frozen-feature controller to choose the action. Candidate features are
available without query labels: support reconstruction loss, mean and tail
token entropy, augmentation disagreement, shape disagreement, unique-candidate
rate, and the revision rate between early and late denoising boundaries. The
reward should be exact support success first, cell accuracy second, with an
explicit compute penalty only if actions are not exactly call matched.

Evaluation then performs ordinary TTT on every task's full support set,
computes controller features from support reconstructions only, selects one
depth/breadth action, and applies that frozen choice to the task's query views.
Required controls are each static equal-call action, a uniform random action,
and a query-label oracle reported only as headroom. A deployable win requires
the learned controller to beat the best static action on full ARC-1.5 hard100
and full ARC-2 pass@2 without losing pass@max, under equal total model calls.

This is a later experiment rather than another live waiter. The current GH200
queue must first establish the matched 50k conjoint result and the cheap RCR
screen. If depth/breadth choices show no meaningful task interaction on
support cross-validation, the controller premise is rejected before any RL
training.

The label boundary and downstream task-macro scoring are implemented in
`scripts/build_adaptive_support_scores.py` and
`scripts/select_adaptive_drm_compute.py`. The builder derives per-task
pass@1/pass@2, top-two shape coverage, and shape-aligned cell accuracy from a
support-only candidate report, submission, and support puzzle file; it records
all three input hashes and distinguishes support labels from prohibited query
labels. The selector manifest requires at least two
equal-call actions, explicit `contains_query_labels=false` support-score
artifacts, identical support/query task coverage, and common pass cutoffs. It
freezes every task's action from support metrics before opening any query
candidate diagnostics, hashes the frozen choice map, and only then computes
ARC task-macro pass metrics. Focused tests cover mixed one- and two-query tasks,
support score construction, unequal-compute rejection, and query-label
provenance rejection. `dataset/build_arc_support_probe_suite.py` now supplies
the missing label-safe evaluation split: it copies official support inputs and
outputs into a probe split, preserves them as the adaptation split, explicitly
sets `contains_query_labels=false`, and marks additional TTT on the probe as
forbidden. The full local schema artifact contains all 220 tasks and 758
support outputs (`400` ARC-1.5 and `358` ARC-2), with train/test arrays both
shaped `(758, 900)`; an independent audit confirmed that none of the 272
official query labels was copied. It lives on the external volume at
`arc2026-data/adaptive_support_probe/full220_aug0_seed20260810`. Equal-call
action datasets and GPU arms remain intentionally unqueued until the current
causal frontier completes.

The four complete GH200-side action datasets are now prepared and hash-bound
under `data/adaptive_depth_breadth_{query,support}_full220_seed20260810`.
Their query row counts are `8,704/4,352/2,176/1,088` and support row counts are
`24,256/12,128/6,064/3,032` for depths `4/8/16/32`; every product is exactly
128 model calls per output. The preparation marker and manifest live in
`runs/drm_w2048_adaptive_compute_data_20260810/`; the action manifest SHA-256
is `b104297426b2b67ba308c042236b9b297f574c2750f67d275ab034947944ff8f`.
The staged launcher
`scripts/run_gh200_w2048_adaptive_depth_breadth.sh` evaluates all static
actions on support and query outputs, builds the support-only scores, freezes
and hashes task choices, and only then opens query diagnostics. It is not a
live waiter and cannot contend with the conjoint full evaluation or its RL
factorial.

### History-aware trace credit and pivot distillation

[CreditDecoding](https://arxiv.org/abs/2510.06133) identifies a failure mode
that is especially plausible for DRM: the eventual correct token may be
predicted repeatedly before its instantaneous confidence is high enough to be
committed. Its training-free decoder maintains decayed token-level trace
credit and fuses that historical evidence into current logits. This is not the
same as RCR. RCR preserves the confidence recorded at the last commitment and
can later revoke that commitment; trace credit is a temporal low-pass filter
over repeated predictions before commitment. The paper's tuning-free schedule
sets the history decay and fusion coefficient from denoising progress, which
is preferable to choosing an ARC-query-tuned scalar.

The first DRM test should therefore add a **trace-credit remasking** arm to the
same call-matched inference table as random, current-confidence, and RCR. Keep
the complete token distribution only for currently masked cells, update it
with the paper's progress-dependent decay, and use the fused distribution for
both token choice and remask rank. Log early-to-final token stability,
commitment latency, and old-commit revision rate. Advance beyond AIRV-8 only
if pass@1 or pass@2 improves without reducing pass@8 on either full suite.
This remains behind the already staged RCR control so no evidence-driven
change enters that preregistered comparison.

[Stability-Weighted Decoding](https://arxiv.org/abs/2604.17068) suggests a
cleaner independent history signal: penalize a cell by the KL divergence
between its consecutive token distributions, since a high-confidence but
temporally unstable prediction is unsafe to commit. DRM can compute this
exactly over its 10 clean color tokens with no learned head. Test SWD as a
separate call-matched arm before combining it with trace credit: current
confidence measures instantaneous certainty, SWD measures distributional
stability, and trace credit measures accumulated evidence. The useful
diagnostic is whether correct cells have lower previous-to-current KL than
incorrect cells at the actual commitment boundary. If that separation is
absent on support reconstructions, reject SWD without a GPU accuracy sweep.

The paper-faithful DRM implementation is now explicit rather than merely
proposed. `stability_weighted_scores` computes
`KL(previous_clean_distribution || current_clean_distribution)` and applies
`confidence * exp(-lambda * KL)`; `lambda=0` is the pure-confidence causal
control, and the first history distribution is uniform over non-MASK tokens.
The stateful decoder publishes new-commit masks and KL values so label-based
separation can be measured without entering the decision path. The staged
`scripts/run_gh200_w2048_swd_support_screen.sh` evaluates global lambdas
`0/1/2.5/5/10` at a fixed `16 denoising steps x 8 views = 128` calls on all
758 official support-pair reconstructions. It freezes and hash-records the
lambda before it opens query metrics. A positive lambda advances only if
correct commits have lower KL than incorrect commits, pass@8 does not regress,
and support pass@1 or pass@2 improves over lambda zero. This is a
training-free inference experiment, not RL; a positive result would justify
using the same stability feature in a later learned remasking policy.

### TAPS support-gated early conditioning exploration

[Time-Annealed Perturbation Sampling](https://arxiv.org/abs/2601.22629)
targets a different AIRV failure mode: repeated candidates can collapse onto
the same conditioning trajectory even when token/remasking randomness is
present. TAPS perturbs the conditioning embedding only during early denoising,
anneals the perturbation to zero before refinement, rescales the perturbed
embedding to the clean embedding's mean and variance, mixes it back toward the
clean conditioning, and projects every conditioning token to its original L2
norm. The paper reports that early perturbation is preferable to late noise and
uses reasoning majority vote as one evaluation, making the mechanism relevant
to DRM's top-2 candidate objective.

The DRM implementation perturbs only `task_prefix`; input grids, support
labels, output state, remasking, and final readout are unchanged. Its reverse
clock is expressed as remaining-noise fraction, so the paper-matched LLaDA
default uses a cosine window from `0.9 -> 0.3`, maximum scale `0.2`, and
quality-protection mixing coefficient `0.9`. Outside that window the exact
clean prefix is passed.
Scale zero also skips RNG consumption and is therefore an exact causal control,
not merely a numerically zero perturbation that shifts later random remasking.
Evaluation metadata records the complete TAPS configuration.

`scripts/run_gh200_w2048_taps_support_screen.sh` is a non-waiting staged
screen over scales `0/0.1/0.2/0.3` for both matched-control and
annealed-conjoint post-TTT sources. Each support arm uses 16 denoising steps by
8 views, exactly 128 model calls for all 758 official support reconstructions.
A single positive scale is selected by mean support pass@2, then pass@1 and
broader exact coverage. It advances to the 272 hidden query outputs only when
neither source loses support pass@8 and mean pass@1 or pass@2 improves over the
scale-zero control. The frozen selection is hash-recorded before query metrics
are opened. This is training-free inference research, not an RL result, and it
is intentionally not another live factorial-marker waiter on the occupied
GH200.

[Pivot-SD](https://openreview.net/forum?id=5w04DhjZEa) provides a complementary
training direction. It locates early denoising commitments with high normalized
information gain and distills successful pivotal tokens instead of assigning
one terminal reward to every boundary. For DRM, cache successful support
rollouts, find the first boundary where each ultimately correct cell becomes
stable relative to the preceding boundary, and apply cross-entropy only to
those pivotal cell/boundary pairs. Compare this offline pivot distillation to
the existing terminal exact/cell GRPO arm using identical rollout supply and
optimizer updates. Preserve the same frozen-source SFT anchor and report
pass@max as the diversity guard. Because Pivot-SD is self-distillation rather
than policy-gradient RL, it should be labeled separately even if it solves the
same temporal-credit problem.

[LightningRL](https://arxiv.org/abs/2603.13319) separates heterogeneous reward
channels before policy credit: each reward is standardized within its group,
the standardized rewards are summed, and that sum is normalized over the
batch. It also adds token NLL on correct trajectories. The paper's throughput
reward and low-TPF-spread filtering do not transfer directly because current
DRM does not learn a variable parallel-token action. Its value critic is also
not imported; the paper reports that abrupt block transitions made that critic
counterproductive.

The implemented DRM adaptation is therefore deliberately narrower and is
labeled **LightningRL-inspired**, not a reproduction. Exact-grid reward and a
dense `0.5 * dimensions + cell_accuracy - 0.25 * invalid` reward are normalized
independently through the same prompt/view credit path, summed, and globally
normalized. Constant reward channels contribute zero rather than numerical
noise. Exact rollouts additionally receive selected-valid-token NLL with
coefficient `0.1`. The matched frozen-source SFT coefficient remains `0.25`;
there is no new learned critic, throughput reward, or query-label filter.

`scripts/run_gh200_w2048_lightning_decoupled_rl.sh` is a staged follow-on to
the prespecified conjoint transfer factorial. It retains both matched-control
and annealed-conjoint post-TTT sources, uses the same `AdamW, 1e-6, 125 steps,
prompt batch 8, group 4, two dynamic complete views, four boundaries` budget,
and evaluates all 272 queries at AIRV-32. It produces paired summaries against
both no-RL and conventional generalized GRPO. The launcher is intentionally
not a live waiter: the GH200 already has a serialized post-factorial queue, so
starting another factorial-marker waiter would create a GPU race.

[dVLA-RL](https://arxiv.org/abs/2606.23623) sharpens a different causal
ablation. It writes the likelihood of the sampled discrete-denoising path as a
product of transition probabilities, but deliberately treats the discrete
Gumbel-top-k update scheduler as nondifferentiable environment dynamics. Its
policy loss covers token transitions and drops the scheduler likelihood. The
paper also reports that full trajectory probability is more stable than a
last-step proxy and uses task-dependent denoising horizons to retain extra
refinement only where the pretrained policy benefits from it.

This exposes a meaningful mismatch in the established DRM generalized-GRPO
recipe: DRM currently applies verifier advantage to both selected token values
and the sampled Plackett--Luce position prefix. The first transfer should not
change reward, optimizer, augmentation, or candidate evaluation. It should
set `position_coef=0` while continuing to sample the same position order, so
the scheduler changes the trajectory but receives no direct policy gradient.
Unlike dVLA-RL's monotone unmasking, DRM can revise and remask cells; the DRM
analogue therefore scores every selected token transition, including a
revision, rather than pretending that every cell has one irreversible birth.

`scripts/run_gh200_w2048_dvla_token_trajectory_rl.sh` stages this as a
source-by-horizon comparison after the conjoint transfer factorial. Both the
matched-control and annealed-conjoint post-TTT sources receive (a) a
compute-matched four-boundary token-only arm and (b) a sixteen-boundary arm
covering the complete deployed denoising path. All four arms retain AdamW
`1e-6`, 125 updates, prompt batch 8, group 4, two dynamic complete views, SFT
coefficient `0.25`, and the identical rollout seed. Every arm receives the
complete ARC-1.5 hard100 plus ARC-2 full120 AIRV-32 evaluation; no query-scored
winner is selected. The isolated GH200 checkout is
`repo_w2048_dvla_rl_20260810`, and its three focused preflight tests pass.
The launcher intentionally exits with status 75 before its predecessor marker
exists instead of becoming another live waiter in the already serialized GPU
queue.

[Understanding Sampler Stochasticity in Training Diffusion Models for
RLHF](https://arxiv.org/abs/2510.10767) motivates screening one neglected
hyperparameter family before interpreting algorithm differences. In continuous
image diffusion, the authors find that more stochastic RL rollouts can improve
the less-stochastic inference policy as training closes the reward gap. That
result does not transfer literally to DRM's discrete remasking process, but it
does challenge the untested convention of using token temperature `0.9` and
position temperature `0.5` for nearly every ARC RL arm.

`scripts/analyze_drm_rollout_temperature_frontier.py` therefore implements a
frozen-model, support-only gate rather than immediately launching nine RL
runs. It caches 48 dynamically augmented prompts from a deterministic 20%
whole-task ARC-2 support holdout, then reuses those exact prompts and rollout
seed for a `3 x 3` grid of token temperatures `{0.6, 0.9, 1.2}` and position
temperatures `{0.25, 0.5, 1.0}`. Every arm draws four complete 16-step paths.
It records exact-reward mixed/all-wrong/all-correct group fractions, oracle
group exact, shaped-reward variance, cell/dimension/invalid quality, entropy,
likelihood, and within-group unique completions. A candidate may replace the
`0.9/0.5` baseline only if trajectory exact falls by at most two points and
cell accuracy by at most half a point; eligible arms are ranked by mixed exact
groups, oracle group exact, reward variance, and trajectory exact. This tests
whether extra exploration actually supplies more useful GRPO comparisons
without destroying the pretrained support policy.

The local launcher is
`scripts/run_local_w2048_rollout_temperature_frontier.sh`; seven focused tests
and static checks pass. It is staged but not launched because the local RTX
3090 is currently owned by the serialized tau-budget decoder -> draft-refine
-> self-generated-error chain. No additional GPU waiter was added. Query
labels are never loaded, the model is frozen, and the selected temperature is
only a training-hyperparameter recommendation for a later matched RL arm.

A primary-source audit of [Process Advantage Signal Shaping
(PASS)](https://arxiv.org/abs/2606.29296) does not justify another immediate
DRM arm. PASS independently standardizes outcome, format, and process streams,
groups adjacent decisions into value-homogeneous chunks, and divides each
chunk return-to-go by a residual chunk-count power. Its first component is
already the causal variable in the LightningRL-inspired arm above. The latter
two components target variable-length language reasoning, whereas current DRM
replays exactly four fixed denoising boundaries; chunking four points would
usually discard rather than improve temporal resolution, and there is no
length-inflation action to correct. Reconsider PASS chunking only if a later
dense boundary scorer supplies substantially more than four process values or
adaptive halting makes trajectory length trainable. At that point compare
independent-channel normalization alone against chunk-by-value plus
divide-length, rather than relabeling the existing fixed-boundary arm.

### Frozen-reference progress advantage as a trajectory selector

[Progress Advantage](https://arxiv.org/abs/2606.26080) supplies a particularly
cheap post-hoc test for the completed DRM RL pairs. For a sampled action at a
visible denoising state, its score is the behavior policy log probability minus
the corresponding frozen pre-RL reference log probability. DRM has the
important prerequisite that the paper calls out: an exact reference checkpoint
at the RL pivot, rather than an arbitrary older model. The first experiment is
therefore a zero-update diagnostic, not another training arm.

`scripts/analyze_drm_progress_advantage.py` generates grouped rollouts only
from held-out official support pairs, records every DRM denoising boundary, and
replays the identical visible action history through the behavior and exact
pre-RL policies while each policy advances its own recurrent state. The action
score is DRM's exact joint latent action likelihood: all token proposals plus
the retained ordered position prefix. The primary path score is the mean
behavior/reference log ratio over boundaries; last, minimum, and maximum are
reported as alternative aggregations. Highest behavior likelihood and lowest
token entropy are causal label-free controls. Support labels are opened only
after path selection to measure exact accuracy, valid-cell accuracy, tie-aware
AUC, mixed-group capture, and a task-cluster bootstrap interval. Query labels
are never loaded and the model receives no updates.

Advance the score to a candidate-ranking or policy-credit experiment only if
mean progress advantage reaches exact AUC `>=0.55`, gains at least two points
over a random path within each group, has a positive task-bootstrap lower
bound, and strictly beats both causal controls on selected exact accuracy. A
failure is still useful: it says the completed RL update did not create a
reliably interpretable local improvement direction relative to its own pivot.
Do not substitute the conjoint pretraining control, a different TTT endpoint,
or a more distant checkpoint for the exact pre-RL reference; that would change
the quantity being tested. Focused tests cover positive and negative gates,
malformed boundary tensors, full-boundary recording, and the support/query
label boundary.

The first pair is now selected and hash-bound in
`scripts/run_local_w2048_progress_advantage.sh`: the TTT-5k reference
(`f603c5d8...`) and its matched AdamW generalized-GRPO step-125 behavior
checkpoint (`64804c98...`). This is the narrow checkpoint that preserved all
10 source-covered holdout queries while moving `b6f77b65` from correct rank 6
to rank 2, so it supplies a known rank-promotion effect without a pass@max
change. The launcher validates the original RL manifest (AdamW, seed `820081`,
learning rate `1e-6`, group 4, two views), then uses 96 dynamically augmented
support prompts, three behavior-policy paths per prompt, and the original
`0.9/0.5` token/position sampling temperatures. It runs on the idle local RTX
3090 and stores artifacts on `/media/jcole75/8T`; it does not join or race the
GH200 queue.

The diagnostic completed over 96 held-out support prompts from six ARC-2
tasks, three behavior-policy paths per prompt, and all 16 denoising boundaries.
It **rejected** promotion. The preregistered mean boundary log-ratio selected
`54/96 = 56.25%` exact paths versus a random-path expectation of
`54.67/96 = 56.94%` (`-0.694` percentage point); its exact AUC was `0.5553`,
but the 90% task-cluster bootstrap interval for gain was
`[-8.41, +6.38]` points. The most favorable ratio summary was maximum boundary
progress at `58/96 = 60.42%`, a `+3.47`-point raw gain, but its bootstrap
interval still crossed zero (`[-1.74, +8.60]`). Last-boundary progress had a
small positive lower bound and AUC `0.5592`, yet gained only `+1.39` points and
did not beat ordinary behavior likelihood. Behavior likelihood selected
`61/96 = 63.54%`, while the three-path oracle was `79/96 = 82.29%`.
Consequently this pair shows that useful candidates exist, but not that the
reference/behavior action-log-ratio identifies them reliably enough to justify
training. No Progress-Advantage RL arm enters the queue. The durable artifact
is
`/media/jcole75/8T/arc2026-runs/drm_w2048_progress_advantage_adamw125_20260810/summary.json`;
its SHA-256 is
`2b863d9f461cdf9a9b0ea7ff0dd2669d898e65ce7b61b70ba6c7ed23e1c3f580`.
It records zero model updates, no query labels loaded, and label-free path
selection.

The 96-prompt diagnostic is complete and the preregistered gate rejected.
It covered six held-out ARC-2 support tasks, three paths per prompt, all 16
denoising boundaries, 54 mixed-outcome groups, and made no model updates. The
random-path expected exact rate was `56.94%`, while an oracle path choice was
`82.29%`, so the candidate groups contained substantial selectable signal.
The primary mean progress-advantage score nevertheless selected only `56.25%`
exact, `-0.69 pp` versus random. Its global exact AUC was slightly positive at
`0.5553`, but its task-cluster 90% interval for selection gain was
`[-8.41, +6.38] pp`, and it lost to both causal controls. Highest behavior
likelihood selected `63.54%` (`+6.60 pp`, interval `[-4.07, +15.95] pp`) and
lowest entropy selected `58.33%` (`+1.39 pp`, interval
`[-1.06, +3.64] pp`).

Post-hoc progress aggregations do not rescue the method. Maximum boundary
progress reached `60.42%` (`+3.47 pp`) but its interval still crossed zero;
last-boundary progress reached `58.33%` (`+1.39 pp`) with a narrowly positive
interval, yet remained below behavior likelihood. Thus the known RL rank
promotion did not create a reliable per-trajectory behavior/reference
direction that can be used as a label-free AIRV selector. Do not advance this
score into training or query reranking. The durable summary is
`/media/jcole75/8T/arc2026-runs/drm_w2048_progress_advantage_adamw125_20260810/summary.json`
with SHA-256
`2b863d9f461cdf9a9b0ea7ff0dd2669d898e65ce7b61b70ba6c7ed23e1c3f580`.

### Confidence-switched position search before another scheduler RL arm

[SOAR](https://arxiv.org/abs/2602.10953) exposes a useful inference control
that is not covered by random-versus-confidence AIRV. Its position beam search
branches over *which location to reveal*, scores each branch by average
cumulative token confidence, and keeps beam width two. If any remaining token
exceeds a calibrated threshold, it instead reveals all above-threshold tokens
in parallel and collapses the next beam to one; if none does, it reveals one
token per branch and restores beam width two. The paper explicitly compares
against compute-matched best-of-N and notes that thresholds are model-family
dependent.

This is relevant to ARC candidate promotion, but a direct claim of SOAR
reproduction would currently be wrong. SOAR assumes monotone unmasking; DRM's
scheduled StepMerge may revise or remask earlier cells. The first causal test
should therefore implement both (a) a paper-matched monotone decoder that
clamps prior commitments and (b) a DRM-native analogue that branches over
alternative retained-position prefixes while preserving the scheduled mask
count. Both must use the same frozen checkpoint and count every branch forward
pass. Compare standard random AIRV, confidence AIRV, monotone SOAR, native
position search, and equal-call independent AIRV. Calibrate the threshold and
beam score only on official support reconstructions, freeze and hash them,
then open ARC-1.5 hard100 and ARC-2 full120 query metrics. The primary endpoint
is pass@2 under equal model calls, with pass@max and unique candidates as
coverage guards.

Do not immediately train a SOAR controller. If support-only position search
cannot improve exact reconstruction or correct-cell commitment stability over
confidence at matched calls, the action space is not useful enough for RL. If
it does, the next learned scheduler experiment can imitate the support-selected
search decisions or optimize the search/parallel switch with an explicit call
cost. This makes SOAR a cheap action-space gate for scheduler RL rather than
another unconditional GPU arm.

The paper-matched decision primitive is now implemented as
`models.drm_rl.soar_commit_branches`. For each row it either activates one
parallel branch containing every eligible cell strictly above the frozen
threshold, or activates up to `K` singleton branches at the highest-confidence
eligible positions. It returns per-branch confidence sums and commit counts so
a complete decoder can first form the mean confidence of each reveal action,
then rank beams by average cumulative action score exactly as Equations 6--7,
plus explicit activity and parallel-mode masks. Empty rows, ineligible
high-confidence cells, stable raster tie-breaking, and beam widths larger than
the grid are covered. A second utility pools children across all current beams,
ranks them by cumulative average action score, collapses to one when the winning
child came from parallel decoding, and restores width `K` when position search
wins. The helpers intentionally do not modify scheduled DRM rollouts: doing so
would silently replace SOAR's monotone state with revocable StepMerge and
invalidate the comparison. The complete `test_drm_rl.py` suite passes 166
cases. The remaining work is the stateful monotone beam executor,
support-only threshold calibration, and equal-forward-call evaluation harness;
no new GPU arm is promoted by this utility alone.

### Self-rewarding particle resampling before another AIRV/RL arm

[Self-Rewarding SMC](https://arxiv.org/abs/2602.01849) is a second recent
inference mechanism that is materially different from ordinary AIRV. AIRV
keeps complete trajectories independent and aggregates only after generation.
Self-Rewarding SMC maintains a small interacting particle population, adds the
sampled-token log probabilities of newly accepted positions to each particle's
importance weight, and resamples ancestors when effective sample size falls
below half the particle count. The
[official implementation](https://github.com/Algolzw/self-rewarding-smc) at
commit `553e76f26a3c9bf541074cbc1ac814aa7fedb5f7` uses multinomial resampling,
resets the local importance weights after a resampling event, retains the
complete inherited per-token confidence history, and finally returns the
particle with the largest cumulative token log probability. Its default dLLM
experiments use four particles and temperature-one categorical sampling.

That algorithm cannot be inserted unchanged into the normal DRM StepMerge
trajectory. The paper's weight is attached to a monotone accepted-token event;
DRM may later change or remask that cell. Counting the same cell again, or
retaining confidence from an overwritten value, would turn the importance
weight into an undocumented heuristic. The first ARC gate must therefore use a
monotone-clamped decoder, record exactly which cells become newly committed,
and sum only their sampled-token log probabilities. Resampling should occur at
prespecified progress boundaries, gather grid state, committed-cell state, and
full confidence history through the same ancestor indices, then reset only the
local importance weights. A separate DRM-native revocable interpretation is
out of scope until the monotone gate establishes signal.

The support-only screen compares frozen-checkpoint confidence AIRV against
four-particle SMC under equal model-row-forward calls. Report paper-matched
best-particle pass@1 plus an ARC deployment extension that submits the two
highest-confidence distinct terminal particles. The primary gate is official
support reconstruction exactness at top two; pass@1, pass@max, cell accuracy,
mean unique candidates, ancestry collapse, resampling frequency, and ESS by
boundary are mandatory guards. Freeze the resampling boundaries and sampling
temperature before opening ARC-1.5 hard100 or ARC-2 full120 query metrics. A
gain that comes only from fewer unique candidates or unequal calls is a reject.

The paper-faithful tensor primitive is implemented as
`models.drm_rl.self_rewarding_smc_resample_step`. It accepts grouped particles,
sums log confidence only over explicitly newly accepted cells, computes
normalized weights and ESS, performs strict `ESS < N/2` multinomial resampling,
returns explicit ancestor indices, and resets weights only for resampled rows.
`self_rewarding_smc_final_particle` performs the official maximum cumulative-
confidence terminal choice. Non-finite selected scores, positive log
probabilities, invalid thresholds, particle-layout mismatches, strict-boundary
behavior, mixed resampled/non-resampled batches, and terminal selection are
covered by six focused test cases. These utilities intentionally do not mutate
ordinary DRM rollouts.

The stateful support executor is now implemented separately in
`scripts/diagnose_self_rewarding_smc.py`. It batches four particles per
canonical ARC-2 holdout support pair, uses the monotone tau-`0.9` commit rule
for both arms, and compares no-resampling against adaptive resampling after
completed actions 4, 8, and 12. Every particle receives exactly 16 model
calls. When a prompt resamples, the executor gathers its discrete grid,
recurrent decode and scratchpad state, diffusion clocks, task prefix, complete
accepted-cell confidence history, active batch, and initial-particle lineage
through the same ancestor indices. Thus duplicated ancestors obtain independent
future categorical samples without retaining a mismatched latent state.
Candidate order is cumulative-confidence rank with distinct grids ahead of
duplicates; paper-matched top one, ARC top two, pass@max, cell/shape accuracy,
unique candidates, ESS at every action and at the prespecified boundaries,
boundary-only resampling frequency, and final ancestry are retained. The
resampling rate excludes the 13 ineligible actions, preventing an artificial
three-of-sixteen dilution of the adaptive-particle diagnostic.

`scripts/run_local_w2048_self_rewarding_smc.sh` binds the source-checkpoint
hash and the canonical `num_aug=0` 94-support-pair manifest, proves zero
optimizer updates and no query-label loading, and checks both arms used
`94 * 4 * 16` model-row calls. It is serialized after
`THREE_PATH_UNCERTAINTY_COMPLETE` in persistent tmux session
`drm_w2048_self_rewarding_smc_20260810`; it cannot contend with the active
decoder and critic queue. Static syntax, import, layout, distinct-ranking,
support-boundary, and launcher-contract tests pass. This is now a queued
support-only inference gate, not yet a result and not yet an RL training arm.

### A diffusion reward model for both stepwise RL and inference

The unfortunately name-colliding paper
[DRM: Diffusion-based Reward Model With Step-wise Guidance](https://arxiv.org/abs/2605.25661)
trains a diffusion backbone as a reward model that can score noisy intermediate
states. It uses that model in two places: dense per-step rewards for Step-wise
GRPO, and Step-wise Sampling that draws several successors at a denoising
state and keeps the branch preferred by the reward model. The latter is the
notable inference contribution: the paper reports consistent gains as branch
count rises from one to two, four, and six, at correspondingly higher compute.
Its public repository currently contains only a README, so the paper rather
than released executable training code is the authoritative method source.

For ARC, a full second diffusion backbone is probably unnecessary. The
support outputs give exact correct states and DRM can generate incorrect
intermediate states, so a frozen shared backbone plus a small time-conditioned
eventual-correctness head can learn pairwise preferences at multiple noise
levels. But we should not launch that as another overlapping arm yet. The
queued RemeDi/PRISM confidence heads, CAPR-inspired path critic, and
Self-Rewarding-SMC diagnostic already isolate the three required questions:
whether a support-trained head is calibrated, whether intermediate state value
predicts terminal reward, and whether branch selection helps at equal model
calls. If those gates pass, the clean follow-up is a fixed-compute stepwise
brancher: branch factor two at four prespecified denoising boundaries, prune
back to the original particle count with the frozen calibrated head, and
compare against flat AIRV using exactly the same total model-row calls. Query
labels remain evaluation-only. This would test the paper's distinctive
inference idea without conflating it with another solver update; only after an
inference win should the same stopped head provide dense reward deltas to a
matched scalar-GRPO arm.

### DelTA-style discriminative cell credit after the matched factorial

[DelTA](https://arxiv.org/abs/2605.21467) identifies a different failure mode
from sparse terminal reward: ordinary sequence-level RLVR gives every sampled
token the same response advantage, so frequent structures shared by good and
bad rollouts can dominate both sides of the update. That is unusually relevant
to DRM. Every trajectory contains hundreds of background/canvas actions while
the cells distinguishing a correct ARC transformation may be sparse. This is
not the same as the existing token-exact auxiliary, which opens the target grid
and directly assigns correctness credit to each cell. DelTA keeps the scalar
trajectory advantage and changes only how sampled action gradients share it.

The paper's default last-layer proxy is `(1 - p(y)) * h`, where `h` is the
behavior-policy hidden state and `p(y)` is the probability of the sampled
token. Positive- and negative-advantage proxies form two weighted centroids.
One lagged refinement step scores whether each proxy is closer to its own side,
maps that score to `[0.8, 1.2]`, and self-normalizes the stopped coefficients to
mean one before multiplying the ordinary policy surrogate. The official code
at commit `1c956e48bc3741c3a3e8c2c6cbeb26f96c866c25` and the paper agree on
one refinement step, those coefficient bounds, adaptive side-specific margin
temperatures, stopped coefficients, and recomputation once per rollout batch.

`models.drm_rl.discriminative_token_credit_weights` now implements that tensor
contract for DRM boundary actions. It validates finite hidden/probability/
advantage inputs, computes the exact output-row proxy, uses lagged adaptive
temperatures, returns detached self-normalized coefficients, and falls back to
the exact uniform control when the rollout batch lacks either advantage side.
The fallback is essential for ARC because an all-wrong exact-reward batch has
no defensible positive/negative discriminator. Focused tests cover
side-specific versus shared directions, mean-one normalization, stopped
gradients, the degenerate-side control, and invalid inputs.

The next implementation step is deliberately constrained: snapshot only the
selected behavior-policy boundary hidden states and sampled-token
probabilities, then compare the established scalar AdamW GRPO recipe against
the identical recipe with DelTA weights. Do not combine it with token-exact,
row-exact, progress, critic, or changed remasking credit. Before any query
evaluation, require coefficient mean `1`, both advantage sides, equal rollout
and replay calls, and report weight correlation with entropy, padding status,
color frequency, and terminal cell correctness. The first gate belongs after
the prespecified conjoint-by-RL factorial; it must not delay or alter that
causal comparison.

The support-only feasibility executor is now implemented as
`scripts/diagnose_delta_token_credit.py` with launcher
`scripts/run_local_w2048_delta_token_credit.sh`. It exhaustively visits the 94
canonical support pairs, draws four rollouts per pair, records one final
noninitial replay boundary, performs exactly `94 * 4 * 16` model-row calls,
and makes zero optimizer updates. Its coefficient construction uses the shaped
support verifier advantage; target-cell correctness, padding/background/color
class, and entropy correlations are explicitly post-hoc diagnostics and never
enter the coefficients. The gate recommends a later matched training arm only
when at least 75% of rollout batches contain both advantage sides, coefficient
`p90-p10 >= 0.05`, global mean remains one, and nonzero scalar credit exists.
Persistent session `drm_w2048_delta_token_credit_20260810` waits behind the
Self-Rewarding-SMC completion marker and writes externally to
`/media/jcole75/8T/arc2026-runs/drm_w2048_delta_token_credit_20260810`.
Preflight proves 94 rows in 12 canonical batches (`11x8 + 6`), a 16-action
horizon, and support context capacity eight. This is a queued coefficient
diagnostic, not a result and not an RL training arm.

### Entropy-gated Hellinger credit from Distribution-Guided PO

[Distribution-Guided Policy Optimization](https://arxiv.org/abs/2605.03327)
offers a second critic-free way to stop broadcasting one rollout advantage
uniformly over a long action sequence. For each token it measures the squared
Hellinger distance between the current and frozen-reference categorical
policies, multiplies that bounded deviation by normalized policy entropy raised
to exponent `kappa`, and applies a temperature softmax over the trajectory.
Multiplying by trajectory length makes the resulting token weights mean one,
so the sign and total mass of the original group-relative advantage are
preserved. Unlike a KL penalty, the reference deviation is used only as a
bounded credit-routing feature. The paper reports its strongest small-model
ablation near reallocation temperature `0.5..1.0` and entropy exponent `1`.

The DRM mapping should flatten only token actions that actually enter the
sampled latent-action likelihood across retained denoising boundaries. A
paper-faithful reference cannot be obtained by applying the frozen model to the
policy's cached recurrent latents: those latents already contain policy-specific
scratchpad computation. Instead, rollout must advance an exact frozen source
copy concurrently in its **own** recurrent state, inject the same sampled and
remasked discrete grid after every action, and retain the frozen proposal
distribution at each selected boundary. Replay then compares the current
policy distribution to that recorded frozen-reference distribution. The
mean-one softmax normalization must span every selected valid token action in
the complete retained boundary-by-cell trajectory, not restart independently
at each boundary. This gives uniform credit on the first update, when policy
and frozen source are identical, and increasingly selective credit only after
the policy has actually moved.

Compute a stopped Hellinger/entropy weight for every retained cell action and
multiply the ordinary scalar GRPO advantage by that weight. Do not initially
reweight Plackett--Luce position actions: combining value credit and order
credit would prevent attribution. Padding, proposals marginalized by
remasking, and unselected cells must receive zero weight. The matched control
keeps source, rollout seed, views, group, optimizer, horizon, and absence of a
KL loss identical while using uniform token weights. A same-policy-latent
frozen-reference shortcut is explicitly invalid and must fail review rather
than be used to launch an arm.

`models.drm_rl.distribution_guided_token_credit_weights` now implements and
validates the isolated categorical estimator. It uses the numerically stable
half squared distance between square-root probabilities, normalized Shannon
entropy, per-trajectory mean-one weights, stopped guidance gradients, and logs
Hellinger, entropy, weight range/variance, and effective-token fraction. Five
focused tests cover the exact uniform-reference control, entropy suppression of
a confident distribution shift, boundedness, credit conservation, padding,
and invalid temperatures; the complete DRM-RL tensor suite passes `192`
tests. Trainer integration is intentionally deferred until the matched
conjoint-by-RL factorial completes. Its first experiment should be a single
DGPO-versus-uniform token-credit ablation at `tau=0.5, kappa=1`, followed by
`tau=1.0` only if weight ESS or exact-rank telemetry indicates excessive
concentration. This is estimator infrastructure and a preregistered future
arm, not a result and not a queued GPU job.

#### GRPO rank collapse strengthens the localized-credit priority

[On the Policy Gradient Foundations of Group Relative Policy Optimization](https://arxiv.org/abs/2606.29238)
derives the failure mode already suggested by our CodeT5 results: assigning one
terminal group-relative scalar to every action in a rollout leaves no
within-trajectory credit information. The paper reports effective gradient
rank near two on its language-model experiment even when group size increases
from two to eight. That empirical rank result does not transfer numerically to
DRM, whose sampled action includes both colors and without-replacement
positions, but the structural warning does: merely increasing rollout group
size cannot create cell- or boundary-specific supervision.

This elevates the existing localized controls rather than adding another RL
arm. The ordinary-versus-conjoint generalized-GRPO factorial uses a scalar
view-local advantage plus a cross-view bundle advantage; despite the existing
CLI name `local_advantage_coef`, it is **not** cell-local credit. That factorial
should remain unchanged as the clean pretraining-by-RL interaction test. The
next promoted width-2048 comparison should add the already implemented
token-exact cell advantage or DGPO-style token redistribution against that
scalar-advantage control.
Record the singular-value effective rank of the detached
`trajectory x selected-action` credit-coefficient matrix, its active-action
fraction, and the fraction of coefficient mass outside its first two singular
directions. Name this **credit-coefficient rank**, not gradient rank: it is a
cheap diagnostic of the signal presented to replay, whereas the paper measures
parameter-gradient rank. Promotion still requires full-suite pass@1/pass@2;
higher coefficient rank without exact improvement is only mechanism evidence.

`models.drm_rl.grouped_credit_coefficient_rank_metrics` now implements that
training-time diagnostic. It row-normalizes detached action coefficients,
computes per-group singular spectra, and reports effective rank, stable rank,
energy outside the first two directions, active-action fraction, and nonzero-
group fraction. Scalar trajectory advantages produce the expected rank-one
control, while four independent cell-credit patterns produce rank four and
half their spectral energy beyond the first two directions. The trainer logs
the scalar-global spectrum on every rollout and a separate token-exact spectrum
whenever localized credit is enabled. The focused DRM-RL, trainer, view, and
factorial suite passes `345` tests. This telemetry is staged for the next
factorial snapshot; the already queued remote factorial remains byte-stable.

#### Support-only masked-subproblem curricula can lift all-wrong groups out of the dead zone

[Subproblem Curriculum Reinforcement Learning](https://arxiv.org/abs/2605.22074)
(SCRL) attacks sparse outcome reward by deriving smaller verifiable problems,
normalizing reward independently at each subproblem position, and assigning
each advantage only to the corresponding answer span. ARC does not expose a
reference reasoning chain, so rows, connected components, or transformation
steps cannot be called causal subproblems without additional assumptions. A
paper-faithful port is therefore unavailable. The diffusion process does,
however, supply a label-safe analogue on **support outputs**: partially reveal
a known support output, ask the model to reconstruct a prespecified hidden
region, and progressively remove the reveal until the final curriculum stage
is the ordinary fully masked output.

Call the proposed adaptation masked-output subproblem curriculum RL
(MOSC-RL). Build difficulty-ordered support-only targets with hidden regions
of one cell, a small contiguous patch, one complete row or column, and the
whole production output action set. Sample at least two rollouts for each identical
task/view/hidden-region tuple, compute binary exact reward only on that hidden
region, normalize within that tuple, and apply its advantage only to sampled
color and position actions inside the region. Padding and revealed cells must
receive zero policy-gradient coefficient. Shape is never supplied separately:
the partially revealed canvas uses the support example's ordinary padding and
valid-cell encoding, and the final zero-reveal stage must use exactly the
production decoder state. Dynamic color, dihedral, and translation
augmentations transform the complete input/output pair before region sampling.
Original evaluation-query outputs are never read.

Use a hardening schedule rather than mixing easy hints forever: first compare
small and medium hidden regions, then include whole-output reconstruction, and
finish with a clean tail containing only whole-output, zero-reveal groups.
Retain a small earlier-stage rehearsal fraction only before that clean tail.
The causal control uses the same support prompts, online augmentations,
rollouts, optimizer steps, and backward-token count but trains only zero-reveal
whole-output groups. Report hidden-region exact and cell accuracy by region
size during training, but select and confirm only with clean full-suite
ARC-1.5 hard100 plus ARC-AGI-2 full120 pass@1/pass@2 and oracle coverage. A
gain confined to hinted support reconstructions is curriculum fitting, not an
ARC result.

This proposal directly targets the observed all-wrong-group problem while
remaining compatible with token-exact credit. It ranks below the already
implemented scalar-versus-localized-credit comparison: first establish that
cell-local coefficients improve clean decoding, then test whether a
support-only difficulty curriculum improves their sample efficiency. It is a
documented future arm, not a queued GPU job.

The trainer-independent substrate is implemented in
`models/mosc_curriculum.py`. It samples seeded one-cell, four-neighbour patch,
row, and column masks inside support-output color cells. The full endpoint
instead masks the color cells **plus token-1 EOS shape actions**, matching the
production output action set rather than leaking shape. It builds the
partially revealed token state without changing padding and computes binary
exact plus cell accuracy only over the hidden region.
Sampling is performed on CPU and returned to the caller's device so a fixed
seed is reproducible across capacity screens. Nineteen focused tests cover all
region families, containment, nonempty masks, patch connectivity, seeded
reproducibility, revealed-cell exclusion from reward, exact/cell scores, and
invalid contracts. Trainer integration remains deliberately absent until the
localized-credit gate reports.

The same module now provides the grouping boundary needed before integration.
`grouped_masked_subproblem_advantages` accepts explicit caller keys such as
task, augmented view, region kind, and region seed, and also compares the full
hidden mask within every contiguous rollout group. It fails if either differs,
centers rewards only after those identity checks, and reports mixed,
all-correct, all-wrong, and active-group fractions. The resulting action
coefficient helper broadcasts a stopped scalar advantage only onto hidden
cells. Two additional tests prove that context/region mixing fails and that
revealed plus padding cells receive exactly zero coefficient.

The first real-cohort audit caught and corrected an invalid geometry
assumption before trainer integration: `label != ignore` is not a solid
rectangle because it includes the EOS boundary below and to the right of the
color grid. `scripts/audit_mosc_fullsuite_support.py` now distinguishes
`231,936` color cells from `21,165` EOS actions across all `758` support rows.
It confirms 220 tasks, 30x30 canvases, output heights and widths `1..30`, and
505/758 translated outputs; every clean hidden-region verifier returns exact
one and every forced one-cell error returns exact zero. It invokes the actual
`PuzzleDataset._collate_batch` path and proves that disk padding token `0`
becomes model ignore label `-100` without changing the color/EOS masks. The
audit never opens the 272 query-label array. Twenty focused MOSC/audit tests plus the existing
DRM-RL tensor suite pass `305/305`. The report is
`/media/jcole75/8T/arc2026-runs/mosc_support_audit_20260811/full220_support_audit.json`
(SHA-256 `2284031505f79dde08bdf1c2ed324a233fa203c5c256c4dcbbff96122031f7a3`).
Trainer integration remains gated on localized-credit evidence.

The encoding audit also sharpened interpretation of existing localized RL.
`token_exact_group_advantages` and `row_exact_view_group_advantages` use every
non-ignore action, which includes EOS as well as colors. That behavior is left
unchanged to preserve prior and queued controls: EOS is a real sampled action
and can legitimately carry shape credit. The trainer utilities now additionally
report color versus EOS correctness and active-credit fractions. Row-exact
telemetry separates content-bearing rows from the EOS-only lower boundary and
reports whether that boundary alone is active. Across the full support cohort,
EOS accounts for `8.3623%` of non-ignore output actions, large enough to distort
an aggregate but not to dominate it numerically. Two focused tests cover the
decomposition; the MOSC/audit plus DRM-RL tensor slice passes `307/307`.
Future results must retain the original aggregate for comparability and show
the decomposition before claiming that “cell credit” improved color content.

The completed coefficient-`0.5` run cannot be decomposed retrospectively from
its retained files. It stores checkpoints, decoded submissions, task-level
candidate diagnostics, and aggregate metrics, but not the sampled 30x30
training trajectories or per-view EOS actions. Decoded candidate grids have
already stripped padding/EOS, so inventing an EOS reconstruction from them
would be invalid. The new split is therefore prospective unless that checkpoint
receives a fresh, explicitly labeled rollout diagnostic. Importantly, the
reported held-out `cell_accuracy` itself remains content-only:
`arc_verifier_reward` constructs the dense target rectangle from tokens
`2..11` and scores only that rectangle, with dimensions reported separately.
Thus the historical `+0.116`-point held-out cell movement is still genuine
color-content movement; the unresolved question is how much of the auxiliary
training coefficient and gradient activity came from EOS actions.

#### Self-conditioned KL credit is label-safe but redundant with exact support supervision until proven otherwise

[Self-Conditioned GRPO](https://arxiv.org/abs/2606.18810) (SC-GRPO) uses a
successful rollout as temporary privileged context for a stopped copy of the
same policy, computes forward KL from that self-conditioned teacher to the
ordinary policy at each token, and multiplies—not replaces—the ordinary GRPO
advantage by `D / (D + c)`. The paper sets
`c = max(batch_p75(D), 1e-4)`, applies this only when `2 <= n_correct < group`,
and falls back to ordinary GRPO for one-correct and all-correct groups. For
all-wrong groups it conditions on one failed rollout, converts the other
rollouts' mean KL weights into a standardized diversity pseudo-advantage, and
uses coefficient `0.1`. Directly distilling the privileged teacher is
explicitly not the method.

The clean ARC diagnostic must use the 758 leave-one-support-out pseudoqueries,
so the held pair is absent from ordinary support context. For a partial-solve
group, append one verified rollout for that held input/output only to the
teacher context, then score each candidate's identical retained boundary
state with teacher and student copies that maintain separate recurrent state.
Compute KL over legal color/EOS actions, use the paper's p75 mapping as a
stopped sign-preserving multiplier on the existing scalar advantage, and
never expose the privileged pair to the student or inference. For an all-wrong
group, the failed reference may drive only the paper's diversity diagnostic;
its coefficient cannot be selected from evaluation-query outcomes.

This is label-safe but less compelling for ARC than for label-sparse language
RLVR. Every support pseudoquery already has an exact target, so token-exact or
MOSC credit is cheaper and more direct than an extra teacher forward that can
largely learn to copy the appended answer. The self-conditioned signal becomes
interesting only if it localizes *which denoising actions depend on a verified
solution* better than exact per-cell correctness, or if its all-wrong diversity
route discovers modes that shaped verifier reward misses. A zero-update audit
should therefore measure KL-weight AUC for held-cell errors, color versus EOS
weight mass, weight ESS, and overlap with token-exact active actions before any
training. Compare against existing GCPO intact-versus-permuted-support KL under
equal forward count. Do not queue SC-GRPO before the localized-credit gate or
if the extra self-conditioned pass merely reconstructs the exact answer mask.

`models.drm_rl.self_conditioned_kl_credit_weights` now implements the
unambiguous partial-solve mathematical core: legal-token forward KL, stopped
`D/(D+c)` weights, configurable p75/default threshold with a `1e-4` floor, and
KL/weight/ESS telemetry. It deliberately does not construct a teacher or
route groups. Three focused tests cover changed-action concentration, exact
zero for identical policies, stopped gradients, legal-token masking, and
empty-action rejection; the relevant tensor/MOSC slice passes `310/310`.
The solve-none pseudo-advantage is not implemented because the paper excludes
the reference rollout from KL scoring but normalizes over `G` scores without
defining the reference's `s_r`; no official code accompanies the paper. A
paper-author clarification or explicit preregistered interpretation is needed
before that branch can be called a reproduction. This ambiguity does not
affect the partial-solve weight diagnostic.

[DiffuRank](https://arxiv.org/abs/2602.12528) independently supports treating
candidate ordering as a listwise diffusion problem rather than assuming vote
count is calibrated. For ARC the label-safe version is the already queued
support-only CAPO/listwise calibration path: train on transformed support
pseudo-queries, freeze before opening evaluation-query outputs, and compare
pointwise candidate scores with a permutation/listwise objective. Do not train
on the deep correct evaluation candidates discovered post hoc. This targets
the recurring `pass@max > pass@2` gap directly and remains separate from the
generator RL causal comparison.

### Support-contrastive token credit from GCPO

[Guidance Contrastive Policy Optimization](https://arxiv.org/abs/2605.29198)
offers a complementary token-credit signal that does not depend on policy
drift from a frozen checkpoint. It computes the forward KL between the same
policy under positive and negative conditioning, converts each trajectory's
token KL values to powered empirical-CDF ranks, and multiplies the scalar group
advantage by those weights. The paper uses this to identify prompt-sensitive
image regions or reasoning tokens; its rank normalization is attractive for
ARC because raw KL scales can vary sharply with canvas size and task family.

For DRM, the positive condition is the intact support set and query input. The
least destructive negative condition is a cyclic permutation of support
**outputs** among the same task's support inputs: it preserves every grid,
shape, color histogram, support count, and query input while breaking the
demonstrated input-output relation. Tasks with fewer than two support pairs
must be excluded from the first diagnostic rather than given a qualitatively
different corruption. As with DGPO, the negative branch must advance its own
recurrent state concurrently while receiving the identical sampled/remasked
query-grid history. Reusing positive-condition recurrent latents would erase
the conditioning intervention and is invalid.

`models.drm_rl.guidance_contrastive_token_credit_weights` now implements the
isolated categorical estimator. A source audit against official commit
`e0f183de1ddad5714587be3eaed5b01be44724ee` corrected the initial linear
`[0,1]` rank draft before execution: official GCPO ranks into `(1/N,1]`,
raises percentiles to a power calibrated so the top 40% receives 80% of the
weight mass, and renormalizes to mean one. The DRM implementation preserves
that histogram transform, gives partial ties their average rank, excludes
padding, detaches weights, reports effective-token telemetry, and falls back
to the exact uniform control when the conditions produce no contrast. Because
DRM has a tiny categorical vocabulary, it uses exact forward KL over all
non-MASK colors rather than official GCPO's sampled-token k3 approximation;
this is an explicit variance-reduction adaptation, not an unreported claim of
bit-for-bit paper identity. The adjacent
`cyclic_support_output_negative_condition` helper constructs the matched
within-task intervention without mutating the positive batch and fails closed
below two supports. The estimator can return raw powered percentiles for
diagnostics, but the preregistered DRM comparison uses official per-trajectory
mean-one rescaling so the total RL coefficient matches uniform GRPO and only
credit allocation changes. Eleven focused GCPO tests plus the five DGPO tests
pass locally; the complete DRM-RL tensor and GCPO diagnostic suite passes
`208` tests after these additions.

The first gate remains training-free. It enumerates all 94 canonical support
pseudo-queries, but only the 78 with at least two remaining supports can form
the cyclic negative condition; the other 16 fail closed and are reported.
Each eligible row receives two prompt-major dynamic online complete
augmentations. The intact and cyclic-support branches advance independent
recurrent states while receiving the same sampled/remasked discrete output
grid at every one of 16 denoising actions. Four retained boundaries produce
coefficient, forward-KL, and effective-token telemetry. This requires exactly
`78 * 2 * 2 * 16 = 4,992` model-row forward calls, opens no query examples or
labels, and makes zero optimizer updates. Support target labels are used only
after coefficient construction to measure edit-region and correctness
alignment.

The executor is now implemented as
`scripts/diagnose_gcpo_support_credit.py`, with the serialized launcher
`scripts/run_local_w2048_gcpo_support_credit.sh`. Eleven estimator tests, five
DGPO tests, and three end-to-end summary/validation tests pass locally. Session
`drm_w2048_gcpo_support_credit_20260810` is queued behind the DelTA completion
marker and writes to the external artifact path
`/media/jcole75/8T/arc2026-runs/drm_w2048_gcpo_support_credit_20260810`.
Promotion requires nondegenerate KL on at least 75% of rows, mean-one credit,
mean effective-token fraction at least 0.5, positive support edit-region lift,
and positive edit lift in both augmented views for at least half of eligible
prompt pairs. Only after that gate passes should one matched 125-step
GCPO-versus-uniform arm be placed behind the conjoint-by-RL factorial. This is
a queued coefficient diagnostic, not an accuracy result and not yet an RL
training arm.

### Pair-level provenance for the first observed pre-TTT exact DRM outputs

Earlier DRM evaluations produced no exact output before task-specific TTT.
The current AIRV-32 source and matched ordinary-50k control, together with the
earlier local conjoint pass, therefore constitute the first observed pre-TTT
exact DRM outputs, not a continuation of an older zero-shot baseline. They
should still be described precisely as **pre-TTT exact under
sampled AIRV-32**, rather than greedy zero-shot accuracy. These outputs require
a stronger contamination boundary than task-identifier counts.
`scripts/analyze_pretraining_pair_overlap.py` crops
DRM's translated 30x30 representation and canonicalizes each input/output pair
under a joint D4 transform and black-preserving color permutation. It scans
only explicitly selected named pretraining families, records literal and
transformation-equivalent matches, and fails closed when a solved task lacks a
family selector. A positive match proves pair overlap within those selected
families. A negative result is deliberately narrower: it does not prove
corpus-wide held-out status because unnamed equivalent families can remain in
other sources.

The low-priority GH200-side audit
`drm_w2048_conjoint_pair_overlap_audit_20260810` completed while the matched
50k continuation retained the GPU. Across the four solved queries, it found
zero literal and zero D4/color-equivalent official-pair matches. It scanned
`1,159,846` examples in the `178,442` selected `arc_one_point_five` families,
`99,344` examples in `18,060` selected `3a25b0d8` families, and `74,822`
examples in `13,414` selected `981571dc` families. ARC-Mega and ARC-Gen-v2 had
no identifier family matching those selectors. The report SHA-256 is
`10f2dc9c2756056ea846461a200ee6595db98baa7eeaf371b68f48380c444bc4`.
This rejects simple selected-family pair retrieval but does not establish
held-out generalization: unnamed equivalent families and related task
templates outside the selected identifiers remain possible.

The candidate multiplicities show that the four conjoint hits do not all have
the same evidential strength. AIRV-32 here produced 33 identity-plus-
augmentation outputs per query. The complete candidate diagnostics give:

| Query | Source correct vote/rank | Conjoint correct vote/rank | Reading |
|---|---:|---:|---|
| `arc2_full120::981571dc`, query 0 | 30 votes, rank 1 | 16 votes, rank 1 | strong mode in both checkpoints; not a conjoint-only discovery |
| `arc15_hard100::task_30`, query 0 | absent | 18 votes, rank 1 | strong new conjoint mode |
| `arc15_hard100::task_7`, query 0 | absent | 4 votes, rank 3 | repeated but below top-2 |
| `arc2_full120::3a25b0d8`, query 1 | absent | 1 vote, rank 10 | singleton coverage only |

Thus the most defensible pre-TTT observation is not merely “four solves.” One
answer was already a dominant source-checkpoint mode, conjoint pretraining
created one additional dominant exact mode, one weaker repeated exact mode,
and one exploratory singleton. The latter two matter for candidate coverage
and post-training promotion, but only the two rank-1 cases count under top-2
submission scoring. The source and conjoint candidate-diagnostic SHA-256
values are respectively
`cd84a25fd8346d4d317baed439d9d87c1ef541859c66cd2ebadb5478b9452344`
and
`36eb53bea7a2036a187bc39b261d0691d34a4edd03fc5d42d90e981a7349967b`.
The standard task-weighted comparison reports source versus conjoint at
pass@1/2 as `0.45% -> 0.91%`, pass@5 as `0.45% -> 1.36%`, and pass@10/max as
`0.45% -> 1.59%`. Conjoint also reduced mean unique candidates from `32.48`
to `28.03`, so its added exact coverage came with somewhat more concentrated
sampling rather than a blanket diversity increase. The durable comparison is
`source_vs_conjoint_candidate_ranks.json` under the pair-overlap run root,
with SHA-256
`986260d159c22a70e6e06a22889d618f3f3627bf4adcdb221d0ac88626a3570f`.

The uninterrupted remote matched comparison is now complete and changes the
causal interpretation. All three arms have exact 100/100 ARC-1.5 and
120-task/172-query ARC-2 coverage. The ordinary-50k control reaches ARC-1.5
pass@1 `1%`, pass@2 `2%`, and pass@5/10/32 `3%`; ARC-2 is `0.8333%` at every
cutoff. The conjoint-50k treatment reaches ARC-1.5 `1%/1%/2%/2%/2%` and the
same ARC-2 `0.8333%` at every cutoff. In combined task-macro terms, control
versus conjoint is therefore pass@1 `0.909% -> 0.909%`, pass@2
`1.364% -> 0.909%`, and pass@5/10/32 `1.818% -> 1.364%`.

The control retains `981571dc` at rank one with 31 votes and adds ARC-1.5
`task_30` at rank one with 16 votes, `task_50` at rank two with two votes, and
`task_7` at rank four with three votes. Conjoint retains `981571dc` at rank one
with 13 votes and `task_30` at rank one with 21 votes, promotes `task_7` from
rank four to rank three with four votes, but loses `task_50` entirely. Thus the
conjoint exact set is a strict subset of the control exact set under this seed;
it creates no new exact candidate.

Conjoint does improve the dense content diagnostics: valid-cell accuracy is
`63.5862%` versus `60.7641%` (`+2.8222 pp`) and mean best shape-aligned cell
accuracy is `56.7302%` versus `55.6249%` (`+1.1053 pp`). But internal per-view
shape accuracy falls `8.9906% -> 8.7455%`, ranked top-two shape coverage falls
`73.5294% -> 71.6912%`, and exact top-two coverage falls from three tasks to
two. This is evidence for a real dense-fidelity effect from conjoint
pretraining, not evidence of better pre-TTT exact solving. The remaining TTT
arms are important because they test whether that denser starting signal is
more adaptable even though its pre-TTT rank/shape metrics are worse.

Matched checkpoint-update geometry rules out an adapter-only explanation for
that dense-fidelity change. On the 103,392,099 parameters shared by source,
ordinary control, and conjoint treatment, the two 50k updates have cosine
`0.6853`, nonzero-coordinate sign agreement `67.73%`, and nearly equal norms
(`12.1494 / 11.7384 = 1.0350`). Their difference is `80.78%` of the full
control-update norm. The two recurrent-layer update cosines are only `0.4960`
and `0.5832`, while the LM-head update cosine is `0.9944`. Conjoint input
denoising therefore redirects the shared recurrent solver rather than merely
training the 28 new adapter tensors, although geometry alone cannot say that
this redirection is useful. The complete report is
`/lambda/nfs/east-3/arc2026-drm/runs/drm_w2048_conjoint50k_update_geometry_20260809/common_step1650000.json`,
SHA-256
`3be8723da2f7e0ca55d31ee654cab1456adf3c1b983c72367b1fd3c84d6c3267`.

The conjoint metrics and candidate diagnostics are SHA-256
`250544b851265f27dbcf7917164de5905ab8b42fe8c42aea5fa400e3e28e9a4f`
and `9a8e97bac50ddf729d5b83765ef3ef1eb99a71dd74a6d7094f4f55881e0f8c53`;
the matched-control candidate diagnostics are
`989688f6491332cce375500ef6f951dabc008551175e9a433868b82253dfb115`.
The extra 50,000 ordinary pretraining steps explain the emergence of pre-TTT
exact answers; the conjoint objective changes dense fidelity but does not add
exact coverage beyond that matched continuation.

### Signed entropy-capacity credit from HAPO

[Where Hindsight Credit Can Reside: A Signed-Capacity View of Token Updates in
RLVR](https://arxiv.org/abs/2604.11056) provides another token-credit mechanism
that is materially different from the frozen-reference Hellinger weighting in
DGPO. Within each prompt's rollout group it standardizes the policy entropy of
all valid token actions, clips that standardized value to
`[-abs(A) / phi, abs(A) / phi]`, and adds it in the sign direction of the
scalar verifier advantage. High-entropy actions therefore receive a larger
magnitude update on both successful and unsuccessful rollouts, low-entropy
actions receive a smaller one, and `alpha <= 1, phi > 1` preserve the sign of
every nonzero advantage. This is bounded advantage shaping, not a reward,
critic, KL penalty, or mean-one token-weighting rule.

The paper's main experiments use `alpha=0.2, phi=2`; its sensitivity study
reports the strongest tradeoff at `alpha=0.2`, robustness through roughly
`alpha<=0.4`, and slower convergence at larger values. A source audit caught
and corrected the initial staged `alpha=0.5` default before execution. Both
the support-only gate and any promoted matched arm therefore use the
paper-selected `alpha=0.2, phi=2` setting.

`models.drm_rl.hindsight_aware_token_advantages` now implements the isolated
categorical estimator. Entropy normalization is prompt-group-local with
population variance, caller-supplied invalid actions are excluded, all rollout
statistics and outputs are detached, and constant-entropy groups fall back
exactly to the ordinary broadcast scalar advantage. Telemetry records capacity
dispersion,
standardized-entropy dispersion, base and shaped advantage magnitude,
positive- and negative-reward high-entropy amplification, sign violations,
and degenerate-group frequency. Four focused estimator test families cover the
exact formula, both reward signs, sign preservation, constant-entropy fallback,
group independence, caller-invalid action exclusion, stopped gradients, and
invalid controls.

For DRM, a token action means only a retained cell action that actually enters
the selected replay-boundary likelihood. Unselected proposals and actions
marginalized from that likelihood must not participate. A retained proposal
outside the labeled target extent remains a policy action because its presence
can change predicted output shape; its padding/invalid status is therefore
measured only post hoc rather than leaked into HAPO credit. Entropy statistics
must be normalized inside the exact rollout/view group for one augmented
prompt, never across unrelated tasks or an arbitrary optimizer batch. The
scalar advantage remains the existing support verifier group advantage;
target-cell correctness may be inspected only afterward as a diagnostic and
cannot enter the shaping rule.

The support-only feasibility executor is now implemented as
`scripts/diagnose_hapo_token_credit.py`, with serialized launcher
`scripts/run_local_w2048_hapo_token_credit.sh`. It visits all 94 canonical
support pseudo-prompts, draws four rollouts, retains four uniformly spaced
noninitial denoising boundaries, performs exactly
`94 * 4 * 16 = 6,016` model-row calls, makes zero optimizer updates, and never
opens query examples or labels. Entropies from all retained actions across the
four boundaries are concatenated before prompt-group normalization. This
matches HAPO's trajectory-token normalization much better than the initially
staged final-boundary-only diagnostic while keeping rollout compute fixed and
matching the intended DRM replay-boundary budget. HAPO credit uses only
behavior-policy entropy and the scalar support verifier advantage. Cell labels
enter only after coefficient construction to test whether amplified actions
have a higher terminal error rate than damped actions. A primary-source audit
confirmed equations 5--6, `alpha=0.2`, and `phi=2`; the revised executor tests
plus the complete tensor suite give `211` passing focused tests.

Persistent session `drm_w2048_hapo_token_credit_20260810` waits behind the
GCPO support diagnostic, so it cannot compete with the active decoder screen.
Promotion requires at least 75% nondegenerate prompt groups, both advantage
signs, zero sign violations, magnitude-ratio `p90-p10 >= 0.05`, and positive
support terminal-error lift among amplified actions. If that gate passes, run
one matched `alpha=0.2, phi=2` ablation after the conjoint-by-RL factorial,
holding checkpoint, rollout group, views, optimizer, action horizon, SFT
anchor, and AIRV evaluation fixed. This is queued coefficient diagnostics and
a preregistered future direction, not an accuracy result or a queued training
arm.

### Future-KL is inert in the current one-epoch DRM update

[FIPO: Eliciting Deep Reasoning with Future-KL Influenced Policy
Optimization](https://arxiv.org/abs/2603.19835) reweights an outcome advantage
using the signed change in the sampled action's log probability under the
current policy relative to the behavior policy. The official implementation,
audited at commit `9f8ff2ffdcb0211240456d9d71102e61fc4239e5`, forms
`delta_t = log pi_current(a_t) - log pi_behavior(a_t)`, excludes action ratios
above the dual-clip safety threshold from the future sum, discounts subsequent
deltas with `gamma = 2^(-1 / tau)`, exponentiates the accumulated value, clips
the influence weight, and detaches it before multiplying the ordinary
advantage. The released 32B recipe uses `tau=32`, includes the current action,
uses the complete future window and a sum rather than an average, filters at
ratio `10`, and clips one-sided to `[1, 1.2]`.

This is not an immediately useful new arm under the current winning DRM
protocol. Ordinary DRM GRPO uses one policy epoch and one optimizer update per
fresh rollout batch. At its sole loss evaluation the current and behavior
policies are the same checkpoint, so every `delta_t` is zero, every Future-KL
sum is zero, and every detached influence weight is one, up to recomputation
roundoff. Adding a `future_kl` switch to that path would therefore create an
apparently novel arm that is causally identical to the scalar-advantage
control.

FIPO becomes nontrivial only when a rollout is reused after an optimizer
update, as in the existing four-policy-epoch GSPO screen, or when sequential
minibatches deliberately share behavior-policy actions. A faithful DRM
mapping must also respect causal time: cells selected at one denoising
boundary are parallel components of one composite action, not an arbitrary
left-to-right token sequence. Future shifts should be accumulated over later
retained denoising boundaries, then used to weight the composite token and
position likelihood at the current boundary. Flattening contemporaneous grid
cells would manufacture a nonexistent temporal order.

Do not implement or queue standalone one-epoch FIPO. If GSPO-4 passes its
preregistered exact-rank gate, first add an equation-level fixed-rollout test
showing uniform weights in epoch one and nonuniform, detached weights after the
first update. Then compare matched `GSPO-4` and `GSPO-4 + Future-KL` arms with
identical behavior rollouts, policy epochs, optimizer updates, clipping, SFT
anchor, and AIRV budgets. Use the released `tau=32`, include-current,
full-window, ratio-10 filter, and `[1, 1.2]` clip initially. Require nonzero
boundary-weight dispersion after epoch one and report per-epoch dispersion;
otherwise skip the accuracy arm. This is a conditional design audit, not an
implemented or queued experiment.

### Hybrid hindsight self-distillation: distinguish correction from disguised SFT

[H2SD: Hybrid Hindsight Self-Distillation](https://arxiv.org/abs/2607.18955)
routes successful and failed rollouts differently. Its formal definition
writes the privileged teacher as the same current policy with stopped teacher
gradients, but the reported experimental implementation initializes the
teacher from the initial policy checkpoint and never synchronizes it. Reproduce
the reported result with that frozen initial-policy teacher; treat a refreshed
stopped-current teacher as a separate ablation, not as paper-faithful H2SD. For
a successful rollout, the teacher sees the verified response plus a rephrasing
instruction and only modulates the magnitude of the reward-directed update.
For a failed rollout, the teacher sees an offline reference hint and supplies
a stopped distribution through student-to-teacher reverse KL. The reported
setting uses eight rollouts, learning rate `1e-5`, reverse-KL coefficient one,
RLSD magnitude/clip controls `1.0/0.2`, and a top-100 approximation for failed
trajectories. The implementation retains exact probabilities for the
student's top 100 tokens and merges the remaining probability into a tail
bucket; it is not simply top-100 teacher support. Its offline Kimi-K2.6 hints
are retained only when the final answer verifies, while their intermediate
reasoning is not independently verified.

The closest DRM mapping is support-only leave-one-out training. A successful
sampled grid is already verified and can become privileged teacher context;
an equivariant D4/color view is the grid analogue of rephrasing, with teacher
probabilities mapped back to the student's original cells and colors before
magnitude-only credit is calculated. For a failed rollout, the frozen teacher
can receive the held-out support output as privileged context and provide
reverse-KL correction at the same sampled denoising states. Neither branch is
available on an unlabeled evaluation query, which is acceptable for
post-training or TTT on official support examples but must be explicit.
The current ARC encoding has vocabulary size 13, including padding and MASK,
so the language-model top-100 memory approximation is unnecessary: mask
illegal tokens and compute the exact full categorical reverse KL over the
remaining colors. This makes H2SD's distributional diagnostic inexpensive;
constructing a genuinely process-rich privileged hint remains the hard part.

There is a serious identification problem: adding the held-out query
input/output as a teacher demonstration may let the teacher copy the answer,
making reverse KL nearly equivalent to ordinary supervised denoising. That
would be a more expensive SFT anchor, not evidence for a new RL mechanism.
Before implementing a training arm, run a zero-update support diagnostic with
the frozen source teacher and identical dynamic online views. At matched
sampled states, compare three teacher conditions: no privilege, the verified
output paired with its real input, and the same output under a mismatched-input
copy-shortcut control. Record target-token probability, entropy, exact/cell
reconstruction, reverse-KL gradient cosine with ordinary target cross-entropy,
and cross-view agreement. Require both successful and failed trajectories,
target-probability improvement that is not reproduced by the mismatched-input
control, and reverse-KL versus SFT gradient cosine below `0.95`. If those gates
fail, retain H2SD only as motivation for the existing SFT anchor. If they pass,
the first causal comparison is matched scalar GRPO plus the same SFT anchor
versus hybrid routing; it must not replace or delay the conjoint-by-RL
factorial. This is a documented future diagnostic, not a queued run or result.

### Successful-peer scratchpad conditioning from path-conditioned HSD

[Localizing Credit at the Divergence: Path-Conditioned Self-Distillation for
LLM Reasoning](https://arxiv.org/abs/2606.15576) replaces endpoint-only
privilege with a verified successful sibling rollout from the same on-policy
group. The sibling is already available from ordinary group sampling, so it
adds no rollout. The current policy plays both roles: the teacher receives the
successful path as privileged context while scoring the failed trajectory,
and its full-vocabulary distribution is stopped before teacher-to-student KL.
Credit then concentrates near their first meaningful divergence. Groups
without a successful peer fall back to answer-only context; a separate frozen
initial policy is used only for the ordinary reverse-KL regularizer.

DRM cannot concatenate a textual reasoning path, but it already carries a
trajectory-specific scratchpad through every denoising boundary. The closest
model-native translation is therefore a **successful-peer scratchpad
teacher**. Generate the ordinary retained traces for one prompt group. For a
failed sibling at a selected boundary, construct the frozen teacher state from
the failed sibling's discrete grid, task prefix, clock, and mask fraction, but
use the successful peer's same-boundary scratchpad. The student retains its
own scratchpad. This asks which cell distribution would change if the failed
visible grid had followed the successful internal path; it does not append or
otherwise expose the target output grid.

That makes the queued gate a deliberately stricter **scratchpad carrier
test**, not a paper-faithful HSD training objective. The paper supplies both
the ground-truth answer and the successful path to a stopped current-policy
teacher. If the carrier gate passes, any eventual support-only training study
must retain matched endpoint-only and endpoint-plus-successful-scratchpad
conditions; scratchpad-only cannot be reported as full HSD, and the teacher
must be recomputed from the current policy with stopped gradients rather than
held fixed at the initial checkpoint.

The first experiment must be zero-update and support-only. Compare four
teacher contexts on exactly the same failed state: its own frozen-source
scratchpad, a randomly selected failed sibling scratchpad, the successful
sibling scratchpad, and an endpoint-only correct-grid demonstration. Report
mixed-group coverage, full-vocabulary KL by cell and boundary, concentration
on cells where failed and successful final grids disagree, target-token
probability lift, first-divergence localization, and paired dynamic-view
agreement. Labels may select the successful peer and score these diagnostics,
but never enter the teacher state in the scratchpad condition. Require useful
mixed groups, target-probability lift over both own-state and random-failed
controls, stronger disagreement-cell than agreement-cell KL, and stable
cross-view localization. If those gates pass, compare the identical scalar
GRPO/SFT recipe with and without a stopped full-vocabulary teacher-to-student
KL term. If they fail, the peer scratchpad is not a faithful carrier of
successful path information.

That diagnostic is now implemented in
`scripts/diagnose_peer_scratchpad_hsd.py` and serialized by
`scripts/run_local_w2048_peer_scratchpad_hsd.sh`. It enumerates all 94
canonical ARC-2 holdout support pseudo-queries, creates two dynamic-online
complete D4/color/translation views, and draws four rollouts per view. Only
mixed verifier groups enter the teacher comparison. Every failed trajectory
is replayed from its exact visible grid, task prefix, clock, and mask fraction
under (1) its own scratchpad, (2) a seeded uniform successful sibling's
scratchpad at the same retained boundary, and, when available, (3) a seeded
uniform different failed sibling's scratchpad. A fourth explicitly privileged
upper bound forward-masks
the successful final grid at the failed boundary and resets the scratchpad.
The successful-peer condition itself never contains the target or successful
grid; support labels are used only to select the successful sibling and score
the stopped diagnostic afterward.

The rollout budget is exactly `94 * 2 * 4 * 16 = 12,032` model-row calls;
the report separately counts the conditional one-boundary teacher forwards,
whose number depends on mixed-group coverage. It measures target-token
probability lift, full-vocabulary forward KL, KL localization on final-grid
disagreement versus agreement cells, a random-failed control, the privileged
endpoint upper bound, and paired-view lift stability. Promotion requires at
least ten original prompts with a mixed group, positive target-probability
lift exceeding the random-failed control, larger KL on disagreement cells,
and positive lift in both dynamic views for at least half of paired mixed
prompts. Seven focused tests cover deterministic and seeded-uniform peer
selection, the distinct failed control, promotion/rejection logic,
schema/range failures, and launcher provenance. Persistent session
`drm_w2048_peer_scratchpad_hsd_20260810` waits
behind the HAPO diagnostic and owns no GPU while waiting. This is a queued
zero-update feasibility result, not an accuracy result or a training arm.

### Rank-promotion frontier after full-suite 100k-example TTT

The first accepted matched-control full-suite result changes the immediate RL
problem substantially. Before TTT, AIRV-32 contained only four exact query
outputs, three in the top two and one at rank four. After 100,000 dynamically
augmented support examples, it contains 41 exact query outputs: 35 are already
ranked first or second and only six remain below rank two. Mean correct rank
among covered outputs is `3.10`, but its median is one; the mean is driven by
six singleton-vote tail candidates rather than broad ranking failure.

The exact promotion frontier is ARC-1.5 `task_21` rank 21, `task_10` rank 27,
and `task_48` rank 9, plus ARC-2 `4c3d4a41` query 1 rank 4,
`71e489b6` query 0 rank 11, and `58490d8a` query 0 rank 16. Every one has one
vote. ARC-1.5 contributes 32 covered outputs/29 top-two; ARC-2 contributes
9/6. By contrast, the 35 already-top-two exact outputs average much stronger
support, and the complete covered set averages 14.17 correct votes. Mean
candidate diversity changes only modestly from `29.28` before TTT to `28.38`
after TTT.

TTT mostly creates coverage rather than simply promoting the four pre-TTT
candidates. Three persist (`task_30` and `981571dc` remain rank one, while
`task_7` moves rank four to rank one), `task_50` disappears from AIRV-32, and
38 exact query outputs are newly covered. This asymmetric gain/loss is another
reason to retain candidate-transition reporting around RL rather than judging
only a scalar pass@2 delta.

This argues against treating the next RL arm as a pure global ranker. The
prespecified conjoint-by-RL factorial should retain both top-two and pass@32:
an apparent pass@2 gain is useful only if it does not destroy the many robust
top-one modes, while the six singleton tail modes reveal whether RL preserves
or promotes rare correct hypotheses. The direct interaction study already
does this with identical AdamW-125 GRPO on both matched-control and annealed-
conjoint TTT sources. No additional GPU arm is warranted before that factorial
reports candidate-rank transitions.

The CPU-only matched self-ensemble also completed. The prespecified label-blind
equal-source vote over source, ordinary control, and conjoint gives combined
pass@1/pass@2 `2/220 = 0.909%` and pass@5/10/32 `4/220 = 1.818%`. It therefore
matches the control at pass@1 and maximum coverage but **reduces** top-two
coverage from the control's `3/220` to `2/220`. Replaying only each source's
top two gives the same `2/220` top-two result. This is unsurprising after label
inspection: the conjoint exact set is already contained in the control set,
so the oracle retained-candidate union is also only `4/220`. The label-free
candidate pools are nevertheless diverse—control/conjoint mean Jaccard is
only `0.0243` and same-top-one frequency `0.261`—but that diversity does not
contain an additional correct answer in this run. Historical diagnostics hold
hashes rather than grids, so this analysis cannot materialize a submission.
Artifacts are under `analysis/zero_shot_self_ensemble` in the full-evaluation
run root.

The completed clean-input/no-aux TTT evaluation of the conjoint-50k checkpoint
sharpens this motivation. Relative to the matched ordinary-50k TTT control,
combined pass@2 falls `15.3788% -> 14.6970%`, while pass@32 rises
`17.6515% -> 18.1061%`. ARC-2 improves at every cutoff, but ARC-1.5 loses two
top-two solves. Both models contain 35 exact query outputs in their top two,
yet only 26 are shared; the conjoint model gains nine and loses nine. Its
AIRV-32 pool gains ten exact outputs and loses eight, for a net `41 -> 43`,
while singleton correct candidates rise `6 -> 9`. This is direct evidence that
the relevant RL outcome is candidate preservation plus promotion, not merely
more terminal exact reward. A calibration-aware or pairwise arm must report
the complete transition matrix and may not claim success from pass@32 alone.
The same candidates also show lower label-informed calibration under every
recorded label-free statistic: top-one vote-share AUC falls
`0.9356 -> 0.8774`, candidate vote-count AUC `0.9208 -> 0.8884`, and candidate
halt-score AUC `0.8452 -> 0.8200`. This does not prove CAPO will improve exact
accuracy, but it turns calibration from an abstract concern into a measured
failure mode for the conjoint source.

On the 30 ARC-2 identifiers absent from the NVARC-v2 family-name inventory,
clean conjoint covers two exact queries versus one for control, moving
task-macro pass@2 from `1.1111%` to `2.7778%`. This is only one net query and
identifier absence is not transformation-aware deduplication, so it is a
directional transfer signal rather than proof of generalization. The matched
RL analysis should preserve this slice to check whether rank improvement comes
at the expense of its small new coverage gain.

### Early-half structural credit from VideoRLVR

[VideoRLVR](https://arxiv.org/abs/2605.15458) is not a masked-language-model
paper, but its visual reasoning setting is unusually close to DRM. It samples
the complete 20-step diffusion trajectory and terminal verifier reward, while
restricting stochastic exploration, log-probability calculation, and gradient
backpropagation to the first 10 high-noise steps. The authors' premise is that
coarse layout and long-range planning are established early, whereas later
steps mainly refine local appearance; their ablation reports roughly 40%
lower training latency with nearly preserved reasoning performance. They also
find dense decomposed rewards especially important when exact successes are
rare, paralleling DRM's exact, row, and cell-level support rewards.

The DRM implementation isolates the credit-location claim without pretending
to reproduce continuous SDE transitions. `early_half` retains evenly spaced
actions from boundaries `0..7` of the 16-step rollout; `late_half` retains the
same count from `8..15`. Both arms still generate the full trajectory, use the
same terminal generalized-GRPO rewards and rollout seed, and replay four
boundaries, so the comparison changes only where gradient credit is applied.
The existing full-trajectory uniform arm from the conjoint-by-RL factorial is
the third reference. This is a compute-matched location ablation, not a
paper-faithful efficiency reproduction, because VideoRLVR backpropagates every
step in its selected half. The paper also restricts stochastic perturbation
and reference-KL computation to that half. DRM deliberately keeps full-rollout
sampling identical and retains its SFT anchor rather than introducing an SDE
KL, so the result can answer only where terminal credit is most useful, not
whether the paper's approximately 40% speedup transfers.

`_half_window_boundary_indices` fails closed on duplicate selection, handles
odd and degenerate horizons explicitly, and is exposed through
`--gradient-boundary-selection {early_half,late_half}`. Four unit/integration
checks plus two launcher checks pass locally and on the GH200 (`6 passed`).
The persistent session `drm_w2048_early_step_focus_rl_20260810` uses the
matched ordinary-50k plus 100,000-example TTT source, AdamW `1e-6`, 125 RL
updates, group four, two dynamic online complete views, and full ARC-1.5
hard100 plus ARC-2 full120 AIRV-32 evaluation. It waits strictly behind
`CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE`, so it cannot alter or delay the
primary conjoint experiment. No early-step-focus result exists yet.

### Calibration-aware sequence advantages for AIRV rank promotion

[Calibration-Aware Policy Optimization (CAPO)](https://arxiv.org/abs/2604.12632)
addresses a failure mode that is unusually well matched to DRM: ordinary GRPO
can improve exact accuracy while making incorrect rollouts more confident than
correct siblings. CAPO replaces the reward-only group advantage with a
pairwise logistic AUC surrogate. For each correct/wrong sibling pair, its
weight is `sigmoid(-(confidence_correct - confidence_wrong) / tau)`, so a
misranked pair receives more credit than an already well-ordered pair. Correct
trajectories receive the positive sum of their pair weights and incorrect
trajectories receive the corresponding negative sum. The paper uses mean
token log probability as confidence, PPO-style clipping, `tau=0.6` for its
1.5B model, and a frozen-reference likelihood mask that removes the least
plausible quartile of correct samples and the most plausible quartile of
incorrect samples. Its 1.5B setup uses rollout group eight, 600 updates,
learning rate `1e-6`, PPO clip `0.2`, and zero entropy/KL coefficients. The DRM
gate's group four and zero optimizer updates are explicit compute-matched
diagnostic deviations, not paper-faithful training settings.

This is more directly aimed at top-two AIRV quality than another generic
reward shaper. The current matched-control post-TTT pool contains 41 exact
query outputs, but six are singleton-vote candidates below rank two. A
calibration-aware update could promote a correct low-confidence trajectory
without treating every exact sibling as equally informative. It is not a
learned verifier: correctness is still supplied by held-out support outputs
during post-training, while the deployable score remains the model's own
label-free likelihood or AIRV consensus.

The first DRM experiment is deliberately a zero-update gate rather than an
accuracy arm. `scripts/diagnose_capo_sequence_calibration.py` enumerates all 94
ARC-2 holdout support pseudo-queries, creates two fresh complete
D4/color/translation views per pseudo-query, and draws four sibling rollouts
per view. Its fixed budget is `94 * 2 * 4 * 16 = 12,032` model-row forwards.
It never opens query labels and reports trajectory and within-group exact AUC,
mixed-group and correct/wrong-pair counts, highest-likelihood selection versus
random and oracle siblings, logistic pair-weight concentration on misranked
pairs, and class-conditional reference-mask retention. The behavior/source
checkpoint is frozen and supplies both the rollout confidence and the
reference score, matching CAPO's initialization point without model updates.
The confidence calculation is action-count exact: DRM returns a normalized
mean token log probability at each denoising boundary, and the diagnostic
weights it by that boundary's realized scheduled selection count before
dividing by the total selected-token actions. This makes every sampled token
action contribute once, rather than overweighting early small commit sets.

Promotion requires at least ten mixed groups, twenty correct/wrong pairs, five
retained trajectories of each advantage sign, and at least ten percent
misranked-or-tied pairs. These gates establish that a calibration objective has
usable support signal; they do not claim improved accuracy. Only a passing
diagnostic should add a matched CAPO arm after the conjoint-by-RL factorial,
with identical source, dynamic views, rollout count, optimizer updates, SFT
anchor, and AIRV-32 evaluation as scalar GRPO. That arm must report pass@1,
pass@2, pass@32, correct-candidate rank transitions, exact-confidence AUC, and
losses of previously robust top-two candidates. Persistent local session
`drm_w2048_capo_sequence_calibration_20260810` completed on the raw step-1.6M
checkpoint. None of its 752 support rollouts was exact, so it had zero mixed
groups and zero correct/wrong pairs and correctly rejected CAPO training. That
is an exact-reward starvation result for the raw checkpoint, **not** evidence
against calibration-aware training after TTT. Its summary SHA-256 is
`65629124d0bc170244f367a10b46f935fb152cd28962f1a867da8a682d721ba6`.
The draft/refine screen consumed that terminal marker and is now active.

A prespecified repeat is therefore serialized behind the draft/refine screen
as `drm_w2048_capo_post_ttt_sequence_calibration_20260810`. It runs the same
zero-update protocol on the matched-control 100,000-example TTT checkpoint,
whose SHA-256 is
`5cacc9fc0d16321914c6f6276a6f291e62b87db8bea6c80a616f2054f6fdeea1`.
Only that repeat can license a CAPO optimizer arm; it is already alive and
waiting without owning GPU memory.

The CAPO paper's answer-cluster inference rule was separately replayed on the
five currently complete full-suite pools. Candidate diagnostics do not retain
a diffusion sequence likelihood, so the only exact saved analogue is summed
halt-confidence mass: `vote_count * mean_halt_score`. This is label-free at
ranking time and exactly sums the per-view halt scores for all views producing
the same grid, but it is materially different from the paper's summed
`exp(mean token log probability)` and is named accordingly. It yielded no win
over ordinary `(vote_count, mean_halt_score)` ranking: four pools tied on every
metric, while the post-TTT ordinary control lost one raw pass@1 query
(`31/272 -> 30/272`) and tied pass@2/pass@5. The lost top-one was the correct
`task_7` candidate, whose 13 votes at mean halt score `0.2286` were displaced
by an incorrect 12-vote candidate at `0.3020`. The no-aux post-TTT arm tied at
all cutoffs. Therefore do not change AIRV ranking to halt-confidence mass. This
does not reject CAPO training because the queued gate uses selected-action
token log likelihood, not the halt head. Reproducible output:
`/media/jcole75/8T/arc2026-runs/drm_w2048_capo_confidence_mass_replay_20260810/summary.json`,
SHA-256
`14dc95a64f6ab3e5d15bdaf63c0692862f67e8031fbf19c5e5761eab18e319f0`.

### Online denoising-process rewards from cached intermediate states

[Denoising Process Rewards](https://aclanthology.org/2026.acl-long.1978/)
adds support-verifiable credit for the quality of a diffusion trajectory before
its terminal answer. For a sampled intermediate state, it draws fresh suffix
completions and subtracts the full-rollout group's success rate from the
suffix success rate. That process reward is added only to rollouts whose
ordinary outcome advantage is positive. This is distinct from DRM's existing
`--denoising-progress-coef`: the current arm scores a one-step self-generated
progress proxy, whereas DPR estimates the probability of eventually reaching
an exactly correct answer by actually completing the cached trajectory more
than once. It also avoids a learned correctness head; the only supervision is
the same exact support-output verifier already used by GRPO.

The first DRM experiment is a zero-update diagnostic, not another prematurely
queued training arm. `scripts/diagnose_denoising_process_rewards.py` uses the
existing exact cached-state suffix continuation path. On each support-only
pseudo-query it creates two fresh, complete, task-consistent online
D4/color/translation views, draws four full rollouts per view, chooses one
seeded random interior boundary independently for every rollout, and draws
three fresh suffixes from that exact cached grid, recurrent state, and
scratchpad. Three matches the paper's reported `num_rep` reference and reduces
the variance of a binary exact-success estimate relative to the original
two-branch draft.
For prompt-view `i` and rollout `j`, it records

`DPR_ij = mean_k exact(suffix_ijk) - mean_j exact(full_ij)`

and reconstructs the paper's gated advantage

`A_total_ij = A_outcome_ij + 1[A_outcome_ij > 0] * DPR_ij`.

The diagnostic fails closed on fewer than two views, full rollouts, or suffix
branches; loads only the training/support split; performs zero optimizer
updates; and stores the exact, baseline, process-reward, gated-credit, selected
boundary, and suffix-compute tensors. Its preregistered gate requires at least
10% mixed full-rollout groups, process-reward standard deviation at least
0.10, at least eight positive-outcome samples, and positive candidate-index-
coupled DPR correlation across the two independently augmented views. The
cross-view term is only a stability screen because corresponding rollout
indices are not semantically identical hypotheses.

If the gate passes, compare the established scalar generalized-GRPO recipe to
an otherwise identical scalar-plus-DPR arm, starting from the same selected
source and reporting support signal, compute multiplier, full ARC-1.5
hard100/ARC-2 full120 pass@1/pass@2/pass@32, and exact-candidate gains/losses.

The zero-update gate is now executable as
`scripts/run_gh200_w2048_denoising_process_reward_diagnostic.sh`. It uses the
preregistered practical annealed-conjoint source from the factorial's
two-source manifest, not a post-hoc winner selected from factorial query
accuracy. It checks the checkpoint/config hashes and zero-augmentation
758-support-row suite, then evaluates exactly 94 original support prompts:
47 distinct ARC-1.5 tasks and 47 distinct ARC-AGI-2 tasks, with at most one
support pair per task. The seeded shuffled selection and all 94 task identifiers
are stored in the report, preventing an accidental positional or duplicate-task
sample from passing the gate. Those prompts produce 188 online views, 752 full
rollouts, and 2,256 cached-state suffix branches.
The isolated SRPO checkout already contained the exact suffix continuation
implementation. The report now also conditions process success, reward mean,
reward variance, positive-reward frequency, and positive-outcome DPR on the
randomly selected boundary step; this will distinguish a real early/late
credit pattern from an aggregate signal produced by only one trajectory
region. A remote dry provenance replay confirms the exact `47/47` split and
`94/94` unique tasks. After the exact-gate correction, `17` focused tests and
shell/Python static checks pass there. The pinned remote model, trainer,
diagnostic-launcher, and training-launcher SHA-256 values are
`cea8be6bed28a3487fc5fd72efccbe7dd9ea05e098f41427c95604a39ac664b4`,
`2a1000e39ba055a5564433a5709da2618d4083f1127c2541915e83612a5690ce`,
`4cd6963aadfcb71b9e3282a212e73ca11e24b36a10c3b97cb2358b8a8dc6fb3b`,
and `a2c0fac7704baf16c86506d5c9c27bafe8ad526d1e5cc129375882493640142b`.

Persistent session
`drm_w2048_denoising_process_reward_diag_20260810` waits for
`EARLY_STEP_FOCUS_RL_COMPLETE`. Both the diagnostic and conditional-training
waiters were restarted with the corrected exact gate before either had used
the GPU or written a trajectory/checkpoint artifact. The previously idle denoising-progress session
was safely relaunched to wait for DPR's terminal marker, giving the single
GPU-producing chain `conjoint factorial -> early-step focus -> DPR diagnostic
-> denoising-progress`. Thus the diagnostic does not race or delay the primary
conjoint factorial, and the GH200 remains continuously handed off. This is
queued work, not a DPR result.

The official paper was subsequently audited at the equation and appendix
level rather than inferred from its abstract. Its efficient estimator fixes
one endpoint at the fully masked initial state, samples one intermediate
timestep, estimates exact-success probability from fresh suffix completions,
and defines process reward as later-state success minus the ordinary rollout
group's initial-state success. Crucially, Eq. 6 does **not** introduce a
separate boundary-only objective: it uses
`A_total = A_outcome + 1[A_outcome > 0] * R_process`. This preserves the
ordinary GRPO action replay and uses DPR only to refine positive-outcome
credit. ARC needs no appended continuation tokens because its complete action
space is the fixed output canvas; exact recurrent, scratchpad, grid, and clock
state are resumed instead.

The process-reward estimator and correctness gate are now implemented in
`models/drm_rl.py` and `train_drm_rl.py` behind default-off flags
`--denoising-process-reward-coef` and `--denoising-process-branches`.
Every update samples random retained intermediate states, generates multiple
fresh suffixes without gradient tracking, estimates exact DPR against each
prompt-view rollout-group baseline, and adds it only where the binary exact
reward has positive mean-centered advantage. Dedicated RNG streams prevent suffix
sampling from perturbing the matched base rollout stream. The implementation
logs baseline success, suffix success, process reward, gated reward, total
advantage, selected boundary, suffix length, and suffix exact/dense metrics.
Focused helper, integration, metadata, launcher, and diagnostic tests pass.

An equation-level prelaunch audit caught a consequential mismatch in the
first trainer draft. The paper's Equation 1 is binary-correctness centered and
Equation 6 gates DPR with `A_exact > 0`; the draft instead gated with DRM's
shaped ARC advantage. A wrong candidate with good shape/cell reward could
therefore receive positive DPR credit. The corrected helper derives the gate
only from `exact - mean_group(exact)` and has a regression test in which the
wrong rollout deliberately has the largest shaped advantage. The treatment
still retains the stronger shaped DRM advantage as its base and adds the
paper's exact-gated process term, so it is a practical DPR adaptation rather
than a claim to reproduce the paper's complete mean-centered GRPO objective.
If this practical arm improves AIRV-32, the next fidelity ablation should add
a matched binary-exact mean-centered control and binary-exact-plus-DPR arm.
That four-cell comparison would separate cached-state process credit from
replacing DRM's shaped reward; it is deliberately not placed ahead of the
support-only signal gate.

The conditional matched launcher is
`scripts/run_gh200_w2048_dpr_rl.sh`. It runs only if the support-only DPR gate
passes; otherwise it records a zero-update skipped terminal marker. On a pass,
it starts both scalar generalized GRPO and scalar-plus-DPR from the same
query-label-free annealed-conjoint source with AdamW, LR `1e-6`, 125 updates,
batch `8`, group `4`, two dynamic complete online views, four
`random_uniform_all` replay boundaries, identical seed, and the same clean SFT
anchor. It uses three suffix branches per rollout, matching the paper's
reported replication count. Both arms receive full ARC-1.5 hard100 plus
ARC-AGI-2 full120 AIRV-32
evaluation and a paired 10,000-sample rank analysis. The older
denoising-progress arm now waits for DPR's training-or-skip terminal marker,
so the single GH200 frontier is
`factorial -> early focus -> DPR diagnostic -> conditional matched DPR RL ->
denoising progress` with no race. This is executable queued work, not a DPR
accuracy result.

### Consensus-GRPO must remove ARC canvas translation before it can be a reward

[Consensus Group Relative Policy Optimization
(C-GRPO)](https://arxiv.org/abs/2602.03102) distills Minimum Bayes Risk
sample-and-rerank behavior into policy training. It assigns each sampled
candidate a reference-free utility from its agreement with sibling policy
samples and then optimizes that utility group-relatively. The paper requires
neither gold references nor explicit preference labels, making its objective
conceptually attractive for amortizing AIRV consensus into DRM rather than
paying the full multi-sample cost only at inference.

Naive 30x30 ARC agreement is invalid for this purpose. Most cells are shared
padding, and dynamic augmentation can translate the same logical output to a
different canvas offset. Raw cell agreement would therefore reward blank
background and penalize two transformation-equivalent answers solely because
of placement. Exact duplicate frequency is also too sparse to be useful in the
current decoder screen, which produces roughly 27--29 distinct grids from 33
views on the adapted checkpoint.

The first implementation is consequently a label-free **diagnostic utility**,
not a training arm. `models.drm_rl.arc_candidate_consensus_utility` crops every
candidate to the bounding box of emitted ARC color tokens before comparing
siblings. Blank candidates and different-shape pairs receive zero. Same-shape
pairs receive `0.5 + 0.5 * cell_agreement`, so shape agreement cannot be
outvoted by a large blank canvas, and exact cropped siblings receive one. The
function records per-candidate utility, exact-sibling availability, pairwise
shape match, cropped-cell agreement, and exact agreement. Eight focused tests
cover translation invariance, partial agreement, blank/different-shape pairs,
group completeness, tensor shape, grid size, and invalid output tokens.

This still has an important residual risk: background cells *inside* a
prediction's own bounding box can dominate agreement for sparse shapes. Before
any optimizer update, a support-only rollout diagnostic must compare this
utility against exact correctness and padding-safe cell accuracy after labels
are used only for measurement. It should report mixed-utility group fraction,
utility variance, exact AUC, cell-accuracy correlation, exact-sibling rate,
and selection accuracy versus vote count and behavior likelihood. Promote a
small matched C-GRPO arm only if cropped consensus beats both existing
label-free selectors and remains informative on groups without exact
duplicates. The audit is now integrated into the already queued CAPO
support-only diagnostic: it reuses the same 752 rollout predictions and adds
zero model forwards or optimizer updates. Its schema stores the raw
predictions and consensus tensors so every selector statistic is reproducible.
It must follow the prespecified conjoint-by-RL factorial and use
the same source, group/view budget, optimizer updates, SFT anchor, and full
ARC-1.5 hard100 plus ARC-2 full120 AIRV evaluation. No C-GRPO accuracy result
exists yet.

### RL-ZVP supplies entropy-shaped credit where exact GRPO is silent

[RL-ZVP](https://arxiv.org/abs/2509.21880) directly targets the exact-reward
collapse now measured by `rl/exact_advantage_collapse_rate`. For an exact
all-correct group, its token advantage is `alpha * H`; for an exact all-wrong
group it is `-alpha * (H_max - H)`. High-entropy decisions are therefore
reinforced more strongly on success and penalized less severely on failure.
Mixed groups revert to ordinary exact GRPO. This differs materially from the
queued binary Sign estimator: Sign assigns the same `+1` or `-1` to every
token in a homogeneous trajectory, whereas RL-ZVP preserves within-response
credit variation and is less likely to suppress every exploratory choice in
an all-wrong group.

The implementation is opt-in through `--rl-zvp-exact-coef` and
`--rl-zvp-alpha`. A coefficient of one is the exact branch: mixed physical
rollout groups use binary exact-GRPO trajectory credit, while homogeneous
groups use only RL-ZVP token credit. Intermediate coefficients convexly retain
the existing shaped ARC trajectory objective and add the corresponding
RL-ZVP/exact-GRPO fraction. Entropy is frozen from behavior rollouts and the
response maximum spans every valid selected token action across the retained
denoising boundaries. Padded 30x30 canvas cells are excluded from both the
maximum and token loss. Homogeneous groups receive no unsupported
position-action credit because the paper defines token, not unmask-order,
shaping.

The utility rejects nonbinary rewards, invalid masks, nonfinite entropy, and
incorrect response maxima. Mathematical tests cover all-fail, all-pass, mixed,
padding, scale, and fail-closed cases; replay integration proves a nonzero
finite gradient for an exact all-fail group whose scalar exact-GRPO advantage
is zero. The complete focused DRM-RL suite passes `357` tests. This is an
implementation result, not an accuracy result.

The matched runner is
`scripts/run_gh200_w2048_conjoint_rl_zvp_transfer.sh`. It waits for the
ordinary-versus-annealed-conjoint generalized-GRPO factorial, reuses those two
scalar arms as controls, and adds matched 125-step AdamW `1e-6` pure RL-ZVP
continuations to both query-label-free TTT sources at `alpha=0.1` and
`alpha=1.0`. The former is the paper's reference setting. The latter is a
prespecified DRM-scale adaptation because the 13-class token entropy is
bounded by `log(13)`; the paper reports that alpha is sensitive, so neither
setting is silently called universally optimal. All four arms receive the
full ARC-1.5 hard100 plus ARC-AGI-2 full120 AIRV-32 evaluation. For each alpha,
any improvement in combined or ARC-2 pass@2 on either source triggers matched
AIRV-128 evaluation of scalar and RL-ZVP on both sources. This is an explicitly
query-label-informed screening gate, not an untouched confirmation estimate.
The isolated remote checkout passes `11/11` focused tests. Its validated
two-alpha launcher has SHA-256
`bb3a2c1de5de5bdf8fbc9fb30903ffc80c6e1e870d33fce957b5af8a7ad361b9`,
and persistent session `drm_w2048_conjoint_rl_zvp_transfer_20260810` is waiting
behind the factorial without owning the GPU.

[GEPO](https://arxiv.org/abs/2607.16850) was audited concurrently. It estimates
per-prompt group entropy from sampled sequence negative log likelihood,
attenuates positive advantages for low-entropy groups, and attenuates negative
advantages for high-entropy groups using EMA-smoothed batch thresholds. That
addresses imbalance among already-active mixed groups, not exact zero-variance
collapse. It is therefore deferred until the factorial telemetry shows whether
mixed-group entropy heterogeneity, rather than homogeneous-group starvation,
is the next binding problem.

That decision is now measurable without another rollout or optimizer arm.
Every future trainer update records a GEPO diagnostic from the sampled-token
log probabilities already cached at all 16 DRM boundaries. For each physical
prompt group it averages sampled-token negative log likelihood over boundaries
and group members, then reports the cross-group mean, standard deviation,
range, coefficient of variation, the paper's current-batch low/high thresholds
(`beta_low=0.2`, `beta_high=0.3`), and the fraction of absolute advantage mass
that Equation 7 would attenuate. Separate fields restrict the calculation to
exact-mixed groups, distinguishing GEPO's intended active-group imbalance from
the homogeneous starvation targeted by RL-ZVP. This is a fixed-boundary
token-NLL proxy: it deliberately excludes the separate Plackett--Luce
remasking action and does not claim to be the paper's autoregressive sequence
entropy.

The telemetry changes no reward, advantage, gradient, checkpoint, sampling,
or selection rule. Constant-entropy groups yield exactly zero eligible mass.
The focused suite passed `363` tests before the subsequent default-off Lp-Reg
extension. The isolated RL-ZVP checkout passes the focused RL-ZVP selection;
its pinned remote trainer and model SHA-256 values are
`ab75b0366050450cf12d82659eb07588b19576df5fa343dbca56d1e27a42d41d`
and `4a2c74a3d3b0e361b5ebe5bdf25f154aa97a8dad0ee693efea7a7e34bd9265b4`.
The ZVP launcher asserts `lp_reg_coef=0`, so the added utility cannot change
that queued objective.
GEPO remains deferred: promote it only if the persisted mixed-group entropy
spread and eligible absolute-advantage fraction are both substantial.

### Lp-Reg protects plausible tail actions without broad entropy inflation

[Lp-Reg](https://aclanthology.org/2026.findings-acl.1209/) addresses a
different failure mode: negative-advantage updates can extinguish useful
low-probability actions, while a generic entropy bonus also amplifies noise.
The implementation first computes the bottom-one-percent threshold across
**all selected actions in the replay batch**, then intersects that tail with
negative-advantage DRM trajectories. This ordering matches the paper's
batch-percentile set `delta_B_rho`; computing the percentile only within
negative trajectories would protect a wider, different set. For eligible
actions, it builds a stopped current-policy proxy by
removing vocabulary entries below `0.02 * max_probability`, renormalizing the
remaining legal ARC colors, and applying the paper's forward
`KL(proxy || policy)` only when the sampled action remains in that proxy.
Invalid MASK actions never enter the distribution.  The KL is normalized over
all selected actions rather than only the rare active subset, matching the
paper's token-mean scale.  Coefficient, percentile, and min-p ratio default to
zero/off, `0.01`, and `0.02`; nonfinite settings and replay other than
one-epoch on-policy REINFORCE fail closed.

The matched launcher is `scripts/run_gh200_w2048_lp_reg_rl.sh`.  It compares
ordinary generalized GRPO with the identical run plus coefficient-one Lp-Reg:
125 AdamW updates at `1e-6`, prompt batch eight, group four, two complete
online augmentation views, four retained denoising boundaries, SFT coefficient
`0.25`, and entropy coefficient `0.001`.  Both start from the completed
step-1.6M source after exactly 100,000 dynamic-online TTT examples.  The source
was chosen using its globally greatest saved AIRV-32 oracle coverage
(`48/272`), so this is explicitly a **label-informed mechanistic follow-up**,
not a deployable selection rule or an unbiased source comparison.  Selection
was fixed before either matched RL arm, which still permits a within-source
objective comparison but limits external claims.

Both arms receive the full ARC-1.5 hard100 plus ARC-AGI-2 evaluation at
AIRV-32.  Any positive treatment delta in combined/ARC-2 pass@2, pass@32, or
oracle coverage gates a matched AIRV-128 confirmation.  AIRV-128 saves raw
label-free views and deterministically replays 8/16/32/64/128 prefixes rather
than rerunning smaller budgets.  The complete selected
DRM-RL/model/launcher suite passes `368` tests locally and in the isolated
remote checkout; the frozen evaluator backport passes
12 compatibility/replay tests and has SHA-256
`6133df443dbe1954697e880985f1a45e1b98ac7d425d09a51bd75d86f7163c66`.
Persistent session `drm_w2048_source_high_oracle_lp_reg_rl_20260810` is alive
and waits behind the RL-ZVP terminal marker, so it cannot race the active full
evaluation or established RL queue.  No Lp-Reg accuracy result exists yet.
An equation-level audit before launch corrected the original implementation's
negative-only percentile calculation to the global selected-action percentile
used by Equations 6--7. It also made both threshold inequalities strict, as
specified by the proxy and active-set definitions. A regression test proves
that globally rare positive actions can set the threshold without incorrectly
activating a merely low-ranked negative action. The corrected focused suite
passes `21` tests locally and in both isolated Lp-Reg/TACO remote checkouts,
whose model and
test SHA-256 values are
`1de6212d8292517fabc6e04c86b98dd9b12471207dd2b1749202907bc9a8ab2e`
and `14d177a35712e939d1c1aeb60c12bbe280ed82940ff1cfee041e828043253c10`.

### TACO is a telemetry-gated complementary positive-tail objective

[TACO](https://arxiv.org/abs/2607.07976) identifies the opposite sign of tail
credit failure.  Lp-Reg prevents a plausible rare action from being eliminated
by a **negative** trajectory advantage; TACO prevents an implausible rare
action from receiving the full broadcast **positive** advantage merely because
the completed trajectory succeeds.  For sampled-action probability `p` and
local legal-vocabulary entropy `H`, its risk is
`r = -log(p) - H + log(alpha)`.  Only positive-risk actions on
positive-advantage trajectories are attenuated, by
`1 - lambda * (1 - exp(-r))`; the paper defaults to `alpha=0.01` and
`lambda=0.9`.

This is especially worth diagnosing rather than assuming for DRM.  The legal
output vocabulary contains only ARC colors rather than tens of thousands of
language tokens, so the unreliable probability tail may be much smaller; on
the other hand, wrong color samples at low-entropy cells are a very direct
analogue of the paper's locally implausible tokens.  The first-stage diagnostic is
telemetry-only on both matched Lp-Reg arms through
`--taco-diagnostics`.  It records positive-advantage risky-action fraction,
positive absolute-advantage mass affected, mean/min proposed weight, and
sampled-probability and entropy summaries.  Padding, MASK, and unselected
actions remain excluded.  The stopped diagnostic executes under
`torch.no_grad()` and its values are never added to loss, advantage, or
sampling.  `scripts/summarize_advantage_collapse.py` persists a 25-update gate
beside each checkpoint; the current experiment cannot be changed by it.
The top-level Lp-Reg `summary.json` copies each arm's gate status, observed
step count, and criteria and emits one explicit
`taco_factorial_gate_passed` decision.

Do not execute a TACO optimizer arm unless at least one percent of selected
positive-advantage actions is risky **and** at least one percent of positive
absolute-advantage mass would be attenuated across 25 or more updates.  A
passing gate licenses a matched `scalar / Lp-Reg / TACO / Lp-Reg+TACO`
factorial from one fixed source and seed.  A failing gate means the method's
large-vocabulary motivation does not transfer to DRM and no GPU arm is owed.

The licensed objective is implemented behind an opt-in coefficient.  It
reconstructs the paper's detached risk weight from the current legal-token
policy and applies it only to selected token actions with positive trajectory
advantage; negative advantages and the separately sampled Plackett--Luce
position action are unchanged.  It is restricted to one-epoch on-policy
boundary-mean REINFORCE so the matched arm cannot silently change replay or
normalization.  `scripts/run_gh200_w2048_taco_factorial_rl.sh` waits for the
persisted Lp-Reg gate and either writes a zero-update `not_promoted` terminal
result or trains only the two missing cells, TACO and Lp-Reg+TACO.  Scalar and
Lp-Reg checkpoints are reused rather than retrained.  All four cells receive
full ARC-1.5 hard100 plus ARC-2 full120 AIRV-32; a preregistered positive exact
or oracle delta triggers AIRV-128 with raw-view prefix replay and a separate
`airv128_summary.json`.

An equation-and-reference-code audit against paper Equations 2--4 and upstream
commit `7a2f458e8ebfc3e9222a8e74429319db0dd69711` found the DRM objective faithful:
sampled surprisal and legal-policy entropy are detached, positive-risk weights
use the exact exponential formula, only positive advantages are calibrated,
and negative advantages retain full magnitude. The DRM-only position action
is deliberately outside TACO because it has no autoregressive-token analogue.
The gradient regression now checks the exact closed-form attenuation rather
than only a broad range.

The complete local objective/launcher/serialization slice passes `369` tests;
the isolated GH200 TACO checkout passes the corresponding `367`, and the
updated early-step waiter passes `2/2`.  Persistent session
`drm_w2048_source_high_oracle_taco_factorial_rl_20260810` waits behind Lp-Reg,
and early-step credit now waits behind its terminal marker.  This is an
implemented conditional experiment, not an accuracy result.

### FEST suggests an adaptive demonstration anchor, not a linear SFT decay

[FEST](https://arxiv.org/abs/2605.15012) is relevant to DRM's fixed `0.25`
SFT anchor, but the direct lesson is more specific than simply annealing that
coefficient.  The paper separates a small expert-trace set from a larger
answer-only RL set and pairs each expert response with an online policy
rollout.  Its semi-online DPO gradient supplies both positive supervised
credit and negative on-policy credit, multiplied by an implicit weight
`beta * sigmoid(-z)` that decays as the policy/reference preference margin
grows.  Ablations report that fixed SFT+RL, supervised-only decay, or
negative-only online credit each underperform the complete combination.

ARC makes this unusually testable because every official support output is an
exact expert demonstration, but it also makes a naive transplant confounded:
using the same 758 labels simultaneously as reward targets and as the expert
set would not reproduce FEST's scarce-demonstration setting.  A valid matched
pilot should therefore freeze a pair-level split before training: 128 support
pairs as `D_E` and the remaining 630 as `D_I`.  Both arms receive identical
RL rollouts from `D_I` and identical optimizer/data budgets.  The control adds
constant supervised loss on `D_E`; the treatment replaces only that term with
a frozen-reference expert-versus-online preference loss.  Paper-inspired
solvability coefficients `{0.1, 0.01, 0.01}` distinguish all-fail, incorrect
members of mixed groups, and correct rollouts.  Because DRM trajectory
likelihood is not autoregressive sequence likelihood, this would be a
FEST-inspired boundary-action experiment unless a full diffusion ELBO ratio
is used.

Do not add this to the current GPU frontier yet.  First use the existing
scalar/Lp-Reg/TACO training logs to measure late-stage SFT gradient share,
support exact saturation, and the frozen-reference target-versus-rollout
margin.  Promote the matched pilot only if fixed SFT remains a material late
gradient after support performance saturates, which is the overfitting regime
FEST is designed to address.  This is a documented future direction, not an
implemented arm or result.

### Generate the maximum AIRV budget once and replay smaller prefixes

An AIRV ladder over one checkpoint, remasking policy, and seed does not require
separate model inference at every view budget. The maximum-budget evaluator
should save one label-free record per generated view: canonical task and query
input hashes, augmentation identifier, puzzle identifier, prediction hash, and
generator score. Smaller AIRV budgets are then deterministic per-query prefixes
ordered by puzzle identifier. Under the dataset builder's existing convention,
`AIRV-N` means the identity record plus up to `N` augmented records. Vote counts,
mean generator scores, rankings, and task-macro pass metrics can all be
reconstructed without another model forward.

Do not treat independently built `aug32` and `aug128` datasets as literal
prefixes of each other. Both begin from the same seed, but generating 128
augmentations for an early task consumes more random draws before later tasks
are reached. Prefix replay must therefore operate inside the one saved
maximum-budget run. A staged multi-arm gate remains useful: evaluate every arm
at AIRV-32, then pay for AIRV-128 only on the matched control and treatments
that pass the preregistered gate. Once an arm is evaluated at 128, however, do
not rerun it separately at 8/16/32/64.

`scripts/replay_arc_airv_prefixes.py` implements this replay for ordinary
vote-first ranking. It fails closed on query-coverage mismatch, ranked or
label-bearing raw records, non-vote ranking, truncated candidate diagnostics,
or disagreement between the all-view replay and the evaluator's authoritative
full-budget ranking. Four focused tests cover multi-query task-macro averaging,
identifier rather than serialization order, score tie-breaking, invalid
artifacts, and full-ranking disagreement. The conjoint full-suite and RL-ZVP
launchers now save raw views at AIRV-128 and emit 8/16/32/64/128 summaries with
zero extra inference. Every replay row retains the canonical
`pass@1/2/5/10/32` depths and adds its own maximum budget (for example,
`pass@64` or `pass@128`), so the AIRV-64/128 confirmations remain directly
comparable with the existing full tables. The raw-view option also forces the
evaluator to retain the complete all-view candidate ranking—including a
possible 129th distinct identity-plus-128-augmentation candidate—before the
full-replay equality check. The live conjoint confirmation additionally skips the
fixed-denoising arm that failed its AIRV-32 gate; it retains the matched control,
clean/no-aux treatment, and annealed treatment.

The frozen full-suite evaluation checkout initially failed the launcher's
raw-view capability probe even though the newer replay utility was present.
No partial AIRV-128 metrics were accepted. A minimal evaluator-only backport
now records label-free per-view provenance, the query input hash, the complete
candidate ranking, and `candidate_ranking="votes"` without importing any of
the checkout's unrelated newer evaluator features. Its isolated tests pass
`9/9`; evaluator SHA-256 is
`6133df443dbe1954697e880985f1a45e1b98ac7d425d09a51bd75d86f7163c66`
and replay SHA-256 is
`c8f5667c44c15a8af46450342d063a1298f7019daaae8fa64c1ef114ffb29fa8`.
The launcher audit now hashes both files and fails unless the evaluator
signature exposes `save_view_diagnostics`. The accepted restart logs
`raw view diagnostics supported=true`, includes
`+evaluators.0.save_view_diagnostics=true` in the live process, and is wrapped
by a watchdog; the interrupted pre-patch batches produced no score artifact.

### Step-GRPO should first be treated as an adaptive-compute eligibility test

[Step-GRPO](https://aclanthology.org/2026.acl-long.990/) dynamically truncates
an answer rollout after a confidence gate and rewards correct rollouts for
using fewer reasoning steps than the mean among correct members of their
group. The direct DRM analogue is not the historical `q_halt` behavior. In
diffusion mode `models/recursive_reasoning/rm.py` explicitly marks every model
call halted for metric accounting and the evaluator still executes the entire
16-step denoising schedule. `q_halt` is therefore currently a correctness
prediction head, not a stop/continue policy action.

The first valid experiment is consequently a zero-update support diagnostic,
not an immediate RL run. Evaluation trajectory collection now records, at
every denoising boundary:

- the deployed grid;
- the historical sigmoid `q_halt` correctness score; and
- the Step-GRPO-style answer confidence, implemented as the geometric mean
  probability of selected tokens over the model's own emitted ARC-color cells.

Neither target token values nor target shape enter either confidence score.
Support labels are used only after generation to measure exact/cell outcomes.
`scripts/diagnose_step_grpo_halting.py` compares fixed thresholds
`0.50/0.70/0.80/0.90/0.95` from a minimum step of four against the complete
16-step endpoint. It reports per-boundary exact AUC, terminal AUC, early-exit
frequency, exact gains and losses, cell accuracy, mean calls, oracle first
exact and first stably exact calls, and the frequency with which a correct
intermediate grid is subsequently destroyed.

The calibration gate now uses the macro mean of true **within-boundary** exact
AUCs. A pooled task-by-time AUC is retained only as telemetry because diffusion
time is a confounder: confidence and exactness can both increase over steps
even when confidence cannot distinguish correct from incorrect grids at any
fixed boundary. A regression constructs exactly that failure case and proves
that the pooled AUC can exceed `0.60` while boundary-macro AUC remains `0.50`
and the arm is rejected.

The promotion rule is deliberately causal: at least one fixed threshold must
retain `>=99%` of the full-horizon exact rate, save `>=10%` of model calls, and
have stepwise exact AUC `>=0.60`. Only a passing support-only gate licenses an
explicit Bernoulli stop/continue policy and matched Step-GRPO training arm. A
failure means the existing head or confidence is not safe enough for adaptive
exit; it does not license threshold tuning on ARC query labels.

The executable is
`scripts/run_gh200_w2048_step_grpo_halting_diagnostic.sh`. It uses the 758
official ARC-1.5 hard100 plus ARC-2 full120 support pairs, the annealed-conjoint
post-TTT checkpoint selected without query labels, four batches of 192, zero
optimizer updates, and no ARC query evaluator. Its dedicated remote checkout
contains only the two trajectory-confidence additions relative to the
factorial checkout; seven local and seven remote focused tests pass. Persistent
session `drm_w2048_step_grpo_halting_diagnostic_20260810` waits behind the
joined `TOKEN_EXACT_SMALL_CONFLICT_COMPLETE` terminal marker and additionally
requires an idle GPU, so it cannot race the current full-suite evaluation or
the established RL queue. No Step-GRPO diagnostic or accuracy result exists
yet.
The waiting session was restarted after the calibration correction, before it
had acquired the GPU or produced a trajectory, so the eventual gate cannot use
the earlier pooled-AUC implementation.

### Reward-conditioned exploration is conditional on measured strict-group collapse

[RC-GRPO](https://arxiv.org/abs/2602.03025) addresses the same all-zero-group
failure now expected from strict ARC exact reward, but by changing exploration
rather than inventing denser correctness labels. It first trains a policy to
condition on discrete requested reward levels, then deliberately mixes those
level tokens inside each rollout group so the group contains behaviorally
different candidates and is less likely to have zero reward variance.

A faithful DRM adaptation would add one small learned reward-goal embedding
with values `{low, high}` to the recurrent conditioning path. Support-only
pretraining would label sampled trajectories by the strict verifier (or by
prespecified cell/validity quantiles if strict positives are absent). During RL,
half of each group would request low and half high reward; inference would
always request high. The matched control must contain the same added parameters
and optimizer budget but use one constant goal, otherwise any gain is confounded
with extra capacity. Query labels remain excluded from both conditioning and
selection.

Do not queue this architecture change yet. Promote a width-2048 smoke only if
the matched strict replication records at least `95%` all-wrong exact groups
and the padding-safe cell/validity dOPSD arm fails to supply useful rank
promotion. If promoted, the first gate is whether stratified goals increase
strict mixed-group fraction without reducing reward diversity to a trivial
shape/validity split. This is complementary to the path critic: RC-GRPO seeks
better exploratory rollouts, whereas the critic redistributes credit after a
rollout already exists.

### Preserve plausible low-probability ARC actions with Lp-Reg

[Huang et al. (Findings ACL 2026)](https://aclanthology.org/2026.findings-acl.1209/)
argue that indiscriminate entropy maximization can amplify noise while RLVR
still suppresses useful low-probability actions. Their Lp-Reg method builds a
stopped proxy by removing extremely low-probability tokens with a min-p rule,
renormalizing the remaining distribution, and applying selective forward KL
only to plausible actions in the low-probability negative-advantage tail.

This maps naturally to the 12 legal actions of DRM's 13-token categorical cell
head after excluding MASK. The new
`low_probability_regularization_loss` uses the current legal-token policy as
the stopped proxy, filters tokens below `0.02 * max_probability`, selects the
bottom `1%` of sampled actions from negative-advantage trajectories, and adds
`KL(proxy || policy)` only where the sampled action survives the filter. The
loss is normalized over every selected token action, so the rare active tail
is not rescaled into a dominant objective. Telemetry records proxy support and
removed mass, negative/tail/active fractions, filtered-noise fraction, tail
threshold, and active KL. The ordinary trainer path remains unchanged when
the coefficient is zero.

The matched experiment uses the post-TTT step-1.6M source checkpoint because
it has the greatest observed AIRV-32 oracle coverage (`48/272`) among the five
completed conjoint-study arms. This is a **label-informed global diagnostic**
choice fixed before both RL arms; it is useful for asking whether RL can move
deeply covered answers upward, but it is neither deployable nor an unbiased
checkpoint-selection comparison. Both arms use 125 AdamW steps at `1e-6`,
prompt batch 8, group size 4, two dynamic complete augmentation views, four
replay boundaries, SFT coefficient `0.25`, and entropy coefficient `0.001`.
The treatment alone adds Lp-Reg coefficient `1.0`.

Both arms receive AIRV-32 over ARC-1.5 hard100 plus ARC-2 full120. Any positive
delta in combined pass@2/pass@32, ARC-2 pass@2/pass@32, or oracle coverage
licenses matched AIRV-128. An AIRV-128 run persists label-free raw views and
replays deterministic 8/16/32/64/128 prefixes with no additional model
forward. The persistent remote session
`drm_w2048_source_high_oracle_lp_reg_rl_20260810` waits behind RL-ZVP;
the conditional TACO factorial waits behind Lp-Reg, and early-step credit waits
behind TACO's terminal marker, preventing these jobs from acquiring the GH200
simultaneously. The complete local model/trainer/launcher slice passes `369`
tests, the isolated remote TACO checkout passes its corresponding `367`, and
the remote early-step serialization pair passes `2/2`. No Lp-Reg or TACO
accuracy result exists yet.

### Independent static-Holder replication before mechanism expansion

Static HolderPO `p=+2` currently has the strongest completed single-checkpoint
full-suite result: AIRV-128 combined pass@1/2/5/10/128 of
`18.8636/20.1515/21.9697/23.1061/24.9242%`. The completed geometric `p=0`
AIRV-128 control scores `17.0455/19.6970/20.8333/21.7424/24.9242%`, showing
that static positive power adds only `+0.4545` point at pass@2 and no oracle
coverage. It uses the original policy seed and therefore cannot establish
training-seed reproducibility.

`scripts/run_gh200_w2048_holderpo_static_replication.sh` fixes the treatment
before observing a second-seed result.  It changes training seed
`820081 -> 820181` while keeping the source, full 758-support-row cohort,
dynamic online views, 50 rollout batches, four policy epochs, static `p=+2`,
AdamW `1e-6`, SFT and entropy anchors, rollout temperatures, and evaluation
seed fixed.  Both AIRV-32 and AIRV-128 are mandatory; no accuracy gate chooses
whether the replication advances.  The comparison records exact-cutoff and
oracle deltas plus reward/gradient activity so a null result cannot be
misclassified as a failed update.  It additionally emits paired task-cluster
bootstrap intervals and task-level sign-flip tests with 100,000 samples at
each inference budget.

This replication now runs before two-stage Holder and PMPO.  Promotion of a
static-positive Holder family should require directionally positive or at
least non-inferior pass@2 across the two seeds; failure to reproduce should
shift priority toward geometric/two-stage aggregation and away from further
positive-power tuning.  Local focused checks pass `31`, the Holder core subset
passes `5`, and the isolated GH200 checkout passes `25` selected tests.  This
protocol is now complete; the result below replaces its former queued status.

The two-stage handoff now performs an additional fail-closed terminal audit
before waiting for CUDA. It SHA-verifies the source, requires the activity and
TTT-lineage audits, binds all four AIRV-32/128 metric files to their exact
original or replication checkpoints, verifies identical 220-task/272-query
coverage, checks the summary and both 100,000-sample paired reports, and writes
`HOLDER_STATIC_REPLICATION_VALIDATED` only on success. Three audit fixture
tests plus two isolated launcher checks pass; the waiter was restarted from
that copy. Thus a merely present terminal marker cannot release the GPU.

Formal replication training completed with 50 rollout batches, 200 optimizer
updates, 26 changed policy tensors, finite gradients, `0.03469` batches/s, and
77.87 GiB peak reserved trainer memory. The label-free comparison validates the exact
50-batch/200-update schedule and records reward, exact/cell accuracy, collapse,
Holder ESS/entropy, ratio spread, gradient, SFT, throughput, and memory deltas
without opening either evaluation label set. It passes: replication versus
original mean reward is `1.2301 vs 1.2805`, cell accuracy `0.8262 vs 0.8414`,
decoded exact `0.0925 vs 0.1103`, active groups `0.9900 vs 0.9875`, and Holder
ESS `0.8884 vs 0.8909`. Thus the second seed is fully active but sees a harder
support trajectory. AIRV-32 is active, and these label-free differences are
not treated as an accuracy result. Two focused tests pass; report SHA-256 is
`be86dd900722885ca85793e00ae0e443e76c1b6c2540ce4cd6becf792c5513a5`.

Persistent CPU-only session `drm_w2048_holder_two_seed_ensemble_20260811`
waits for the full replication terminal, then hash-verifies and materializes a
label-blind equal-source-vote top-two ensemble from the two AIRV-128 pools.
The materializer now uses a strict two-pass contract: it fixes rankings for
all 272 queries before reading any correctness field, then opens labels only
for post-hoc metrics. This replaces an earlier overstrong provenance string
and is enforced by a cross-query timing regression test. The report includes full
220-task/272-query metrics and paired 100,000-sample comparisons against each
seed. The combined ensemble/prefix slice passes `20/20` locally and in the
isolated checkout; both CPU waiters were restarted from that verified copy.
Tests cover the launcher and
materializer; no GPU work or winner selection is added.

Persistent CPU-only session `drm_w2048_holder_prefix_consistency_20260811`
also waits for both budgets. It replays AIRV-32 from the saved AIRV-128 raw
view prefix and validates the full AIRV-128 ranking. A direct dataset audit
found that the historical standalone AIRV-32 suite is not nested in AIRV-128:
only `1/220` augmented task-group prefixes match, although all canonical views
do. The revised audit therefore reports standalone AIRV-32 as an independent
stochastic evaluation and emits the AIRV-128-derived AIRV-32 row as the clean
nested-budget measurement. It uses zero additional model forwards. Future
AIRV suites use stable per-task RNG; the complete versioned 8/16/32/64/128
ladder passes exact prefix checks for all `220/220` groups at every budget.

The independent seed does **not** reproduce the original static-Holder early-
rank result. At AIRV-128, original seed `820081` versus replication seed
`820181` scores combined pass@1/2/5/10/128 of
`18.8636/20.1515/21.9697/23.1061/24.9242%` versus
`16.8182/18.5606/21.5152/22.4242/24.0152%`. The paired task-cluster bootstrap
for replication minus original is `-2.0455` points at pass@1 (95% interval
`[-3.8636,-0.4545]`, sign-flip `p=0.0312`) and `-1.5909` points at pass@2
(95% interval `[-3.4091,-0.2273]`; sign-flip `p=0.1255`). Deeper pass@128 is
`-0.9091` point with an interval spanning zero. ARC-1.5 pass@128 is identical
at `40%`; most early-rank instability is concentrated in ARC-2.

This is training-seed sensitivity, not evidence that the second seed is a
negative treatment: both seeds used the same fixed evaluation seed, and the
activity audit proves 200 real optimizer updates. It does mean static `p=+2`
is not a robust family winner and should not motivate another positive-power
sweep. The label-blind equal-source-vote ensemble recovers the original
pass@1 (`18.8636%`) but reaches only `19.2424%` pass@2, below the original
seed's `20.1515%`; it is therefore diversity evidence, not an accuracy win.
The two-stage Holder run remains useful as a prespecified schedule test and
started only after the terminal provenance audit passed.

The independent static replication alone does not identify whether the
`p=+2` *treatment effect* is seed-stable, because seed `820181` did not have a
matched geometric `p=0` control. That missing cell is now implemented in
`scripts/run_gh200_w2048_holderpo_geometric_replication.sh`. It reuses the
same source, training seed `820181`, 50 rollout batches, four policy epochs,
dynamic online complete augmentations, optimizer, temperatures, and fixed
AIRV-32/128 evaluation seed as the static replication; only Holder power is
changed to zero. The launcher is serialized after the active two-stage run,
and PMPO now waits for its terminal marker.

The terminal report forms the complete 2x2 table `(p=0,p=2) x
(seed820081,seed820181)`, reports within-seed static-minus-geometric effects
and their difference-in-differences, and runs 100,000-sample paired task
comparisons for the new seed. Both inference budgets are mandatory, so query
labels do not gate confirmation. The AIRV-128 raw trace is additionally
replayed at AIRV-32 for a corrected nested budget row with zero model forwards;
the historical standalone AIRV-32 remains the matched within-budget result.
Exact checkpoint provenance, finite split
metrics, and 220-task/272-query coverage fail closed. The evaluated model is
retained; only post-training recovery and smoke model files are removed after
the factorial audit. The generic replication launcher was parameterized
without changing its static defaults. The final analysis is implemented as the
standalone `scripts/analyze_holder_seed_factorial.py`, with synthetic four-cell
tests that check the numerical treatment effects and interaction and reject
learning-rate drift or a 271-query artifact. Its combined launcher/analyzer/
prefix slice passes `17/17` locally and in the isolated geometric checkout;
the retargeted PMPO checkout passes `16/16`. The waiting wrapper was restarted
with this tested version before its training began. This is queued causal-
control work, not an accuracy result.

The two-stage Holder training phase and full-suite AIRV-32 evaluation are now
complete. The audit proves 50 metric records, 200 optimizer
updates, 26 changed non-frozen tensors, finite gradients (mean `2.0811`, max
`10.5853`), and nonzero Holder ratio activity. The first 25 `p=+2` discovery
batches average reward/exact/cell `1.3016/0.1313/0.8304`; the final 25 `p=0`
consolidation batches average `1.2566/0.0906/0.8470`. Consolidation raises mean
cell accuracy while reducing mean gradient norm (`2.7466 -> 1.4156`) and token
clipping (`0.7152 -> 0.6571`), but prompts differ by step, so these are
label-free trajectory diagnostics rather than a causal accuracy comparison.
On all 220 tasks and 272 queries, the two-stage arm scores combined
pass@1/2/5/10/32 of `16.0606/17.4242/19.0152/20.1515/20.6061%`. Geometric
scores `17.4242/18.3333/18.5606/19.6970/20.3788%`, while static scores
`15.8333/17.8788/20.3788/20.8333/21.2879%`. The schedule therefore loses
`0.9091` point at pass@2 versus geometric and gains only `0.2273` at pass@32;
its 48-query oracle ties geometric. It fails the preregistered promotion gate,
so AIRV-128 is skipped. The matched seed-820181 geometric control immediately
acquired the GPU, passed lineage/tests and a real CUDA smoke, and entered its
50-batch formal training run.

### MOSC rollout-context integration status

The May 2026 study [Beyond Execution: Static-Analysis Rewards and
Hint-Conditioned Diffusion RL](https://arxiv.org/abs/2605.17174) provides an
independent motivation for this design.  It finds that dense structural
rewards outperform sparse execution rewards in low-success regimes and that
moderate, structure-aware ground-truth hints help harder diffusion tasks,
while excessive hinting can weaken learning.  MOSC is the ARC analogue: its
`0.5 * region_exact + 0.5 * region_cell` verifier supplies dense partial
credit, coherent cell/patch/row/column regions replace AST spans, and the
five-stage curriculum anneals from strongly hinted local reconstruction to a
25-update answer-free full-output tail.  Consequently, a new fixed 50%-hint
arm would be less informative than first running the already matched
revealed/mixed/zero-context factorial; that factorial directly tests whether
the scaffold transfers to the inference-time no-hint policy.

The support-only MOSC primitive now has a production-layout context builder.
After dynamic complete augmentation it separates color actions `2..11`, EOS
shape actions `1`, and ignored padding `-100`; samples one seeded hidden
region per prompt/view; and repeats that exact region and revealed context
across the complete candidate group. Partial stages reveal EOS while hiding
only the selected content subproblem. The final `full` stage reveals nothing
and hides both content and EOS, matching deployed inference geometry.

The deterministic five-stage schedule is `cell -> patch -> row -> column ->
full`, with the final update forced to `full` even in a one-update smoke. The
focused MOSC/credit slice passes `28/28`. Boundary replay is now wired to use
the hidden-region mask: it applies the region exact/cell advantage only to
selected hidden token actions, excludes revealed/padded actions from both loss
and normalization, and requires zero position-policy credit. The integrated
broad RL regression slice passes `502/502`. Do not queue formal MOSC training
until an actual CUDA smoke and throughput/memory comparison against
whole-output GRPO pass. The preflight launcher now supplies the
backward-action-matched control: it uses the same sampled hidden regions and
region rewards but disables revealed context, then verifies all five stage IDs,
finite gradients, throughput, and peak memory. It is executable but is not
inserted ahead of the independent Holder replication.

[AG-GRPO](https://aclanthology.org/2026.acl-long.1724/) suggests a more direct
transfer arm than training the revealed and zero-reveal policies separately.
The implemented `--mosc-mixed-context` mode puts half answer-free and half
answer-guided candidates in the same even-sized group. They share the exact
hidden region and verifier; only the complement hints differ. Shared
group-relative normalization can therefore transfer advantage from easier
guided reconstructions to the zero-reveal candidates used at inference.
Unlike the text method, ARC has no reasoning suffix to regenerate, so the held
region itself is the re-predicted answer and the revealed complement is never
scored. The three-arm CUDA smoke now compares all-revealed, mixed, and
all-zero-reveal modes before any formal accuracy run. The integrated regression
slice passes `507/507` locally and in the isolated GH200 checkout.  The smoke
is now persistently serialized behind
`CONTINUOUS_TIME_FULLSUITE_TERMINAL` in session
`drm_w2048_mosc_after_continuous_20260811`.  This placement preserves the
independent Holder replication and every already queued mechanistic control;
formal MOSC updates cannot start until the smoke proves finite active credit
and acceptable GH200 throughput/memory.

The formal launcher `scripts/run_gh200_w2048_mosc_fullsuite.sh` is
conditionally queued in persistent session
`drm_w2048_mosc_formal_after_smoke_20260811`. It cannot leave its wait loop
until the smoke writes `MOSC_CUDA_SMOKE_COMPLETE`, after which it revalidates
the smoke summary before any formal update. It then performs
an objective-matched prompt-batch `2/4/8` screen under an 86-GiB peak-reserved
cap, then trains revealed, mixed AF/AG, and zero-reveal arms for 125
single-epoch updates from the same SHA-bound source and seed. The schedule is
exactly 25 updates each of cell/patch/row/column/full, so every arm ends with a
25-update zero-hint full-output tail. All arms first receive corrected nested
AIRV-16. A context arm must improve pass@1/2/5/16 while remaining within one
point of zero-reveal at pass@2 and pass@16 to advance every arm to AIRV-32;
the original pass@2/pass@32 improvement gate then advances every arm to
AIRV-128. This preserves the causal factorial while avoiding winner-only
confirmation and spending half as much inference on a clearly futile screen.
Activity audits require changed
policy tensors, finite gradients, nonempty active groups, and exact stage
counts. Local regression coverage is now `513/513`, with six new
launcher/static checks also passing in the isolated GH200 checkout. The
conditional queue does not authorize bypassing the CUDA-smoke gate. Formal
AIRV-16/32/128 now uses the corrected per-task-RNG nested datasets and verifies
their manifest and `220/220` prefix contracts before training is marked
preflight-complete. The revised launcher passes its exact `45/45` preflight
slice in the isolated checkout (plus the `33/33` launcher/curriculum hardening
slice), and the persistent waiter was restarted from that copy.

### AIRV screening budget policy

Nested replay of six completed full-suite checkpoints shows that AIRV-8 is
adequate for broad futility triage but not winner selection. Its rank
correlation with AIRV-128 is `0.794/0.771/0.714` for pass@1/2/5, versus
`0.955/0.943/0.829` for AIRV-16. Most importantly, AIRV-8 reverses static and
geometric Holder at pass@2 even though it retains them as the top-two set.
Across all 15 pairwise arm comparisons, AIRV-8 reverses three pass@2 orders;
AIRV-16 reverses one, while AIRV-32 reverses none and has one tie. These values
are now reproducible with `scripts/analyze_airv_budget_signal.py`; the complete
artifact is
`analysis/nested_airv_signal/airv_budget_signal.json` under the original
full-suite Holder run.
Future large factorials may run AIRV-8 on every arm and remove only clearly
Pareto-dominated treatments; any arm near the frontier proceeds to AIRV-16 or
AIRV-32. Three-arm mechanism studies should normally start at AIRV-16 rather
than risk an AIRV-8 false negative. AIRV-128 remains the confirmation budget.

The width-1,280 step-1.6M full-suite TTT sweep is likewise storage bounded.
The authoritative pretraining checkpoint is never removed. Once its terminal
summary and metrics validate, disposable batch/LR-screen checkpoints and TTT
optimizer recovery states are deleted; the selected best-step and final 25k
TTT model endpoints remain. A cleanup marker is written only after both
retained endpoints and the source checkpoint have been revalidated.

### Current full-suite TraFL replication

The original TraFL plan used the obsolete ARC-2 holdout30/TTT-5k lineage and
has no completed result. A replacement full-suite experiment is now queued
after formal MOSC. It directly tests the paper's trajectory-locking claim
against the observed DRM pattern of stronger promotion but weaker oracle
coverage. Matched REINFORCE and TraFL arms share the ordinary +50k source,
seed `820231`, one epoch, 125 updates, AdamW `1e-6`, group four, two dynamic
complete views, decoded reward geometry, SFT `0.25`, and zero position credit.
A real `2/4/8` GH200 TraFL batch screen precedes formal training. Corrected
nested AIRV-16 screens steps 25/125 from both families plus no-RL; AIRV-32 and
AIRV-128 require explicit improvement-plus-noninferiority gates. Twenty-two
focused tests pass locally and remotely. Session
`drm_w2048_trafl_after_mosc_20260811` is waiting on `MOSC_FORMAL_TERMINAL`.

### ERILS external-rollout assessment

[ERILS](https://arxiv.org/abs/2608.01717) mixes four on-policy rollouts with
two higher-reward rollouts from a fixed stronger model.  Its important
stability detail is source-specific reward processing: on-policy rewards are
centered only against other on-policy siblings, while an external rollout
receives its raw verifier reward.  The paper reports collapse when both
sources are instead centered in one mixed group.

That mechanism does not transfer directly to the current ARC output-only DRM.
For exact-verifier training, every successful external completion is exactly
the known support output grid; unlike mathematical chain-of-thought, it
contains no additional correct reasoning trace.  Replaying such completions
through a diffusion surrogate is therefore ordinary clean-target SFT, which
the matched DRM runs already include at coefficient `0.25`.  An ERILS arm
would mainly retune the SFT/RL mixture while adding teacher inference and
source bookkeeping, not introduce new supervision.

Do not displace the queued TraFL, dOPSD, path-critic, or MOSC experiments with
ERILS yet.  Reconsider it only if DRM exposes a meaningful latent denoising
trace from a demonstrably stronger teacher, or if a future ARC model emits an
explicit program/rationale whose successful external trajectory contains
information beyond the final grid.  In that case the causal comparison must
be ERILS versus an external-only SFT control at matched external-rollout use,
with separate source advantages and no joint centering.

### d2 trajectory-likelihood applicability audit

[d2](https://arxiv.org/abs/2509.21474) improves masked-diffusion RL by replacing
an inaccurate marginal-completion proxy with either exact any-order trajectory
likelihood or a compute-controlled StepMerge approximation. DRM can record an
exact likelihood, but its ordinary flat GRPO objective intentionally does not
use that quantity. At every denoising boundary the sampler records all
categorical proposals plus the selected Plackett--Luce remasking prefix. The
existing `latent_action_log_prob` is the exact joint probability of this
augmented action, and summing it across boundary snapshots gives the realized
augmented-trajectory likelihood. By contrast, ordinary flat GRPO uses a
length-normalized retained-token score plus a length-normalized position score;
that is a lower-variance surrogate, not the marginal probability of the final
grid and not the exact augmented path score.

Consequently, adding d2-StepMerge would deliberately approximate information
DRM already has and should not create another GPU arm. The relevant experiment
is the **flat exact augmented-likelihood** control already specified above:
compare the exact latent-action path score with normalized flat GRPO before
attributing a tree-policy result to causal branching. Existing unit tests
manually verify the proposal-plus-prefix probability, null/full-commit edge
cases, and sampler/replay equality. A new explicit multi-boundary reduction and
test now verify that behavior and replay scores sum to the same complete path,
retain zero-score null boundaries, and reject missing axes or nonfinite scores;
the focused likelihood slice passes `6/6`. Only a future memory-saving rollout that discards boundary
states or action ordering would make d2-style subsampling/merging an honest
compute-versus-estimator-accuracy tradeoff.
