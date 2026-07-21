# Mask-Aware Reinforcement Learning for DRM

**Status:** Proposed  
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

At masked, valid positions, sample proposed tokens rather than taking `argmax`:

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

Commit those cells and remask the remaining uncommitted cells. Record the
ordered selected positions and their old-policy log-probabilities.

The final step must commit all remaining valid cells.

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

- [ ] Select and record the exact pretrained checkpoint.
- [ ] Evaluate it with the fixed comparison suite and seeds.
- [ ] Record pass@1/2/5/10/32, oracle pass@K, cell accuracy, dimensions,
  unique candidates, runtime, and memory.
- [ ] Measure the pretrained model's reward variance for groups of six
  stochastic trajectories before performing any updates.

Stop if nearly every rollout group has zero reward variance even with shaped
reward. In that case, first improve sampling or use a short reward-weighted
imitation warm-up.

### Phase 1: Stochastic Rollout Sampler

- [ ] Add categorical cell-value sampling with configurable temperature.
- [ ] Restrict sampling to valid output positions and legal grid tokens.
- [ ] Add Plackett-Luce commit-position sampling without replacement.
- [ ] Preserve the existing deterministic sampler as the default.
- [ ] Record and replay value and position log-probabilities exactly.
- [ ] Add deterministic-seed tests for rollout reproducibility.
- [ ] Add tests that the final step commits all valid positions.
- [ ] Add tests that stored old log-probabilities match immediate
  recomputation before any optimizer update.

### Phase 2: RL Trainer

- [ ] Generate grouped trajectories under `no_grad`.
- [ ] Implement verifier reward components and group-relative advantages.
- [ ] Implement separate value and position importance ratios and clipping.
- [ ] Add reference KL or entropy regularization.
- [ ] Mix in the existing supervised denoising loss.
- [ ] Save optimizer-resumable atomic checkpoints.
- [ ] Log reward variance, exact success rate, KL, entropy, ratio statistics,
  clip fraction, unique final grids, throughput, and peak memory.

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
