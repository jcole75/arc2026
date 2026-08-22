# Future DRM Post-Training Experiments

**Status:** Active exploratory program on the width-2048 step-1.6M checkpoint;
definitive method selection remains deferred until the final global checkpoint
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

- Use ARC-AGI-2 holdout30 plus ARC-1.5 hard20 for routine iterative screens.
  Run the full ARC-AGI-2 120-task and ARC-1.5 100-task suites only for an
  explicitly named historical comparison or final result.
- TTT must draw dynamic online augmentations from complete task groups. For
  each pseudoquery, exclude that exact item from its support context (true
  leave-one-out), share one D4/color frame across the target and peer supports,
  keep each input/output pair's translation aligned, and do not simulate
  additional exposure by replaying a stored augmented dataset for multiple
  epochs.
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

## Experiment 3b: Fixed-State Diffusion Credit (DiSPO)

Before training a separate controller, test
[Diffusion-State Policy Optimization (DiSPO)](https://arxiv.org/abs/2602.06462)
as a credit-assignment add-on to the exact augmented-action policy. At one
late-biased retained denoising state per rollout, draw two complete fills from
the cached behavior-policy logits, center their verifier rewards within that
fixed state, and replay only the cells that were masked in that state. This
does not require another multi-step rollout or another optimizer step.

The first bounded width-2048 screen is attached to the reduced-suite
normalized-versus-exact action experiment. It uses the paper's reported best
recipe: `fixed_state_step_coef=0.5`, two same-state branches, and degree-4
late-biased boundary sampling. The exact augmented-action arm without
fixed-state credit is the control; both receive 100 optimizer steps from the
same selected short-TTT checkpoint and AIRV-8 evaluation on ARC-1.5 hard20 plus
ARC-2 holdout30. Treat this as a screen rather than a definitive method choice.

Useful diagnostics are the fraction of selected states whose branches receive
different rewards, mean actionable-cell count, policy replay ratio, and the
pass@2/pass@8 and cell-accuracy delta from the exact-action control. If branch
reward diversity is nearly zero, increasing the coefficient cannot repair the
missing signal; change the selected-state distribution or reward granularity
instead.

The corrected 100-update screen is now positive but qualified. Exact + DiSPO
reaches `21/23/24.33/24.33%` combined pass@1/2/5/8 versus
`19/21/21/21%` for its 50,136-example TTT source and
`19/21.67/21.67/21.67%` for exact action alone. Covered queries increase from
11 to 14. The gain is mostly ARC-1.5: ARC2 pass@2 remains `1.67%`, although
ARC2 pass@5/8 reaches `3.89%`. Exact replay error is zero and mean fixed-state
log-ratio error is `3.16e-5`, but mean pre-clip gradient norm rises to `4.41`
from exact-only `0.90` (updates share a norm-1 clip). Treat this as evidence
for fixed-state branching credit, not for exact likelihood alone. Before
scaling, repeat from the exposure-normalized <=25.1k TTT source and ablate a
gradient-normalized fixed-state coefficient; do not increase branch count
while estimator variance is already this high.

The older `run_gh200_w2048_dispo_rl.sh` draft is superseded and produced no
metrics. It targeted only ARC-2 holdout30, selected an old 5k-TTT parent with
query labels, used Adam-Atan2 plus entropy regularization, swept eight RL
checkpoints, and set the fixed-state coefficient to 0.1. It is neither a
control nor prior evidence for the current matched screen.

The active three-arm screen starts from the already-produced `50,136`-example
reduced-dev50 checkpoint.  That is now classified as a long-tail/overexposure
point rather than the routine TTT default: it is 288 fresh presentations per
semantic support row, and its EMA `0.999` still contains only 55.09% cumulative
new-weight mass. Preserve this comparison because all arms are already
matched, but do not generalize its winner to the deployment recipe until it is
repeated from an exposure-normalized source. The source confirmation is now
complete: one 400-update, exactly `25,078`-example trajectory at flat `6e-5`
compared raw weights with EMA `0.996` (79.875% adapted mass) under the same
reduced AIRV-8 gate. The preregistered ARC2-first selector retained raw weights
at ARC2 pass@2 `6.11%`; EMA had better combined pass@2 (`27.67%` versus
`25.67%`). All three replication arms completed 100 updates and reduced-suite
AIRV-8. Exact action passed activity and cohort audits with zero behavior
replay error; its mean preclip gradient norm (`1.1817`) is effectively
identical to normalized (`1.1811`). Normalized and exact action tie the source
at combined `21.67/25.67/25.67/25.67%` pass@1/2/5/8. DiSPO `0.5` reaches
`23.67/25.67/25.67/25.67%`: one ARC1.5 answer is promoted to rank 1, but
pass@2, deep coverage, ARC2 exact scores, and 14/70 oracle coverage do not
move. Cell accuracy rises from `77.15%` at source to `78.97%` normalized,
`79.33%` exact, and `79.59%` DiSPO.

The DiSPO coefficient is clearly oversized: mean preclip norm is `5.3245`,
`88%` of steps exceed the norm-1 clip, maximum norm is `52.7767`, and mean
fixed-state activity is `45.13%`; behavior replay remains exactly zero-error.
The lower-coefficient refinement has therefore advanced and is running.
The paper itself treats this as a tunable mixture: `alpha_base=1` and
`alpha_step` swept over `0.1/0.5/0.9`, with LoRA and norm clipping `0.2`.
There is no paper-level gradient matching that makes `0.5` universal. In DRM,
`0.0625` completes with mean/maximum norm `1.4612/4.6785`, `80%` clip
incidence, `41.79%` active states, and zero replay error. The complete AIRV-8
sweep selects `0.125`: combined pass@1/2/5/8 is
`23.67/25.67/27.67/27.67%`, cell accuracy `80.21%`, shape accuracy `13.02%`,
and oracle coverage `15/70`. It retains `0.5`'s single pass@1 promotion and
adds one newly covered ARC1.5 query at rank 3, with no losses at the reported
cutoffs. Mean/max gradient norm is `1.838/8.611`, far below
`0.5`'s `5.325/52.777`. This is the coefficient to replicate, not `0.5`.
Future runs also log mean absolute fixed-state branch advantage. The prior
signed-mean field is nearly zero by construction after within-state centering
and therefore cannot diagnose rare gradient spikes.
The paired post-hoc rank audit finds one pass@1 gain, zero losses, no changes at
pass@2/5/8, and unchanged 14-query oracle coverage. Correct-answer vote count
among covered queries rises `5.64 -> 6.29`, but the single changed task is not
significant under an exact task-level sign-flip test. Coefficient `0.125` does
preserve that promotion and adds a distinct rank-3 coverage gain. Since each
cutoff still changes only one task, replicate it on a new rollout/training seed
before treating it as a deployment default. That replication is now complete:
seed `820232` reproduces combined pass@1 `23.67%` versus the source's `21.67%`
by promoting a different ARC1.5 query, while pass@2 remains `25.67%`. It does
not reproduce seed `820231`'s rank-3 addition: pass@5/8 is `25.67%` rather
than `27.67%`, and coverage is `14/70` rather than `15/70`. Thus the top-rank
tendency has repeated across two training seeds, but the deeper coverage gain
is seed-sensitive. The prespecified seed-`820233` dose trajectory is now also
complete. Updates `25/50` tie every source exact cutoff while cell accuracy
rises `77.15 -> 77.60 -> 78.18%`. Updates `100/200` both reach combined
pass@1/2/5/8 `23.67/25.67/25.67/27.67%`, coverage `15/70`, and cell accuracy
`79.43/80.09%`. Both promote `task_12` from rank 2 to rank 1 and newly cover
`task_10` at rank 6, with no exact losses. Thus three independent seeds now
repeat the `+2.00`-point pass@1 tendency, while useful depth remains
seed-sensitive. The practical dose is about 100 updates: doubling to 200 adds
dense fidelity but no exact-rank gain. Retain `820231`, which still wins pass@5
and cell accuracy, and do not extend this recipe beyond 200 without a new
mechanistic reason. Eight temporary trajectory checkpoints were deleted after
hashing, metrics, and paired audits, reclaiming `9,923,887,997` bytes.

The completed seeds are also complementary under a label-blind equal-vote
fusion: pass@1/2/5/8 becomes `25.67/25.67/25.67/27.67%`, combining both
seed-specific rank-1 promotions while keeping the extra covered query at rank
6. This costs 18 forward views rather than 9 and loses the original seed's rank-3
placement, so do not promote it as a compute-matched policy gain. After the
dose curve, compare the best two distinct seed/checkpoint pools against an
exact forward-view-matched single-policy control before spending on a larger
seed ensemble. In this dataset builder AIRV-8 means identity plus eight
augmentations, so two policies consume 18 views/query; the matched control is
identity plus 17 augmentations, not conventional AIRV-16. That exact
1,260-forward-view control is complete. The single policy scores combined
pass@1/2/5/8/17 `23.67/25.67/27.67/27.67/27.67%`; the two-seed fusion scores
`25.67/25.67/25.67/27.67/27.67%`. Fusion therefore has a compute-matched
top-1 benefit but trades away pass@5 and adds no coverage. Do not spend on a
larger seed ensemble unless top-1 is explicitly worth that rank-depth tradeoff.

Do not reflexively increase branch count after that replication. The paper's
Sudoku ablation reports average exact accuracy `23.3/23.0/22.8%` for
`Z=2/3/4`: additional branches reduce estimator variance but do not improve
the average monotonically. Its late-biased degree-4 state sampler reaches
`23.3%`, versus `21.9%` uniform and `19.4%` early-biased. The current DRM arm
already uses the paper-favored `Z=2`, one selected state, action-only credit,
and late power 4. The independent-seed and dose tests now replicate the top-rank
tendency, so do not search branch counts post hoc. The exact-view control is
complete; first finish the higher-coverage source test and row-credit factorial. A later
expensive confirmation must rerun TTT on the exact full cohort rather than
applying reduced-cohort TTT weights to full-suite evaluation.

The log-spaced `0.0625/0.125/0.25/0.5` refinement advances if coefficient `0.5`
wins or if valid fixed-state credit is active and inflates mean preclip gradient
norm to at least `2x` exact action. This rescue condition is necessary because
an oversized, heavily clipped `0.5` treatment can lose precisely when a lower
coefficient would help. The refinement reuses
the exact and `0.5` controls and records mean pre-clip gradient norm for every
new arm.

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

## 2026-08-10 Diffusion-RL Literature Update and DRM Mapping

Four recent primary-source results sharpen the order of experiments without
changing the central requirement for matched post-TTT controls:

1. [Mask-Aware Policy Gradients](https://arxiv.org/abs/2607.15200) confirms
   that a masked-diffusion action has two policy components: token/color choice
   and position commitment/remasking. This remains DRM's most direct policy-
   gradient formulation and is already represented by the token, position, and
   joint ablations above.
2. [Continuous-Time RL for Discrete Diffusion](https://arxiv.org/abs/2607.14522)
   derives PPO/GRPO with analytically tractable masked-diffusion ratios,
   intermediate trajectory advantages, and boundary subsampling. DRM now has a
   paper-closer group-and-time-normalized reward-to-go implementation; it should
   remain behind the matched generalized-GRPO control rather than replace it
   without evidence.
3. [CAPR](https://arxiv.org/abs/2606.04396) uses cached intermediate states,
   cheap sibling continuations, and a block value head to turn one terminal
   reward into block-level PPO weights. DRM's path-critic/value-head experiment
   is the closest ablation. Promote a fuller CAPR implementation only after a
   post-TTT support gate demonstrates mixed exact-success groups; the raw-source
   CAPO gate found zero exact trajectories in 752 samples and therefore cannot
   train any exact-success value target.
4. [StableDRL](https://arxiv.org/abs/2603.06743) addresses noisy estimated
   importance ratios using unconditional clipping and self-normalized sample
   gradients. This is most relevant if DRM moves to multiple policy epochs or
   reuses trajectories with estimated old/new ratios. It is not a reason to
   modify the current one-epoch on-policy REINFORCE controls. First log ratio
   dispersion, conditional-clip bypasses, gradient spikes, and effective sample
   weights; add StableDRL only if those diagnostics show the paper's failure
   mode.

   As of 2026-08-10, the multi-iteration ESPO path logs that gate without
   changing its objective: ratio standard deviation, maximum absolute log
   ratio, all out-of-range ratios, the conditional-clipping subset and bypass
   subset, normalized importance-weight ESS, maximum normalized weight, and
   gradient norm. A StableDRL training arm remains conditional on the live
   replay telemetry rather than being added to the queue by default.
5. [PAPO](https://arxiv.org/abs/2606.08501) identifies two distinct diffusion-
   RL errors: broadcasting one terminal reward over every denoising step and
   training on artificially remasked final answers rather than authentic
   rollout states. Its step-aware process reward scores a one-step completed
   answer at each cached state, while entropy-guided historical re-enactment
   samples authentic states in proportion to their token entropy. DRM already
   has the pieces but not the exact combination: cached authentic boundaries,
   one-shot boundary rewards, and entropy-top-k selection.

   As of 2026-08-10, a labeled PAPO-inspired implementation adds both missing
   components. `papo_one_shot` uses the behavior policy's sampled full-grid
   proposal at each authentic cached state and forms `terminal + lambda *
   process`, rather than reusing the older terminal-minus-greedy objective.
   `papo_entropy_weighted` samples a boundary subset without replacement with
   weights proportional to masked-token entropy raised to `alpha`. Because the
   current bounded-memory replay stores full batches, one subset is shared by
   the batch; the paper samples independently per rollout, and both the run
   metadata and launcher declare that approximation. A four-arm 2x2 launcher
   (`terminal_control`, `spr_only`, `ehr_only`, `papo_combined`) is staged for
   AIRV-32 evaluation on ARC-1.5 hard100 plus full ARC-AGI-2. It is deliberately
   not another live tmux waiter while the GH200 queue is already saturated with
   serialized launchers. Do not relabel the existing denoising-progress or
   entropy-boundary arms as PAPO.
6. [RLTT](https://arxiv.org/abs/2602.10520) applies outcome credit across the
   latent loop iterations of a recurrent language model. This is orthogonal to
   the outer denoising-step methods above and unusually direct for DRM. A
   gated implementation now retains the shared-head logits after each inner
   recurrence only during policy replay, scores the same final sampled token
   action at every loop, and blends the weighted loop score with terminal-only
   REINFORCE. Uniform and progressive loop weights are supported; coefficient
   zero preserves the historical path. The initial launcher reuses the exact
   matched scalar-GRPO control, trains only a 125-step uniform treatment, and
   evaluates ARC-1.5 hard100 plus full ARC-AGI-2 at AIRV-32. This adaptation
   retains the matched supervised anchor instead of the paper's explicit
   per-loop frozen-reference KL, which must remain a declared difference.
7. [ERILS](https://arxiv.org/abs/2608.01717) mixes stronger external-policy
   rollouts with on-policy diffusion rollouts, length-controls the external
   completions, and processes rewards separately by source. Its motivating
   failure mode is real for text reasoning: correct on-policy samples can be
   scarce, external answers can be far longer than the diffusion model's
   generation budget, and centering both sources together can make good
   on-policy answers negative. It does not presently justify another DRM arm.
   ARC's policy output is only a fixed 30-by-30 encoded grid, so length control
   is vacuous; every verifier-exact external final grid is identical to the
   known support target already consumed by the matched SFT anchor. Without an
   external reasoning trace or a separately useful intermediate denoising
   trajectory, ERILS reduces to reweighting supervised examples plus the
   existing on-policy GRPO objective. Revisit it only for cross-model
   trajectory distillation (for example, a stronger DRM supplying authentic
   intermediate states), not for final-grid teacher outputs.
8. [ReflectDrive-2](https://arxiv.org/abs/2605.04647) supplies evidence for a
   different policy boundary: train a single masked discrete model over the
   complete draft-then-edit rollout, not only the first completed sample. Its
   supervised precursor recovers expert targets from structured corruptions;
   terminal reward is then propagated through both drafting and in-place
   revision. The closest ARC analogue is `draft -> identify a low-confidence
   or support-inconsistent cell subset -> remask/edit -> verify`, with policy
   credit assigned to both the draft and edit decisions. This is not a new
   queue arm yet: the repository already has draft/refine diagnostics, and the
   current PMPO/exact-action/DUEL sequence should first establish that the
   corrected post-TTT source has usable policy signal. If promoted, compare
   full-rollout credit against an identical inference-only edit control and a
   draft-only RL control, on hard20+holdout30 with the same AIRV budget.
9. [EGSPO / EGSPO-SA](https://arxiv.org/abs/2603.12554) derives denoising-step
   policy gradients, allocates a fixed replay budget to the highest-entropy
   states, and estimates intermediate advantage with a cheap greedy completion
   from each selected state. DRM already implements the corresponding two
   components: entropy-ranked retained boundaries and terminal-minus-greedy
   one-shot state credit. This review therefore does not license another
   immediate optimizer arm. The historical EGSPO-style queue has no accepted
   result and predates the corrected short-horizon source. If revisited, use
   the retained <=25.1k online-LOO source and reduced hard20+holdout30 AIRV-8
   suite, and compare `entropy-only`, `stepwise-only`, and their combination
   against the same scalar control. Promote it only after the current
   exact/DiSPO replication and coefficient gate finish; do not revive its old
   full-suite launcher merely because the paper reports language-model gains.
10. [Mask-GRPO](https://arxiv.org/abs/2510.13418) adds a dynamic sample-quality
    filter for masked-model RL: a rollout group whose reward standard deviation
    falls below a rolling lower-decile threshold is resampled rather than used
    as an effectively vanishing update. This is not already present in DRM.
    The completed normalized arm of the short-horizon replication had only
    `22.32%` mixed-exact groups (`77.68%` exact-advantage collapse), but that
    number alone overstates the opportunity: shaped-reward collapse averaged
    only `8.72%`, and cross-view credit left `96.55%` of groups active. Dynamic
    filtering is therefore a lower-priority exact-signal experiment, not the
    next default arm. Promote it only if a later exact-dominant objective loses
    substantially more active groups. A faithful ARC test should resample only
    low-shaped-variance, all-wrong groups, cap retries at one or two, and retain
    the last group after the cap so hard tasks cannot disappear. Compare it
    against a matched-rollout-compute control that draws the same extra groups
    but does not select among them; otherwise any gain is confounded by additional
    inference compute. Report accepted-group rate, retry distribution,
    mixed-exact recovery, unique-grid fraction, optimizer throughput, and
    reduced-suite AIRV-8. Treat this as a biased rejection-sampling heuristic,
    not an unbiased GRPO estimator. Do not queue it ahead of the active
    exact/DiSPO replication or its preregistered coefficient gate.

[Conditional PPO for diffusion policies](https://arxiv.org/abs/2603.04790)
aligns policy iteration with individual diffusion transitions and avoids full-
trajectory likelihood evaluation, but its tractable action probability is a
Gaussian construction for continuous-control diffusion policies. DRM's action
space is categorical token and remasking decisions, so the idea is conceptual
rather than a drop-in method; the continuous-time categorical formulation above
is the better direct match.

The current order is therefore: finish the matched ordinary-versus-annealed
conjoint generalized-GRPO factorial; run the zero-variance-preserving and
Lp-Reg/TACO gated follow-ups; evaluate the isolated RLTT inner-loop pilot and
post-TTT CAPO/CAPR signal availability; run the staged PAPO factorial only when
the existing outer-step arms justify another training run; then consider StableDRL
only if ratio telemetry licenses a multi-epoch clipped update. This avoids
adding another optimizer arm merely because a paper exists.

## 2026-08-11 DUEL Exact-Likelihood Distinction

[DUEL](https://arxiv.org/abs/2603.01367) clarifies an important limitation of
the current exact-augmented-action REINFORCE control. That control exactly
replays the sampled joint token-and-position trajectory, including the
Plackett--Luce commitment prefix, but it is not the exact marginal likelihood
of the final grid under a stochastic position policy. Marginalizing the final
grid would still require summing over every compatible commitment ordering.

For a deterministic *monotonic* unmasking rule, DUEL proves that only one
ordering is compatible with a completed grid. The exact final-grid log
likelihood is then the sum of the true-token log probabilities obtained by
following the same deterministic rule while revealing the known target instead
of sampled tokens. This condition is not satisfied by DRM's deployed
confidence-remasking decoder: every boundary predicts the complete grid again,
then masks a subset, so a previously visible cell can be revised or remasked.
Random remasking is non-monotonic for the same reason. DUEL therefore cannot be
used as an exact likelihood for either current decoder without changing the
generative process.

This suggests two bounded DRM follow-ups that do not belong ahead of the
already queued matched controls:

1. Implement a separate monotonic decoder that preserves every committed token
   and selects only among still-masked cells. Run a zero-update
   support-pseudoquery diagnostic for deterministic greedy-confidence and
   probability-margin rules. Measure exact DUEL log likelihood, exact solve,
   shape accuracy, and cell accuracy under true leave-one-out support context.
   Select a rule using support rows only, then test whether its score ranks
   candidates produced by that same monotonic policy without query-label
   access. It must not be used to score candidates from the existing revocable
   random/confidence decoders as though they shared the same distribution.
2. Only if that diagnostic transfers, compare reward-weighted DUEL token
   likelihood against the stochastic exact-augmented-action arm. This removes
   position-policy credit by construction and therefore tests whether the gain
   comes from better token prediction or from learning commitment order.

The first experiment is an inference-policy/scoring control, not RL, and should
use the default ARC-1.5 hard20 plus ARC-2 holdout30 development cohort. It is
licensed only after a cheap support-only screen shows that the monotonic decoder
does not catastrophically reduce exact or cell accuracy relative to the
revocable decoder. The second is licensed only if the first then shows
label-free ranking value. A deterministic-rule result must not be described as
improving the learned position policy, because that policy is absent from the
DUEL factorization.

As of 2026-08-11 the prerequisite, but not DUEL likelihood itself, is
implemented. `diffusion_inference_monotonic_rule={confidence,margin}` preserves
committed cells, follows the fixed 16-boundary cardinality schedule over only
still-masked cells, and breaks score ties in deterministic raster order. The
dev50 support-only suite contains 174 true leave-one-out pseudoqueries (80
ARC-1.5 hard20 and 94 ARC-2 holdout30), never loads official query labels, and
forbids additional TTT. A zero-update four-policy launcher compares random,
revocable confidence, monotonic confidence, and monotonic margin after the
bounded exact-action control. It permits teacher-forced DUEL work only if the
best monotonic rule loses at most one exact support pseudoquery and no more than
two points of shape or cell accuracy versus the best revocable baseline. Seven
focused tests pass both locally and in the isolated GH200 checkout. This is
queued protocol evidence, not an accuracy result.

A subsequent source-lineage audit found that PMPO, exact action, and this
monotonic screen still pointed to the historical full-suite
`epochs=6250` TTT checkpoint. The corrected queue now first runs
`run_gh200_w2048_dev50_online_loo_ttt_source.sh`: a label-blind capacity screen
selects among complete-group batches `32/48/64/80/96`, followed by one
dynamic-online trajectory covering at least 100,000 effective
hard20+holdout30 support examples from the immutable W2048 step-1.6M source.
PMPO retrains both fixed Holder controls from that same checkpoint. Exact
action and monotonic DUEL consume it only through a validated `source.json`
containing the checkpoint SHA, actual step/exposure counts, and explicit
no-stored-replay/no-query-label guards. The historical Holder factorial is
retained as the named comparison exception; it is not silently mixed into the
new matched gate.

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

## Diffusion-native stability and pruning follow-ups (2026-08-11)

Two recent diffusion-RL papers suggest useful controls once the DRM TTT source
has been selected at a defensible exposure. Neither should be run from the
superseded 102k-example endpoint.

### DiPO-style global token-action normalization

The implemented `global_action_mean` estimator is now licensed for one matched
100-update arm. On the completed exposure-normalized boundary-mean control,
retained boundaries span `116` to `900` token actions and action weighting
changes mean token log probability magnitude by `16.5%`; the alternative is
therefore materially different before any accuracy claim. Its tested waiter
runs only after the exact/DiSPO coefficient terminal, reuses the identical
25,078-example source and reduced dev50 AIRV-8 evaluation, and changes only
token aggregation. The Plackett--Luce position term remains boundary-normalized
to isolate the DiPO-inspired token change. Delete the treatment checkpoint if
it does not beat the existing combined pass@2/pass@8/cell/pass@1 frontier.
Do not describe this as a DiPO reproduction: it omits token-level clipping and
retains DRM's stochastic learned position action.

**Result:** the matched arm is complete and should not be advanced as-is.
Relative to exact-action boundary averaging, global averaging ties combined
pass@2/5/8 at `25.67%` and improves cell accuracy only from `79.33%` to
`79.46%`, but combined pass@1 falls from `21.67%` to `19.67%`; ARC2 remains
`6.11%` at every cutoff and coverage remains `14/70`. The run's lexicographic
selector records a boundary-control win because it compares pass@2, pass@8,
cell, then pass@1, but the selected DiSPO `0.125` arm is strictly preferable
for the research objective (`23.67/25.67/27.67/27.67%`, `15/70` covered).
The update was healthy (mean preclip norm `1.211`, clip fraction `0.60`), so the
rank-1 loss is evidence against this aggregation rather than a failed run.
Its checkpoint was deleted after metric/hash preservation.

### DiPOD-style on-policy self-distillation

[DiPOD](https://arxiv.org/abs/2606.13795) attributes unstable diffusion policy
optimization to a “double drift”: the variational likelihood bound loosens as
the policy changes, and the resulting proxy gradient then drifts from the true
policy gradient. Its practical update adds a reward-independent on-policy ELBO
maximization term on the same rollout batch.

This is not the same as DRM's existing `sft_coef`. The current SFT anchor trains
against the known leave-one-out target grid; DiPOD instead asks the learner to
self-distill the behavior policy's sampled actions/states, preserving the
on-policy diffusion distribution while the reward term moves it. DRM already
retains behavior actions and boundary log-probabilities, so the lowest-risk
implementation is an explicit `on_policy_elbo_coef` rather than overloading
`sft_coef`.

Before an accuracy run:

1. compute reward-gradient and self-distillation-gradient norms and cosine on
   the exact same support-only rollout batch;
2. prove the zero-coefficient path is bitwise equivalent to the current exact-
   action implementation;
3. screen coefficients that contribute roughly 5%, 15%, and 30% of the reward
   gradient norm, instead of importing a scale from a differently normalized
   language model;
4. require finite replay geometry, nonzero reward gradients, and reduced
   behavior-to-learner action-log-prob drift over a 5–10 update CUDA smoke;
5. compare the chosen coefficient with both exact-action RL and matched SFT on
   the reduced hard20+holdout30 AIRV-8 gate before AIRV-32.

Sequence this behind the DiSPO coefficient/seed/dose program rather than
combining it immediately. DiPOD directly targets drift in a variational
likelihood surrogate, whereas the current one-epoch `exact_augmented` DiSPO
path replays the recorded reverse token action exactly (`behavior_delta=0`)
and therefore does not exhibit the paper's specific ELBO-ratio failure mode.
On that path the auxiliary would be a plausible self-distillation regularizer,
not a faithful repair for an observed double drift. Promote it only if the
25/50/100/200-update dose curve shows late degradation or rising action drift;
otherwise spend the next matched run on DiSPO state/branch credit variance.
For UDM/ESPO arms that actually estimate sequence likelihood through an ELBO,
DiPOD remains the direct paper-derived stability follow-up.

### V-GRPO-style atomic output likelihood: variance diagnostic before training

[V-GRPO](https://arxiv.org/abs/2604.23380) replaces reverse-trajectory action
likelihood with a pretraining-loss/ELBO surrogate for the complete sampled
output. Its essential stabilizers are group-shared timestep/noise draws,
stratified timestep sampling, adaptive per-sample loss normalization, and
bounded gradient steps. This is mechanically different from both current DRM
arms: exact augmented-action replay scores the sampled reverse action, while
`on_policy_elbo_coef` is reward-independent DiPOD self-distillation and does
not turn the denoising loss into a group-relative policy ratio.

The existing `udm_grpo` objective is the nearest control: at one on-policy
epoch it advantage-weights reconstruction of sampled final grids from forward
corruptions. It still draws candidate corruptions independently and optimizes
the first-order ratio-one score directly. A V-GRPO-inspired arm must therefore
be an ablation on top of UDM-GRPO—not a renamed duplicate—adding group-shared
stratification, cached behavior surrogates, explicit current/behavior ratios,
and the paper's step-control options.

A categorical DRM analogue would treat each sampled final grid as one atomic
action. For each leave-one-out prompt group, draw `N_MC=4` mask ratios from four
equal strata and reuse the exact same mask locations across all sibling
rollouts. Cache the behavior model's reconstruction loss on each sampled final
grid, recompute the current-model loss on the same corruptions, and form
`rho=exp(-L_current+L_behavior)`. Apply group-centered ARC reward, optional
`eta*tanh(A/eta)` advantage soft-clipping, and PPO ratio clipping. Only valid
output cells and explicitly modeled shape tokens may enter the surrogate;
padding cannot become cheap likelihood mass.

This must be labeled a **V-GRPO-inspired discrete adaptation**, not a faithful
copy of the paper's continuous x-prediction/L2-over-L1 normalization. DRM has
tractable reverse action scores already, so the hypothesis is narrower:
group-shared stratified corruption may give a lower-variance whole-answer
credit signal that can promote correct grids currently deeper in AIRV ranks.

Do not queue a training arm ahead of the active normalized/exact/DiSPO
comparison. First run a zero-update diagnostic on its cached rollout groups:

1. compare independent-uniform, group-shared-uniform, and group-shared
   stratified corruptions at matched `N_MC`;
2. report within-group surrogate coefficient of variation, rank correlation
   with terminal reward, gradient-norm CV, and behavior/current replay error;
3. require the group-shared stratified estimator to reduce variance without
   weakening reward ordering;
4. prove zero coefficient is RNG/gradient inert and that all group siblings
   receive identical corruption clocks and masks;
5. only then compare a 100-update V-GRPO-inspired arm with the same selected
   short-TTT source, prompts, rollouts, optimizer, AIRV-8 cohort, and source
   control as the active exact-action study.

The paper also warns that advantage soft-clipping can hurt coarse rule-based
rewards. ARC exact match is precisely such a reward, so soft clipping must be
an ablation, not an assumed default.

The objective-independent primitives are now implemented for both
group-shared uniform and group-shared stratified corruption. They require
complete contiguous sibling groups, share clocks and uniform-noise fields
within each group, and apply candidate-specific valid-cell eligibility only
afterward. The stratified arm draws one clock from every equal timestep
stratum. Tests cover shared bases, stratum membership, padding exclusion,
normalized weights, and fail-closed invalid group/stratum geometry.

The support-only zero-update gate is implemented in
`scripts/diagnose_vgrpo_variance.py`. At matched `N_MC=4` it repeats all three
estimators, computes candidate-estimator CV, centered within-group
noise-to-signal, gradient-norm CV, mean groupwise reward-rank correlation, and
behavior/current replay error. It cannot promote training unless both CVs fall
at least 10% versus independent uniform, reward ordering loses at most 0.05,
and replay error is at most `1e-3`. The queued reduced-dev50 run uses eight
support prompts, six repeats, zero optimizer updates, and a separate checkout;
it waits for the active normalized/exact/DiSPO comparison to release the GPU.
The diagnostic itself opens only support rows, but its `6e-5` short-TTT source
was selected using reduced-suite query metrics; the summary records both facts
explicitly. The zero-update diagnostic is now terminal and does **not** promote
a training arm. Relative to independent uniform corruption, group-shared
stratification reduces gradient-norm CV from `0.5393` to `0.1366` (about 75%)
and changes mean reward-rank correlation from `0.0002` to `0.0453`, with zero
replay error. However, candidate-estimator CV worsens from `0.1197` to `0.1419`
(about 19%), and centered within-group noise-to-signal worsens from `1.633` to
`1.799`. The preregistered gate required both CVs to fall by at least 10%, so
no V-GRPO training is justified. A future redesign should retain shared
stratified clocks for gradient stability while decoupling candidate-specific
mask fields; simply running the failed estimator longer is not warranted.

### STP-style constrained exploration

[Spatio-Temporal Pruning](https://arxiv.org/abs/2602.08905) reduces diffusion-RL
cost by fixing a small set of positions from a static generation and replacing
the last portion of iterative denoising with one parallel prediction. The paper
uses conservative 5% spatial and temporal settings; its spatial term is also
the component tied to estimator-variance reduction.

For ARC, the whole output grid is the answer, so ground-truth token anchoring
would leak the reward and is invalid. A deployable DRM adaptation must instead
use a frozen pre-RL rollout or support-derived edit prior. A suitable first
gate is zero-update and label-safe:

- generate one frozen baseline grid and confidence map per leave-one-out support
  pseudoquery;
- fix only the top 5% most confident valid output cells, while leaving shape,
  padding, and all other cells explorable;
- measure how often a fixed cell is wrong using support labels only;
- compare full 16-boundary inference with skipping only the final boundary and
  taking one parallel argmax;
- advance only if exact support accuracy is preserved within one item, fixed-
  cell error is below 1%, and model-row calls fall measurably.

If that gate passes, use the same fixed cells in rollout and replay and compare
spatial-only, temporal-only, and combined STP under equal model-row calls. This
is secondary to DiPOD: DRM has only 16 denoising boundaries, so a 5% temporal
cutoff saves at most one late boundary, while an incorrect anchored ARC cell
can invalidate the entire grid.

### GeMPO signed-linear measure matching

[GeMPO](https://arxiv.org/abs/2603.10250) generalizes diffusion-policy sample
reweighting beyond exponential/softmax weights. Its most relevant distinction
for ARC is controlled negative mass: a signed linear weight
`max((Q - nu) / lambda, ell)` actively repels the learner from low-reward
samples, with the paper finding useful negative floors around `ell=-0.3` or
`-0.5` and instability when negative magnitude is too large.

This is related to, but not duplicated by, DRM's WD1 implementation. WD1 uses
`softmax(A)-softmax(-A)`; GeMPO-Neg uses a population normalizer plus an
explicit lower bound. The paper's qualitative guidance favors linear weighting
for steep reward landscapes and squared weighting for flatter ones. ARC's
exact-match component is steep and sparse, so signed linear is the primary arm;
squared weighting is only a diagnostic dense-reward comparator.

A matched reduced-dev50 experiment should reuse the same forward-corrupted
final-completion training path and rollout batch as WD1:

1. compare WD1 group weights, nonnegative GeMPO-Linear, and
   GeMPO-Neg with `ell=-0.3/-0.5` at identical rollout/model-call budgets;
2. solve the group normalizer explicitly and assert that each signed group has
   positive total mass before taking a gradient;
3. screen `lambda` on reward-weight spread and gradient norm, not raw reward
   scale; entropy/KL auto-temperature applies only to nonnegative normalized
   weights because signed weights do not define a probability entropy;
4. run a 5-step CUDA gate requiring finite gradients, bounded negative-mass
   fraction, nonzero positive/negative reward support, and no checkpoint write
   for a failed geometry;
5. compare AIRV-8 exact rank and maximum coverage against the selected TTT
   source and existing WD1/exact-action controls before any AIRV-32 expansion.

This becomes attractive if exact-action RL merely promotes already-covered
answers: signed negative samples offer a principled way to push away from
recurrent wrong modes. It should not precede the current LR/exposure source
selection, because otherwise optimizer instability and reward weighting remain
confounded.

The first matched reduced-dev50 run is complete. At 50 updates and AIRV-8,
the W2048 25,078-example TTT source scores `21.67/25.67/25.67/25.67%` at
combined pass@1/2/5/8. WD1 group scores `19.67/25.67/25.67/25.67%`;
GeMPO-Linear scores **`24.67/26.67/26.67/26.67%`**; and GeMPO-Neg scores
`25.67/25.67/25.67/25.67%`. Linear adds one ARC2 correct candidate at rank 1
and promotes one ARC1.5 candidate from rank 2 to rank 1, with no paired losses
and coverage `14 -> 15`. Signed weights only concentrate existing answers and
do not improve pass@2. Linear is therefore the provisional winner, but its
one-query gain requires independent RL-seed replication before it becomes a
default. WD1 and signed checkpoints were deleted after hashes and metrics;
Linear is retained.

The two independent replications are now complete. Seeds `820238` and
`820239` both score `23.67/25.67/25.67/25.67%`, versus seed `820237` at
`24.67/26.67/26.67/26.67%`. All three promote ARC1.5 `task_12` from rank 2 to
rank 1 with no losses; only the original seed adds the ARC2 answer. Thus
GeMPO-Linear has a robust top-1 concentration effect but not yet a robust
top-2 gain. A label-blind three-seed ensemble returns to `23.67/25.67%`, so
the replication weights were hash-recorded and deleted. The next useful test
is a continuous 25/50/100-update dose curve on two seeds, not more independent
50-update replicas or signed-floor tuning.

The two-seed continuous dose curve is complete. Exact-rank performance peaks
at 50 updates: seed `820241` scores `25.67/26.67/26.67/26.67%` at combined
pass@1/2/5/8, promotes two ARC1.5 answers to rank 1, and adds one ARC2 answer
at rank 2 with no paired losses. The other seed adds a different ARC2 answer
at rank 4. At 100 updates both added candidates disappear even as cell
accuracy rises to roughly 82.1%, so longer GeMPO is not justified from this
source. Tested label-blind ensembles do not beat the winning individual arm.
The selected seed-`820241` step-50 checkpoint is retained; six dominated
checkpoints were hash-recorded and deleted, reclaiming about 7.44 GB.

The active follow-up isolates comparison-group size at equal rollout compute:
group size 8, prompt batch 8, 64 rollout rows/update, 50 updates, and two fresh
seeds. This is preferable to increasing the raw batch immediately because it
tests the hypothesized population-normalization benefit without changing total
rollout rows. Only if group 8 improves the replicated pass@2/coverage frontier
should a larger 96-row batch be screened for throughput and memory.

Group size 8 is now closed. Its two seeds score `25.67/25.67%` and
`21.67/25.67%` pass@1/2 with `14/70` coverage; neither adds an ARC2 candidate,
despite raising the mixed-exact group fraction to roughly `29--31%`. The
larger comparison population therefore supplies more exact contrast but no
top-two generalization gain. Both checkpoints were deleted after hash and
ensemble audits.

The active next test combines GeMPO with the earlier color/horizontal symmetry
idea at matched compute. It uses two independently sampled row-preserving
online views (color permutation plus identity/horizontal reflection), four
candidates per view, and normalizes GeMPO weights over the joint eight-sample
population. Prompt batch 8 keeps 64 rollout rows/update. This is a real
objective change: the initial GeMPO implementation normalized each view's
four candidates separately, so a two-view launcher alone would not pool
generalization evidence. The new helper and isolation guard have focused
tests, and two 50-update seed replications are running. If it does not improve
replicated pass@2 or coverage, stop tuning GeMPO populations and move to the
label-free attention/commitment diagnostic rather than spending more GPU on
batch size.

The row-aligned transform-pooled result is now confirmed. Both training seeds
add one AIRV-8 covered query without paired losses. More importantly, seed
`820244` scores **29.67% pass@2 and 16/70 coverage at AIRV-32 under two
independent inference seeds**, versus a stable `27.67%` source pass@2. It moves
the newly covered ARC1.5 `task_14` to rank 2 or 1 while retaining source-correct
`task_10` at rank 2. Ordinary group-4 GeMPO reaches the same deep coverage but
only at pass@16, and seed `820245` is inference-seed unstable. Seed `820244` is
retained; `820245` was deleted after hash and ensemble audit.

The final augmentation-scope ablation is complete. With complete online
D4/color/translation views, seed `820247` reaches **29.67% pass@2 under both
AIRV-32 inference seeds**, matching the restricted color/horizontal winner,
while improving pass@1 from the restricted arm's `25.67/27.67%` to
`27.67/29.67%`. Both arms cover `16/70`; full seed `820247` puts every covered
answer at rank 1 under inference seed `20260812`. Full seed `820246` is weaker
at early ranks (`25.67/25.67%` and `25.67/27.67%` pass@1/2 across the two
inference seeds) even though it eventually reaches the same deep coverage.

Prefer full-transform seed `820247` as the current GeMPO checkpoint. Its
`29.67%` pass@2 result replicates under random and confidence remasking for both
inference seeds, always improving the TTT source by two points and coverage by
one query. A label-blind ensemble of source plus restricted `820244` plus full
`820247` gives `29.67/29.67%` pass@1/2 under both inference seeds; preserve
those three payloads while useful. Full seed `820246` adds no ensemble value.

The zero-update attention/commitment gate is negative. Because DRM compresses
support demonstrations into prefix tokens and overlays query input/evolving
output at the same grid positions, only support-prefix, grid/self, and entropy
attention features are identifiable. On 16 held-out online-augmented support
prompts, ordinary confidence/entropy dominates attention for both correctness
and next-boundary stability on the source and full-`820247` checkpoints. Even
allowing the inverse direction, attention correctness AUC is at most about
`0.62/0.67`, versus `0.878/0.966` for token entropy. Do not run a learned
attention scheduler or a larger 64-prompt diagnostic.

The added full-transform seeds are terminal. Seed `820249` exactly
replicates `820247` at `26.67%` pass@1/2 and adds the same ARC2 `4a21e3da`
query at rank 1 with the same two ARC1.5 promotions and no losses. Seed
`820250` does not improve pass@2 or coverage. Full-transform GeMPO therefore
reproduces its candidate-level gain in two of four training seeds. At AIRV-32,
however, `820249` reaches `29.67%` only at rank 5 under inference seed
`20260810` and rank 32 under seed `20260812`; its pass@2 is `27.67/25.67%`,
versus `29.67/29.67%` for `820247`. Adding it to label-blind ensembles reduces
pass@1 without improving pass@2. Treat it as replication evidence, not a new
winner. Finish the bounded 50/50 and 75/25 arithmetic-soup screen, then retain
only a soup that preserves the early-rank result under both inference seeds.
Both soups have now failed: 75/25 regresses AIRV-8 pass@2/coverage, while
50/50 scores AIRV-32 pass@2 `27.67/29.67%` across the two inference seeds,
short of `820247`'s robust `29.67/29.67%`. Their model payloads and redundant
seed `820249` were deleted after durable reports were written.

The active follow-up attacks training-seed variance by averaging over more
prompts within each optimizer update. Compare the original batch-8, 50-step,
LR-`1e-6`, 3,200-rollout-row recipe against batch 12, 33 steps, LR `1.5e-6`,
3,168 rollout rows over seeds `820251/820252`. Batch 16 is infeasible for this
full-gradient width-2048 configuration: an exact first-step preflight consumed
94.0/94.5 GiB and OOMed. Require two-seed AIRV-8 evidence before promoting a
batch-12 arm to the two-inference-seed AIRV-32 check.

### Reduced-dev50 row-aligned exact-credit factorial

ARC supplies a denser verifier than whole-grid correctness without inventing a
learned reward model: each canonical output row can contribute one exactness
bit. The first controlled test must keep row identity valid across views, so it
uses fresh color permutations and either identity or left-right reflection,
with no translation, rotation, transpose, or vertical reflection. For each
prompt and canonical row, its two views times four sampled candidates form one
eight-sample GRPO group; invariant rows receive zero centered advantage.

The completed implementation in
`scripts/run_gh200_w2048_reduced_row_exact_factorial.sh` compares two
same-seed 100-update arms from the retained 25,078-example raw TTT checkpoint:

1. row-aligned scalar GRPO; and
2. the identical objective plus exact-row token credit at coefficient `0.5`.

Both use AdamW at `1e-6`, prompt batch `8`, group size `4`, two online views,
and the fixed ARC-1.5 hard20 plus ARC-2 holdout30 development cohort. Evaluation
is AIRV-8 on the same 70 queries. The launcher validates row-mask preservation,
audits actual checkpoint updates and TTT/evaluation lineage, performs paired
rank analysis, and deletes the nonwinning checkpoint after recording its hash
and metrics. Nine focused remote tests pass. The original serialization
dependency was a coverage-rich-source control, but that control correctly
stopped before RL when an independently rerun TTT trajectory failed the
deleted checkpoint's SHA-256 gate. Since this row factorial uses the retained
raw checkpoint and is independent of that EMA hypothesis, it was released and
completed.

| Arm | Combined p1/p2/p5/p8 | ARC1.5 p1/p2/p5/p8 | ARC2 p1/p2/p5/p8 | Cell acc. | Shape acc. | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| **Row-aligned scalar** | 21.67/**26.67/26.67/26.67%** | 45/55/55/55% | **6.11/7.78/7.78/7.78%** | 79.59% | **10.95%** | **15/70** |
| Scalar + exact-row `0.5` | **23.67**/25.67/25.67/25.67% | **50**/55/55/55% | 6.11/6.11/6.11/6.11% | **80.67%** | 9.84% | 14/70 |

The exact-row term is active rather than decorative: all 100 updates have a
nonzero row policy loss and `41.75%` mean active-row fraction. It also raises
training exactness by `+1.68` points and evaluation pass@1 by `+2.00` points.
But the paired audit shows exactly one ARC-1.5 rank-2 to rank-1 promotion and
one ARC-2 rank-2 answer removed from the candidate set. It therefore loses
`1.00` combined pass@2/5/8 point and one oracle-covered query. The selected
arm is row-aligned scalar under the preregistered pass@2-first rule. Exact-row
credit remains a possible low-coefficient or schedule auxiliary, not the next
default objective. The losing checkpoint was SHA-recorded and deleted after
the durable metrics and paired audit, reclaiming `1,240,486,234` bytes.

The one-arm coefficient-`0.125` follow-up is complete and negative. It ties
scalar at combined pass@1, loses `1.00` point at pass@2/5/8, lowers cell
accuracy `79.59 -> 79.36%`, and removes the same ARC-2 rank-2 candidate
(`4a21e3da`) as coefficient `0.5`. Coverage again falls `15 -> 14`. The smaller
coefficient therefore neither preserves the `0.5` top-1 promotion nor repairs
its deleted mode. Its checkpoint was SHA-recorded and deleted, reclaiming
`1,240,486,234` bytes. A wider exact-row sweep is not justified.

The next one-variable interaction instead keeps exact-row coefficient zero and
adds DiSPO fixed-state credit `0.125` to the selected row-aligned scalar arm.
Source, seed, two row-aligned views, AdamW `1e-6`, and the reduced-dev50 AIRV-8
cohort remain fixed. A four-update representative CUDA smoke must exhibit
valid fixed-state replay and nonzero activity before the 100-update formal arm.
This asks whether row-level invariance and intermediate denoising-state credit
are complementary without reusing the failed exact-row auxiliary.

That first interaction is complete and repeats the same `task_12` promotion
plus ARC2 `4a21e3da` deletion as exact-row `0.5`. It improves pass@1 but loses
pass@2/5/8 and coverage, so scalar remains selected. Valid fixed-state activity
and replay rule out a dead objective. The independent seed-`820235` matched
factorial is also complete. Scalar scores `21.67/25.67/25.67/27.67%` at
combined pass@1/2/5/8 with `15/70` covered queries; adding DiSPO scores
`21.67/25.67/25.67/25.67%` with `14/70` covered. DiSPO makes no early-rank
gain and removes only ARC1.5 `task_10` at rank 7. Across two seeds, the
interaction is therefore closed: one seed trades a top-2 ARC2 answer for a
top-1 ARC1.5 promotion, while the other only loses deep coverage. The losing
seed-`820235` treatment checkpoint was hash-recorded and deleted, reclaiming
`1,240,486,234` bytes.

### Independent EMA-TTT source replication

The original short-horizon run deleted its nonselected EMA payload after
durable AIRV metrics and a hash were recorded. Repeating the identical
400-update TTT recipe reproduced update 1 but not the subsequent full-weight
CUDA trajectory: the recreated raw checkpoint did not match the retained raw
checkpoint at the tensor level. It is therefore invalid to relabel the new EMA
as the deleted original or use it for a nominal one-variable raw-versus-EMA
comparison.

The corrected launcher
`scripts/run_gh200_w2048_dispo_independent_ema_replication.sh` treats it as an
independent TTT replicate. It waits for the row factorial, evaluates the new
EMA source on ARC-1.5 hard20 plus ARC-2 holdout30 at AIRV-8, then runs the
unchanged seed-`820231`, 100-update DiSPO coefficient-`0.125` recipe and
evaluates it on the same cohort. The primary comparison is within-trajectory
source versus post-RL; original raw-source and raw-DiSPO comparisons are
secondary context. The summary explicitly reports whether the independent
source exceeds the retained raw source's `14/70` oracle coverage. The failed
exact-reconstruction recovery state and reproduced-raw payload were removed,
leaving only one 395-MB independent EMA source plus small provenance files.

That replication is now complete and negative:

| Independent trajectory | Combined p1/p2/p5/p8 | ARC1.5 p1/p2/p5/p8 | ARC2 p1/p2/p5/p8 | Cell acc. | Coverage |
|---|---:|---:|---:|---:|---:|
| EMA-TTT source | **22/24/26/26%** | **50/55/60/60%** | **3.33/3.33/3.33/3.33%** | **81.78%** | **14/70** |
| EMA-TTT + DiSPO `0.125` | 19/21/21.67/23.67% | 45/50/50/55% | 1.67/1.67/2.78/2.78% | 81.69% | 13/70 |

Within this trajectory DiSPO has one gain and two losses at both pass@1 and
pass@2, and loses one oracle-covered query. It is also uniformly worse than
the retained raw-source DiSPO arm at all reported cutoffs. Because the
independent EMA source is a different CUDA TTT trajectory, this does not
isolate EMA as the cause; it shows that the favorable raw-source DiSPO result
is source-sensitive and did not replicate under the identical recipe.

The relocated source initially lacked its adjacent `finetune_report.json`.
The lineage audit stopped after training but before evaluation, the report
from the exact recreation run was restored by hard link, and the audit then
proved the same 174-support/70-query cohort fingerprint before evaluation.
The launcher now packages and audits that report before acquiring CUDA. Both
nonwinning model payloads were SHA-verified and deleted after durable metrics
and paired reports, reclaiming `1,654,062,473` bytes.

### Attention-guided denoising and a lightweight commitment policy

[AGDO](https://arxiv.org/abs/2606.12273) argues that attention to already
unmasked context predicts token stability, then uses that structure both to
choose denoising order and to weight post-training. This may be more
informative for ARC than scalar confidence: a cell can be locally confident
while unsupported by the input grid or demonstrations. It does not yet justify
a training arm. First run a zero-update support-only diagnostic at every
authentic DRM boundary:

1. record each masked output cell's support-prefix mass, grid/self mass, and
   attention entropy; DRM has no separable query-input/committed-output token
   regions because both signals occupy the same grid positions;
2. compare attention-derived rankings with ordinary token confidence for
   next-boundary correctness, commitment stability, and final exact-row
   membership;
3. test an equal-boundary-call attention-guided remasking decoder at AIRV-8
   only if the zero-update AUC gate passes; and
4. advance to RL weighting only if attention improves held-out support AUC and
   reduced-dev50 exact rank without using query labels for the policy.

Steps 3 and 4 are now rejected because step 2 strongly favors token entropy
over every identifiable attention feature on both tested checkpoints.

[Masked Diffusion Decoding as x-Prediction Flow](https://arxiv.org/abs/2606.29066)
replaces binary commit/remask decisions with token-wise accumulated progress
and trains a lightweight policy network to schedule that asynchronous flow.
DRM already has revisable recurrent state, so copying the entire continuous
embedding-flow decoder would conflate architecture and RL. The attention
prerequisite has now failed on both the TTT source and selected GeMPO
checkpoint: token entropy strongly dominates every identifiable raw attention
feature for held-out support correctness and next-boundary stability. Do not
train an attention-based commitment head. A future frozen-backbone controller
would need to justify itself using the already stronger label-free features—
confidence, entropy, margin, mask age, recurrence depth, and prior token
changes—without assuming attention contributes useful signal.

### Width-1280 step-1.6M transfer sequence (2026-08-12)

Use the completed width-1280 step-1.6M checkpoint rather than repeating the
slower width-2048 diagnostic source. Two independent Muon-`0.0015`, batch-32,
830-update TTT endpoints provide the replication unit. Both use online
complete-task leave-one-out augmentation and score 31% combined pass@2 on the
fixed ARC-1.5-hard20 plus ARC-2-holdout30 AIRV-8 screen.

The 25/50-step GeMPO, entropy-boundary, generalized-view, and local-view
factorials did not produce a replicated pass@2 gain. A compute-matched
one-view ordinary-GRPO control also changed only one seed at pass@1. The
continuous 50/100/150/200/250 dose curve is now terminal: exact cutoffs plateau
through step 150, then seed 0 loses pass@2 and both sources lose pass@1 by step
250. Seed-1 shape accuracy rises substantially without any coverage gain,
showing that the optimizer learns structural fidelity but not missing answer
content. No checkpoint qualifies for AIRV-32; do not repeat this dose sweep.

Static HolderPO `p=+2` has now been transferred with its exact prior recipe to
both W1280 TTT sources. Both results are identical to their respective source
at every AIRV-8 cutoff and in oracle coverage; Holder ESS is approximately
`0.999`. Do not spend AIRV-32 or additional dose on this branch. Reopen W1280
RL only for a method that changes the available exact-answer signal rather
than another terminal-reward reweighting variant.

[A Continuous-Time Reinforcement Learning Framework for Fine-Tuning Discrete
Diffusion Models](https://arxiv.org/abs/2607.14522) suggests a later trajectory
credit arm: subsample authentic denoising boundaries with recorded inclusion
probabilities and attach intermediate advantages rather than repeating the
terminal reward at every selected state. For ARC, the admissible intermediate
signals are verifier-safe changes in decoded cell correctness, exact-row
count, invalid-cell count, and shape correctness. This should follow, not
precede, the Holder transfer because previous DiSPO/PAPO-style intermediate
credit often improved dense fidelity while losing top-two candidates. Require
an unbiased boundary estimator, an unchanged terminal-reward control, and a
two-source AIRV-8 gate before any full-suite evaluation.
