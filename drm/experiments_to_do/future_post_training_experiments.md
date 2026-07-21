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
