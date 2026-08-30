# Active-Token Recurrent Router Research Program

**Working date:** 2026-08-09  
**Status:** initial three-seed program executed; registered replication gate
failed and the current configuration is stopped  
**Primary device:** NVIDIA GeForce RTX 4070 Laptop GPU, 8 GiB  
**Primary development suite:** query-solution-blind selection of 20 small
ARC-AGI-1 training tasks, four augmentation views per task  
**Primary model:** width-256, four-cycle support-conditioned DRM

## Ongoing research goal

Determine whether a support-conditioned DRM can learn useful, auditable
programs of recurrent computation by combining:

1. macro decisions over repeated latent operators and computation depth;
2. a small persistent set of active tokens with discrete
   `READ / COMPARE / WRITE / HALT` opcodes, continuous payloads, and learned
   operand pointers; and
3. search/imitation followed by group-relative reinforcement learning only
   after counterfactual experiments show that the action space contains a
   recoverable advantage.

The success criterion is not merely a lower training loss. The system must
improve held-out ARC query accuracy or solve coverage over matched dense and
macro-routing controls, retain causal dependence on demonstrations, and
justify its additional wall-clock and memory cost.

### Authorization

Replying **`Go`** authorizes the local, staged research program in this
document: preflight, short smoke runs, the matched pilot, evaluation,
forced-opcode causal screens, and preregistered seed replications that pass the
promotion gates. It does not authorize cloud spending, Kaggle submissions,
external uploads, destructive cleanup, or publication. Those require separate
approval.

## Why this is the right repository path

The existing code already contains the hard parts needed for the macro-level
study:

- a DRM backbone with a support encoder derived from ARC demonstrations;
- recurrent OptionLoop, adaptive-depth, and branching controllers;
- deterministic and sampled categorical route policies;
- group-relative policy-gradient and value losses;
- forced-route evaluation and controller telemetry;
- query-solution-blind ARC-AGI-1 development cohorts; and
- width-256 checkpoints that fit comfortably on the local 8 GiB GPU.

The repository's completed routed-loop program also found that OptionLoop can
improve smooth ARC metrics and candidate solve coverage, while policy learning
should not begin until routes have a counterfactual outcome gap. Reimplementing
generic layer routing would therefore repeat completed work. The missing
scientific unit is the stronger definition of an active token: a persistent
state that explicitly points, chooses an operation, updates a payload, and
writes a result.

## Implemented architecture

The **Active-Token Recurrent Router DRM (ATRR-DRM)** adds four active tokens to
each routed-controller call. They persist across its two microsteps.

For active token \(z_i\) and grid cell states \(h_j\), the operand pointer is

\[
p_{ij}=\operatorname{softmax}_j
\left(\frac{q(z_i)^T k(h_j)}{\sqrt{d_r}}\right),\qquad
r_i=\sum_j p_{ij}v(h_j).
\]

The opcode policy sees the normalized payload, read value, and support-derived
task vector:

\[
\pi_i=\operatorname{softmax}
\left(f_\pi[z_i,r_i,m_{\text{task}}]\right).
\]

The initial implementation uses a straight-through hard choice among:

- `READ`: incorporate the pointed grid content;
- `COMPARE`: contrast payload, operand, and task context;
- `WRITE`: transform the payload and commit a pointed cell residual; and
- `HALT`: retain the payload without an update.

At tied initialization, token slots and microsteps rotate through the four
opcodes. The differentiable policy remains uniform, but every path receives a
mechanics test. The final write projection is exactly zero initialized. A
dense checkpoint converted to ATRR-DRM is therefore bit-exact before
continuation training, even though the private tokens already execute.

The active-token opcode is deliberately not yet added to REINFORCE. Macro route
and termination actions already have correct sampled log probabilities. The
opcode remains straight-through until forced-opcode and later rotating
single-site tournaments show that opcode identity causally changes terminal
quality. This avoids optimizing a policy among equivalent actions.

## Hypotheses

### Primary

**H1 — Workspace value.** At matched optimizer steps, ATRR-DRM improves mean
held-out cell accuracy or language-model loss over OptionLoop without active
tokens. OptionLoop is the key control; comparison only to dense DRM would
confound workspace value with the existing macro controller.

### Secondary

**H2 — Exact-solve value.** After sufficient continuation, ATRR-DRM improves
ARC pass@1, pass@2, or pass@32 solve coverage on at least two seeds without a
material smooth-metric regression.

**H3 — Nontrivial computation.** Learned pointers become less uniform or more
task-dependent, writes become nonzero, and opcode load does not collapse before
quality changes appear.

**H4 — Causal opcode value.** Forced-opcode interventions produce measurable,
repeatable per-task outcome differences. If no difference is found, opcode RL
is rejected.

**H5 — Demonstration dependence.** Gains shrink under support-vector shuffling,
support ablation, or a disjoint task cohort. A model that retains gains after
destroying task conditioning is not evidence for support-compiled active
programs.

## Data protocol

### Local development cohort

`data/arc1_smallest20_aug4` was produced by
`dataset/build_arc1_easy_eval_suite.py`. Selection uses demonstrations and
query inputs but not query solutions. The first run uses this existing cohort
rather than constructing toy tasks: the repository already has reliable
synthetic tensor mechanics tests, a pretrained width-256 DRM, and a small ARC
suite that exercises the real support encoder.

This is a development and task-adaptation screen, not a claim of broad ARC
generalization. Query answers are used only for evaluation. Model selection
must not use a later claimed test cohort.

The checked dataset metadata makes that boundary auditable. Its
`easy_suite_manifest.json` records 20 query-blind selected tasks, 73 support
pairs, 20 query outputs, and `used_for_selection: false` for the solutions
file. The converted train split contains the 73 demonstrations; the converted
test split contains the 20 queries. Preflight fails if these counts or flags
change.

### Confirmation cohorts

1. a disjoint query-blind ARC-AGI-1 training-task cohort;
2. seeds 43 and 44 with identical task order and optimizer settings;
3. the established 24-task easy cohort if the laptop pilot is positive; and
4. only then a larger checkpoint or ARC-AGI-2 development cohort.

No synthetic dataset is planned initially. A generated pointer/write
curriculum is allowed only if the real ARC mechanics fail to produce active
token gradients or the opcode intervention is uninterpretable. If added, it
must remain a mechanics pretraining stage and cannot count as ARC evidence.

## Preregistered arms

All arms load the same width-256 DRM checkpoint, see the same examples in the
same order, and use the same optimizer, learning-rate schedule, batch size,
EMA, evaluation seed, and step budget.

| Arm | Macro controller | Active tokens | Purpose |
| --- | --- | ---: | --- |
| D0 | none | 0 | dense continuation control |
| O1 | OptionLoop, two microsteps | 0 | matched routing control |
| A2 | OptionLoop, two microsteps | 4 | proposed ATRR-DRM |

Initial settings:

- source checkpoint:
  `checkpoints/arc1_smallest20_xs_10xexamples_seed42/w256_r4/step_5610`;
- global batch size 8;
- eight attention heads (matching the source checkpoint) and BF16 forward;
- AdamW-compatible existing optimizer path, LR `3e-4`, 25-step warmup;
- EMA `0.99` for the short screen;
- compilation disabled for transparent laptop mechanics;
- route rank 64; active-token pointer/write rank 32; and
- seed 42 first, followed by 43 and 44 only after promotion.

## Staged execution and gates

### P0 — Preflight (already complete)

- confirm CUDA and device memory;
- compose all three Hydra configs;
- run active-token, routed-controller, integration, and route-RL tests;
- verify bit-exact dense-to-active conversion;
- verify the write projection receives a task gradient at zero start;
- verify the runner will not train without `-Go`;
- compare all three resolved configs;
- verify the dense architecture matches the source checkpoint's saved config;
- hash the source checkpoint, complete dataset tree, selected code, configs,
  and protocol documents; and
- create an immutable `preflight_manifest.json` keyed by one experiment
  fingerprint.

Gate: all tests pass and no existing checkpoint/data file is mutated.

### P1 — Five-step smoke, three arms

Purpose: exercise real dataset loading, checkpoint conversion, forward/backward,
EMA writing, telemetry, and recovery on the local GPU.

Gate:

- finite loss and gradients;
- peak reserved memory below 7.2 GiB;
- all checkpoints and reports are readable;
- A2's write residual becomes nonzero after optimization begins; and
- no arm is less than 40% of D0 throughput at this mechanics stage.

### P2 — Matched 250-step pilot, seed 42

Run D0, O1, and A2 for exactly 250 fresh optimizer steps. Evaluate final EMA
checkpoints using the same test stream and candidate budget.

Primary comparison: A2 versus O1.  
Secondary comparisons: O1 versus D0 and A2 versus D0.

Promotion requires all of:

1. no numerical or systems failure;
2. A2 validation LM loss no worse than O1 by more than 1%, or cell accuracy no
   worse by more than 0.5 percentage points;
3. positive A2-minus-O1 movement in at least one primary smooth metric;
4. nonzero active-token write residual and finite pointer/opcode telemetry; and
5. no evidence that the metric gain is solely padding or diagnostic scaling.

Exact solve counts are reported but do not override a smooth-metric failure at
250 steps.

### P3 — Causal opcode screen

Evaluate the trained A2 checkpoint four times, forcing all active tokens to one
opcode. This is a coarse causal intervention, not yet a per-state oracle.

Promotion to a rotating single-site tournament requires:

- at least one task or smooth metric changes across forced opcodes;
- the difference repeats under a second evaluation seed or seed-43 model; and
- the effect is not explained only by differing compute or a broken write path.

If forced opcodes are equivalent, do not implement opcode RL. Continue only as
a differentiable active-workspace study or stop the branch.

### P4 — Replication and disjoint confirmation

Repeat P2 with seeds 43 and 44. Use paired per-task results and a query-blind
disjoint cohort. Promotion requires the direction of A2 versus O1 to agree on
at least two of three seeds and not reverse materially on the disjoint cohort.

### P5 — Route demonstrations and imitation

Only after a positive causal screen:

1. cache one active-token decision site and its pre-action state;
2. replay the four opcodes under a shared stochastic stream;
3. record centered terminal-loss and exact-verifier margins;
4. train an opcode value head and behavior-clone positive-margin actions; and
5. report oracle gain, winner margin, winner predictability, and added cost.

### P6 — On-policy refinement

Only after P5 shows a nonzero, predictable oracle gap, extend the stateless
controller uniforms to opcode actions and train with group-relative advantages.
Rewards are:

\[
R = R_{\text{ARC}}
  + \beta\,\Delta L_{\text{support/query}}
  - \mathbf 1[R_{\text{ARC}}\ge\tau]\lambda_C C/C_0
  - \lambda_I I_{\text{invalid}}.
\]

Compute cost is success-gated so immediate halting is not rewarded before the
model solves the task. Macro route, termination, and opcode likelihoods remain
separate diagnostic terms. Singleton puzzle groups are excluded from the actor
loss, as in the existing DRM RL path.

### P7 — Scale and paper evaluation

Promote only a replicated mechanism to width 512 and the established 24-task
suite. Freeze the architecture and hyperparameters before final cohorts. Run
paired baselines, report all seeds, and preserve raw manifests, code hashes,
checkpoints, evaluation outputs, and negative results.

## Measurements

### Task quality

- per-cell accuracy and LM loss;
- exact pass@1, pass@2, pass@5, pass@10, and pass@32;
- unique task solves by arm;
- per-task paired loss differences; and
- support-shuffle and support-removal effects.

### Routing and active-token behavior

- macro option load, argmax load, entropy, margin, termination, and depth;
- active opcode load and entropy;
- operand-pointer entropy;
- write and halt rates;
- private token update RMS and committed residual RMS;
- forced-opcode deltas; and
- later, oracle margin and policy recovery.

### Systems

- examples/second and optimizer steps/second;
- peak allocated and reserved VRAM;
- trainable and total parameters;
- checkpoint size; and
- evaluation views/second.

## Statistical analysis

The unit of generalization is the ARC task, not an augmented view. Report
paired per-task differences. For smooth metrics, use a task-level paired
bootstrap with seed as a second replication axis. For exact solves, report the
full 2x2 paired table and an exact McNemar test when sample size permits. With
20–24 tasks, confidence intervals will be wide; avoid claims based on a single
solve difference.

No hyperparameter is chosen using the disjoint confirmation cohort. Every arm,
seed, failed run, and post hoc deviation remains in the experiment ledger.

## Local commands after authorization

From `drm/DenoisingRecursionModels`:

```powershell
# Read-only/code-verification preflight; already passed.
powershell -ExecutionPolicy Bypass -File scripts/run_active_token_router_local.ps1 `
  -Phase preflight

# After the user replies Go:
powershell -ExecutionPolicy Bypass -File scripts/run_active_token_router_local.ps1 `
  -Phase smoke -Go

powershell -ExecutionPolicy Bypass -File scripts/run_active_token_router_local.ps1 `
  -Phase pilot -Go

powershell -ExecutionPolicy Bypass -File scripts/run_active_token_router_local.ps1 `
  -Phase evaluate -Go

powershell -ExecutionPolicy Bypass -File scripts/run_active_token_router_local.ps1 `
  -Phase oracle -Go
```

The runner is restart-conservative: it reuses a completed report but refuses to
silently overwrite a nonempty incomplete run directory.

After any phase, regenerate the non-decisional result ledger with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_active_token_router_local.ps1 `
  -Phase summarize
```

The first authorized invocation writes `authorization_record.json`. The
summary tool writes `experiment_summary.json` and `experiment_summary.md`,
including all discovered training reports, evaluation metrics, forced-opcode
runs, and A2-minus-O1 deltas. It deliberately does not make a promotion
decision; task-level evidence and the preregistered gates remain authoritative.

## Code map

- `models/active_token_workspace.py`: typed token state, pointers, opcodes,
  private updates, zero-start writes, telemetry, and forced-opcode controls.
- `models/routed_loop_controller.py`: persistence across microsteps and
  integration with OptionLoop/adaptive/branching modes.
- `models/recursive_reasoning/rm.py`: configuration, validation, model wiring,
  and telemetry aggregation.
- `models/losses.py`: weighted training metrics.
- `configs/arch/drm_support_w256_c4_option_critic.yaml`: O1 architecture.
- `configs/arch/drm_support_w256_c4_active_token_router.yaml`: A2 architecture.
- `configs/cfg_local_arc1_smallest20_support_w256_*_eval.yaml`: matched local
  experiment configs.
- `scripts/run_active_token_router_local.ps1`: gated local orchestration.
- `scripts/active_token_experiment_manifest.py`: fail-closed config/data/source
  validation and immutable experiment fingerprinting.
- `scripts/summarize_active_token_experiment.py`: generated JSON/Markdown run
  ledger and matched primary contrasts.
- `scripts/summarize_active_token_multiseed.py`: hierarchical seed/task
  bootstrap, cross-seed table, and registered replication decision.
- `tests/test_active_token_workspace.py`: mechanics and gradient tests.
- `tests/test_active_token_experiment_manifest.py` and
  `tests/test_summarize_active_token_experiment.py`: reproducibility-tool tests.
- `docs/papers/active_token_recurrent_router_arc.md`: publication manuscript.

## Stop conditions

Stop or redesign the branch if any of the following persists after one
documented corrective attempt:

- A2 has no nonzero write residual;
- A2 is consistently worse than O1 on smooth metrics at matched steps;
- opcodes are counterfactually equivalent;
- the model improves equally after support conditioning is destroyed;
- gains occur only through candidate count or compute mismatch; or
- local overhead makes the experiment impractical on 8 GiB without changing
  the scientific comparison.

Negative results are publishable: a well-controlled finding that explicit
active tokens add no value beyond OptionLoop would sharply constrain the
broader hypothesis.

## Execution record (2026-08-09)

The user's `Go` authorization was received and recorded before any training.
The five-step smoke, 250-step pilot, final-EMA evaluation, global forced-opcode
screen, second evaluation random seed, and independent training seeds 43 and
44 all completed on the local RTX 4070 Laptop GPU. Every arm remained finite
and A2 stayed within the 8 GiB memory limit.

The primary A2-minus-O1 LM-loss deltas were -0.049069 (seed 42), +0.060021
(seed 43), and +0.004503 (seed 44), where negative is favorable. The respective
cell-accuracy deltas were +0.008543, -0.014426, and -0.008435. Only one of three
seeds favored A2, so the registered two-of-three replication gate failed. The
hierarchical seed/task bootstrap estimated a mean LM-loss delta of +0.005152
with a 95% interval of [-0.060959, +0.072904]. The decision is to **stop the
current A2 configuration** and not begin opcode reinforcement learning.

A2 wrote nonzero residuals in all three seeds. On seed 42, forced `WRITE`
changed terminal loss relative to the identical `READ`/`COMPARE`/`HALT`
no-write interventions, and its adverse direction repeated under a second
evaluation seed. The interface is therefore causally live but presently
harmful. Opcode entropy remained essentially log(4), providing no evidence of
a learned discrete program.

Deviations and unexecuted stages are explicit:

- paired task-level LM losses were saved, but per-task cell accuracies were not;
- the implemented exact candidate schedule is pass@1/2/4/8/16/32 rather than
  the initially worded pass@1/2/5/10/32;
- support ablation, disjoint confirmation, search, imitation, and policy
  gradient were stopped by the earlier registered gate; and
- a Colab Tesla T4 was verified and a portable bundle prepared, but browser
  file upload requires the user to enable extension access to file URLs. No
  Colab training result is mixed with the local runs.

Primary artifacts are the three per-seed `experiment_summary.json` ledgers and
`results/active_token_router_multiseed_20260809.{json,md}`. The next admissible
research branch is a conservative no-write-default gate. It must first show
positive same-state write-oracle coverage and repeatable action margins before
imitation or reinforcement learning is authorized by this program.
