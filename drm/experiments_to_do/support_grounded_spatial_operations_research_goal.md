# Proposed ongoing research goal: support-grounded spatial operations

**Status:** completed on 2026-08-10; recovery gate failed and program stopped  
**Compute envelope:** local RTX 4070 Laptop GPU first; Colab replay second  
**Locked positive baseline:** `support_role_terminal_20260810_v2`  

## Motivation

Support-only color-role binding recovered held-out roles and improved frozen-DRM
terminal predictions in 3/3 seeds. The improvement used one scalar terminal
prior with every active opcode forced to `HALT`; it did not establish spatial
grounding, selective recurrent writes, multi-step execution, or exact ARC
solving. The next uncertainty is whether equally explicit support supervision
can ground *where* an operation applies before any reinforcement learning is
considered.

## Goal

Determine whether color-permutation-equivariant, support-derived spatial roles
can bind task-local source regions, target regions, and changed components into
the frozen factorized position/value workspace and yield stable selective
`READ`/`COMPARE`/`WRITE` utility on unseen ARC structural families.

## Authorized program after `Go`

1. Freeze all current manifests, outcomes, source checkpoints, binders, and the
   37-task terminal validation cohort as locked evidence.
2. Before optimization, construct a new eligible ARC-AGI-1 training-task pool
   excluding every task used by prior small cohorts and by the 106-task role
   study. Admit only support-derived spatial labels whose source mask, target
   mask, component identity, displacement, or correspondence is unambiguous
   without inspecting the held-out output for inclusion.
3. Register a whole-family train/validation split, label-coverage floors,
   exact task IDs, three seeds, model interfaces, negative controls, metrics,
   and stop rules before model training.
4. Train a color-equivariant spatial binder into the frozen 64-dimensional
   position channel while retaining the successful frozen color-role binder.
   Require held-out mask/component/displacement recovery, family-stratum
   floors, permutation/translation audits where applicable, and exact freezing
   in at least two of three seeds.
5. Only after that gate passes, register a conservative selective-operation
   screen with zero-start writes and matched controls: terminal role prior only,
   spatial binder with all opcodes `HALT`, position-scrambled binder, and the
   candidate selective typed workspace. Train adapters first; keep the DRM and
   synthetic cores frozen.
6. Require at least two of three seeds to improve both LM loss and cell
   accuracy over every matched control, with a nonzero selective-operation rate,
   localized residuals, and exact tensor audits. Exact solves remain secondary
   at this scale but must be reported.
7. Stop before reinforcement learning unless counterfactual forced-action tests
   additionally show positive action value on held-out families. Any RL stage,
   full-model fine-tuning, or sealed-cohort evaluation requires another goal
   and another explicit `Go`.
8. Publish the outcome, including failures, task ledgers, checkpoints,
   per-example outputs, source snapshots, tests, and a portable Colab replay.

## Falsification and stop rules

- Stop as an ontology failure if new task-family-disjoint data cannot meet the
  preregistered coverage floors without ambiguous or outcome-dependent labels.
- Stop before ARC transfer if fewer than two of three seeds pass the complete
  spatial-recovery conjunction.
- Stop before action-value testing if fewer than two of three selective-operation
  seeds beat all registered controls on both smooth metrics.
- Stop before RL if causal forced-action value is nonpositive or unstable.
- Do not revise labels, family membership, thresholds, controls, or interfaces
  after validation outcomes are observed under this authorization.

## Completed outcome

The authorized spatial-recovery screen ran under an immutable manifest on the
local GPU. All three seeds failed the complete recovery conjunction, primarily
on component-size-weighted mask IoU and frozen-bottleneck position accuracy.
The conditional selective-operation branch was therefore not registered or
executed. No RL, full-model fine-tuning, forced-action testing, sealed-cohort
evaluation, or outcome-dependent retuning occurred.
