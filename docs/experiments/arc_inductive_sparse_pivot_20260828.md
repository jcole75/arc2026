# Sparse inductive-code pivot after the Qwen3.8 queue (2026-08-28)

## Decision

Use the remaining Qwen3.8 control and AIRV8 queue as frozen evidence, then move
experimental GH200 capacity to compact inductive-code candidates.  Do not
replace the Qwen3.8 production default until a candidate passes a disjoint-half
confirmation.

The primary objective is two-dimensional:

1. fully solved ARC tasks per accelerator-hour; and
2. total fully solved ARC tasks.

Official fractional task-macro top-1/top-2 and the strict no-test-execution
diagnostic remain required.  Token throughput is only an explanatory runtime
metric and never a promotion metric by itself.

## Frozen controls

- Qwen3.8-27B NVFP4, xhigh, pre32K, c8, first holdout15:
  7 fully solved tasks, 9.0 official points, 5.5 strict points, 15,694.5 s
  orchestrator wall, or 1.606 fully solved tasks/hour.
- Qwen3.8-27B NVFP4, xhigh code-only, pre32K, c8, disjoint holdout15:
  5 fully solved tasks, 6.0 official=strict points, 6,330.9 s wall, or
  2.843 fully solved tasks/hour.  The independent protocol audit checked all
  15 isolated workspaces and found zero successful forbidden accesses.
- The full30 production default remains the earlier Qwen3.8 c8/pre32K result:
  13 fully solved tasks, 15.1667 official points, 13.1667 strict points.

Completion-order and task-difficulty differences make solves/hour meaningful
only on the same frozen task list.  First-half and second-half rates must not be
compared as though they were matched.

## Candidate screens

The model snapshots are pinned on shared NFS and enumerated by
`SNAPSHOT_COMPLETE.json`:

- `Qwen/Qwen3-Coder-30B-A3B-Instruct` revision
  `b2cff646eb4bb1d68355c01b18ae02e7cf42d120` on GH200A;
- `Qwen/Qwen3.6-35B-A3B` revision
  `995ad96eacd98c81ed38be0c5b274b04031597b0` on GH200B.

Each initial screen uses the same first holdout15 task list, one shared
executable solver per task, filesystem and network isolation, and deferred
host-only scoring.  Runtime settings are:

- 16,384-token maximum context;
- 8 concurrent task sequences;
- 16,384 maximum batched tokens;
- 8,192 model-output limit;
- thinking disabled in the server chat template;
- prefix caching disabled;
- speculative decoding disabled;
- code-only, tool-first OpenCode stage;
- 3,600-second per-task upper bound.

This first screen separates model quality from MTP or DFlash acceleration.
Speculative decoding is tested only after a model produces valid exact solves.

## Promotion logic

There are two possible roles.

### Direct replacement

A candidate must Pareto-match the Qwen3.8 control on the exact same 15 tasks:

- at least 7 fully solved tasks; and
- at least 1.606 fully solved tasks/hour; and
- no regression in strict exact-task coverage; and
- a clean independent protocol audit.

It then runs the disjoint second holdout15 before any production change.

### Fast candidate stage before xhigh

A lower-quality but faster model can continue only if the first screen produces
at least 2 fully solved tasks in at most 2 hours.  The next experiment uses four
independent D4 views, inverse-projects every answer, and accepts a candidate
only with at least 3-of-4 agreement.  Unaccepted tasks escalate to Qwen3.8
xhigh.

The cascade is promoted only when the disjoint-half result satisfies both:

- total fully solved tasks are no lower than xhigh alone; and
- measured candidate-stage wall plus measured xhigh escalation wall is lower
  than xhigh alone.

Agreement and training verification are label-free routing signals.  Holdout
solution labels may score and select an experiment after it is terminal, but
they must never enter a model workspace or a per-task routing decision.

## Operations

`scripts/transition_gh200_airv8_to_sparse_inductive_screen_20260828.sh` is
queued as a guarded system service on both hosts.  It waits for the exact AIRV8
predecessor, independently audits all 15 tasks / 25 queries / 200 rollouts,
validates every pinned model file, preserves the exact Qwen3.8 container, and
only then swaps the model.  Any load, health, probe, evaluator, protocol, or
scoring failure automatically restores the preserved Qwen3.8 container.
