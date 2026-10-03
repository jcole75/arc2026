# R58: optional second executable answer

R58 is **failed and preserved**, superseded by R59. Its native two-phase canary
delivered both training-verified solvers, but the evidence checker rejected two
post-worker scheduler metadata fields. No holdout request ran. The original
STATUS remains failed; see `arc2_second_answer_r59_20260924.md` for the diagnosis
and repair. The following records its original queued plan. Its user service is
`arc2-second-answer-r58-20260924.service`; remote root is
`/lambda/nfs/east-3/arc2026-drm/runs/arc2_second_answer_r58_20260924`.
`work/QUEUE_STATUS.json` and `DISPATCH_RECEIPT.json` distinguish the waiting
controller from GPU execution. At 03:56 UTC, R57 remained the only GPU engine.

The controller waits for R57's successful original result and service exit,
then checks exclusive GPU ownership. A failed parent or new GPU owner stops
the queue. It selects the higher observed exact top2 outputs per fully charged
hour between R56's reused external base and R57's inline arm. Ties retain the
external control. This selects a provisional policy from one seed; it does not
establish a universally best presentation. The selection and all source hashes
are written before model launch.

Only the optional second executable phase changes. The selected one-answer arm
is explicitly reused; no new full control is run. Same unmodified base, loaded
but unapplied matching LoRA export, server command, date, tools, prompts,
sampling, rescue, compaction, seed, c15 queue, panel, and total one-hour clock.
The phase reserves at most 25% of a task's original allowance, capped at 180
seconds, and cannot extend the original task or global deadline. It may be
skipped entirely with `--no-second-answer-phase` or maximum seconds zero.

The exact new frozen evaluator must first pass a native two-phase canary:
actual generation and tools in both workspaces, two real training-verified
solvers, host-query isolation, unchanged first answer and source, and exact
captured prompts. Duplicate predictions on this sanity case are allowed;
second-slot promotion still requires a distinct training-verified prediction.
The canary is excluded from efficacy scoring and charged to the treatment's
hour. A failed gate stops before holdout30; it is never bypassed.

Both first and second records are audited. Every second initial user message
must equal the selected task prompt plus the previous solver source and the
fixed alternative-hypothesis instruction, with the observed OpenCode wrapper.
No host query prediction or label is added. The first record bytes, solver
source, prompt, stages and attempt1 are checked after phase two. Phase errors
are explicit. Per-phase coverage, observed tokens, first-only/second-only
scores and incremental second-slot solves are retained. Missing or interrupted
token accounting remains unknown, not zero.

## Frozen implementation and CPU evidence

- Parent: exact R57 bundle, SHA256
  `0adbdc66dbdc50539ac6cf0ff4e1c0bd10a69c7698856b59f919aede20323959`.
- R58 bundle SHA256:
  `818891bf4cdf7e5ff3d84422e81b95c874626cfd743e3a6c8884c7d35e241a65`.
- Evaluator SHA256:
  `00b8914da487699fcae1ba98b593997795457cd4d350cd95bd0da4509d338fcc`.
- Local bundle/evidence:
  `/media/jcole75/8T/arc2026-runs/arc2_second_answer_r58_20260924_prepared`.
- Builder: `scripts/prepare_arc2_second_answer_comparison_20260924.py`.
- Controller: `scripts/run_arc2_second_answer_comparison_20260924.py`.
- Audit: `scripts/rlvr_second_answer_audit.py`.

124 local focused tests passed, including prompt/policy, phase budget and
integration, isolation, immutable first answers, corrupted-receipt rejection,
capture, scoring, and dashboard labels. Another 11 tests executed the exact
frozen evaluator/audit modules. Remote CPU preflight verified every file,
the control's 30 initial task messages and original canary; it made zero model
requests. `CPU_PREFLIGHT.json` is CPU evidence, not GPU acceptance.

Preparation found and repaired a short-window recursion in the unlaunched
optional module: the fallback now clears the phase flag before calling the
ordinary evaluator. A real-evaluator regression verifies one stage and no
rounded-up time on a 90-second allowance. R57 never contained this module.

## Follow-up

Inspect `work/compare/second/ACCEPTANCE.json` and the two-phase capture before
calling the new policy accepted. Each native harness writes
`LAUNCH_VERIFIED.json` only after completed model requests, native tools, fresh
captures and measured positive GPU utilization. Report final full-denominator
top1/top2, incremental second-slot solves, paired gains/losses, coverage, errors,
tokens and fully charged solves/hour. Do not call a waiting service a GPU run.

If the second phase is selected for RL, both trajectories must be replayed with
the actual presentation, sampling/backend and reward contract. Start a pristine
adapter, prove a real full-context update changes served logits and the next
rollout, then at most eight pilot updates before a fresh matched holdout30
evaluation. Do not resume R29's invalid optimizer lineage. No Kaggle launch is
authorized by this optional-runner support.
