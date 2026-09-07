# Kaggle submission 55950598 postmortem

## Terminal result

- Reference: `55950598`
- Description: `NVARC93K_OPENCODE_SJF_L4X4_20260901`
- Submitted: `2026-09-02 00:31:13Z`
- Terminal status: `SubmissionStatus.COMPLETE`
- Public score: `20.28`
- Private score: not returned

The score is materially below the recent NVARC-based range and rejects this
deployment.  It must not be interpreted as evidence that OpenCode improved the
Kaggle ensemble.

## What the scored rerun can and cannot prove

Kaggle does not expose logs or task IDs from the hidden competition rerun.  The
downloadable kernel output is the intentionally fast visible run: it wrote a
structurally complete 120-task/172-query placeholder submission without starting
NVARC or OpenCode.  That visible artifact did not produce the leaderboard score.

The hidden-safe code path selects `arc-agi_test_challenges.json`, runs NVARC,
classifies only structurally empty slots, and lets OpenCode fill holes.  The
merge implementation revalidates and hash-compares every retained NVARC slot.
Its focused test suite passes 23/23.  Therefore there is no current code evidence
that OpenCode overwrote a retained primary candidate.  Hidden logs are unavailable,
so whether OpenCode started cleanly or how many holes it filled is unknowable.

## Correct primary provenance

The appropriate comparison is the standalone NVARC93K submission, not the
later NVARC+DRM time split:

- Reference `55728713`, kernel version 3, scored `28.61` public.
- Exact notebook SHA-256:
  `8b06c5ab5626c93345f58f972d06493fb3c95db0725f23a7f2b5949bf5cf22a8`.
- Effective settings were 32 training augmentations, 16 inference prompts,
  16 kgmon rescore prompts, `KGMON_RESCORING_MODE="both"`, singleton task
  groups, 1,320 seconds per task, and lexicographic task order.
- Its code allowed NVARC the complete 12-hour job, less its 10-minute shutdown
  margin. It did not impose a six-hour primary cutoff.

The user-provided Kaggle clone is excellent provenance but is not byte-identical
to the scored version. Clone SHA-256
`4cb3600c2111904711e49da55e712e1d9ce5f26cb9e866b02f25d0dd4b6f579d`
differs in one effective line: it uses one rescore permutation pass (8 prompts)
instead of the scored version's two passes (16 prompts). It has no independent
score, so the scored two-pass value is the correct baseline.

## Root deployment errors

The candidate was incorrectly described as preserving the proven primary while
only reassigning the old secondary reserve.  It did not preserve the proven
primary's time budget:

| Notebook | Primary allocation | Safety-adjusted maximum work window |
| --- | ---: | ---: |
| Scored NVARC-only ref 55728713 | 12h00m | about 11h50m |
| Submission 55950598 | 6h15m | about 6h05m |

The new notebook imposed a primary deadline 5h45m earlier than the scored
NVARC-only source. Historical runs may often finish much sooner than 11h50m,
but that is different from forcing termination at 6h05m. The removed time was
reserved for an actual-L4 OpenCode path that had not passed a positive corrected
L4 quality/runtime gate.

It also reduced kgmon rescoring from the scored 16 prompts per candidate grid
to 8. This was another unvalidated primary change, not a fallback-only change.

The scheduling change compounded the budget error.  NVARC tasks were admitted
in descending visible-size LPT order.  Frozen retrospective evidence had already
established two different policies:

- LPT minimizes the final four-worker tail only when every primary task finishes.
- SPT/SJF maximizes completed tasks and early official points under a cutoff.

The 6h05m work window did not guarantee full primary completion, so the notebook
used the all-tasks-finish policy in the deadline-cutoff regime.  On the frozen
ARC-1.5 hard30 simulation, at a 1,200-second cutoff visible SPT completed 24 tasks
for 19 points while visible LPT completed 13 tasks for 10 points.  The simulation
is not a hidden-score estimate, but it proves the direction of the scheduling
mistake under incomplete coverage.

## Interpretation

`20.28` is best treated as the score of a prematurely timeboxed,
lower-rescore, long-job-first NVARC primary plus whatever limited or zero
additive contribution the hidden OpenCode stage produced. The result does not
isolate the components, but it proves the whole deployment failed to repay the
primary quality and coverage sacrificed to it.

## Corrective deployment rules

1. Do not resubmit reference `55950598` and do not reuse this time split.
2. Restore the exact scored NVARC effective settings and ordering as the
   baseline. Evaluate SPT/SJF separately rather than silently changing the
   primary.
3. Give NVARC the full shared deadline. Start a secondary only after NVARC
   returns naturally and only when explicit placeholder slots and enough
   residual time both exist.
4. Do not allocate a multi-hour Kaggle OpenCode reserve from GH200 timing alone.
5. Require a positive actual-L4 end-to-end gate, including server startup,
   completed tasks, official points, and solves/hour, before reserving time.
6. Preserve every valid NVARC slot byte-for-byte. A secondary may consume only
   a measured surplus or time whose expected additive points exceed the primary's
   measured marginal points.
7. Keep the next notebook unpushed until its complete time-budget frontier and
   hidden-safe branch are independently audited.
