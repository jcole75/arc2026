# R59: second-answer acceptance audit repair

Completed September 24 05:34 UTC: **8/50**, versus the reused first-answer control
**9/50**, with **zero incremental second-slot solves**. See
[the result and phase diagnosis](arc2_second_answer_r59_result_20260924.md).
The launch observations below are historical.

R59 replaces the failed R58 attempt in a new directory:
`/lambda/nfs/east-3/arc2026-drm/runs/arc2_second_answer_r59_20260924`.
Service: `arc2-second-answer-r59-20260924.service`.
It retains the exact optional second-answer policy described in
`arc2_second_answer_r58_20260924.md`. R57 selected the external-board control
at 9.04551 exact outputs/hour versus inline 6.03677. No training occurs here.

## R58 diagnosis

R58's native canary completed two isolated solver phases in 45.24 seconds.
Both wrote real training-verified solvers. The original first-record SHA256 and
first solver bytes were unchanged. Seven completed requests and thirteen native
tools were captured across the phases (three/six first; four/seven second).
Two interrupted captures remain incomplete token accounting.

The scheduler adds `endpoint` and `fallback_priority` after the evaluator returns.
Those two new metadata fields were absent in the earlier `FIRST_ANSWER.json`.
The audit incorrectly compared the whole dictionaries and reported overwritten
answer evidence. This was a checker defect. It stopped R58 before any holdout
request; its original failed STATUS, canary, captures and bundle are preserved.

R59 separately validates those added fields: endpoint must equal the recorded
first-phase endpoint and priority must be a nonnegative integer. All answer,
source, prompt and execution evidence remains immutable. It also strengthens
the settings comparison, permitting only the explicit phase configuration fields
to be added. Unknown record changes, wrong endpoint, altered first settings,
source, outputs, labels or prompt still fail.

## Frozen evidence

- R59 bundle SHA256:
  `6be5744b0291768eebdb985f6b8629404063fc2b48e9601db295f43c6bef3c72`.
- Same evaluator SHA256 as R58:
  `00b8914da487699fcae1ba98b593997795457cd4d350cd95bd0da4509d338fcc`.
- Exactly three changed files from R58: manifest, audit module, and controller's
  owned container-name prefix. No prompt, model, sampling or budget change.
- Twenty local phase/audit tests passed; eleven tests used the exact frozen
  scheduler, evaluator and audit modules. The regression now calls the real
  scheduler, including its post-worker metadata, not just the evaluator.
- Remote `R58_CPU_REPLAY.json` applies the repaired check to R58's original
  records and actual HTTP captures. Both phases pass record, source, label
  isolation, prompt, native-tool and sampling checks. R58's failed status is
  not rewritten. Replay made zero new GPU requests.

R59 still requires a fresh native two-phase canary under its own frozen bundle
before admitting holdout30. CPU replay is not a substitute for that gate. Its
one-hour clock includes startup, native gates, evaluation and cleanup. The
selected one-answer external-board control is explicitly reused. Read
`work/compare/second/ACCEPTANCE.json` and live request/GPU receipts for actual
launch acceptance, then await the final result before interpreting efficacy.

## Native acceptance and launch

At about04:37:28 UTC, R59 passed its fresh native two-phase gate and admitted
holdout30. First phase: three completed requests, seven native tools, a written
and training-verified solver. Second phase: five completed requests, nine native
tools, another written and training-verified solver. Exact source-only prompt,
isolation and immutable-first-answer checks passed. One interrupted first-phase
capture remains incomplete usage accounting.

The panel's `second/eval/LAUNCH_VERIFIED.json` subsequently recorded 65 request
files, 50 completed requests, 95 native tools, the exact base-model route and
GPU utilization 100%. This verifies actual evaluation work; the efficacy score
remains pending.

## Dashboard missed-completion repair

R58 began so soon after R57 completed that the live-only collector missed R57's
terminal status, leaving its six solves labelled as running. The collector now
fetches a missed older terminal snapshot once and then records it as synchronized.
This uses the final comparison status rather than inferring acceptance from two
charged arm scores. The active experiment remains current and archived full
traces remain on disk. Seventeen dashboard tests passed, including successor
transition and failed-final-check regressions. After restarting only the local
collector, R57 is complete at 9/50 reused versus 6/50 inline, R58 remains failed,
and R59 remains active. No frozen experiment code changed.
