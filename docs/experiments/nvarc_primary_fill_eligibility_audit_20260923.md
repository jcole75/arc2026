# NVARC primary/fill eligibility and early completion audit — 2026-09-23

The new submitted version scored **28.89**, versus **27.22** previously. Two
reproducible recovery defects remain in that submitted version. Neither the
score nor the user's observation of completion before nine hours establishes
whether the hidden run encountered either defect or used the lower-LR phase.

## Exact submitted code and evidence limits

- Submission reference **56479620**, COMPLETE, submitted 2026-09-23 02:09:34 UTC.
- Submitted version **4**, script version **352006800**, of
  [NVARC93K primary/fill](https://www.kaggle.com/code/jcole75/nvarc93k-5e5-primary-2e5-unattempted-fill-20260921?scriptVersionId=352006800).
- The live GetKernel metadata reports `currentVersionNumber=4`. Its notebook's
  cell sources are identical to our uploaded version 3 and the 20260922 builder
  used for the reproduction tests. The submitted source was not silently
  replaced by a different LR policy.
- Pulled notebook SHA-256:
  `78e796181df6151a52f451a0a28ae3ed4921c2c49bfc752a8c7b7476a05288ed`.
- The output endpoint currently exposes only a canceled visible startup session
  with `runtime_compat.py` and a roughly nine-second initialization log. This is
  not evidence about the scored hidden run. In the installed Kaggle CLI,
  `kernels output owner/slug/4` parses a version but does not include it in the
  output request; the directory named `visible_v4` therefore is **not a
  version-4-specific artifact**. Do not interpret it as one.
- The submissions API exposes no hidden phase receipt or exact execution
  duration. The less-than-nine-hour observation comes from the user.

The API response, notebook, extracted submitted modules, and test results are
preserved under `eval_out/nvarc_primary_fill_reaudit_20260923/`.

## What makes a task eligible

Submitted `starter.py:127-151` loads committed primary artifacts through the
same decoder used by the merger. It collects base keys such as `task_0` and
`task_1`. A task is eligible if **any expected test row has no valid decoded
prediction**. The code does not inspect answers or correctness.

| Primary state | Lower-LR eligibility |
| --- | --- |
| No output file, empty list, unreadable/corrupt file | Eligible |
| Only `.tmp.<pid>` artifacts or invalid grids | Eligible |
| Three test rows with only row 0 predicted | Eligible; rows 1 and 2 are missing |
| One valid guess for every test row | Ineligible |
| Every row has a guess, but generation timed out before all augmentations | Ineligible |
| Every row has guesses that happen to be wrong | Ineligible; correctness is unavailable |

The valid-grid check requires a nonempty rectangular integer grid, each dimension
at most 30, with colors 0–9. It does not require two distinct candidates, completed
rescoring, all 16 inference augmentations, or a successful task-completion marker.
An actual decoded `[[0]]` remains a legal candidate: shape or content cannot be
rejected merely because it resembles the submission placeholder.

The filename/index checks behave correctly in the tested cases, including
multiple test rows. A decoded file does not need to represent a correct answer
to exclude its row. If every row has a prediction, the run exits after primary
even with hours unused. This implements the previous missing-answer-only policy.
The merger likewise preserves both primary slots for an already-covered row;
enabling extra low-LR generation alone would not make those new predictions
appear in the final submission.

## Confirmed recovery defects and local repairs

### 1. A primary process failure bypasses recovery and can appear successful

`starter.py:121-126` lets an exception from `mp.spawn(..., join=True)` escape.
Consequently the lower-LR scheduling code is never reached. Separately,
`run_all.py:54-65` only prints the nonzero child exit, rebuilds a partial
submission, and returns successfully. The hidden final coverage check requires
only one real output, so a partial scored submission can still finish normally.

CPU fault injection reproduces both behaviors with the submitted functions:
the primary worker crashes after writing partial predictions, no lower-LR
worker starts, and the outer coordinator does not return a failure status.

The local repair catches phase failures after the spawn machinery has joined
or terminated siblings, preserves their committed predictions, and attempts
the missing rows when time remains. Atomic phase/runtime receipts record
failures. Public acceptance reports failures explicitly; hidden reruns retain
the best available partial submission and record degraded status.

This covers failures escaping the worker process. Ordinary task exceptions are
already caught inside `worker`, which continues to other queued tasks. A task
exception with no saved prediction becomes eligible for fill; an exception after
a prediction for every row still counts as covered under the retained policy.

### 2. Partial multi-test recovery repeats already-covered rows first

Eligibility selects entire task IDs, while `arc_solver.py:604-611` splits and
generates every test row again. Its ordered inference batches process row 0
before row 1. If only row 1 is missing, the lower-LR phase can spend its task
budget regenerating row 0; the merger subsequently discards that repeated row
because the primary already has a prediction for it.

The local repair passes an explicit missing-row set to the spawned workers and
filters after `split_multi_replies`, before inference augmentation. Original row
indices remain intact: requesting rows 1 and 2 produces `task_1` and `task_2`,
not renumbered rows 0 and 1. TTT still uses the full task's training pairs.

## Other mechanisms checked

- The hidden branch selects the test challenge file and bypasses the four-task
  visible filter. The 30-minute public budget is not used in that code branch.
- The nominal hidden budget is 12 hours minus the existing ten-minute reserve;
  the task budget is 22 minutes. A DFS batch also has a nine-minute local cap.
  These are ceilings, not minimum runtime requirements.
- Both phases share one deadline. Fill can be skipped for lack of remaining
  time; no time is reserved specifically for it. That alone does not explain
  completion with hours remaining.
- Missing tasks receive one lower-LR attempt. There is no outer retry loop that
  consumes all remaining time until every row has predictions.
- Primary and lower-LR output directories are distinct. The latest tests still
  verify primary preservation, actual lower-LR fill, and rejection of temporary,
  empty, corrupt, malformed and unrelated result files.
- A single candidate is enough for row coverage. It does not guarantee two
  useful official attempts; lower LR does not currently fill a spare candidate
  slot on that row. Changing this would be a separate selection policy.
- A four-task public smoke with primary predictions for all five test rows cannot
  establish that recovery works. A future bounded GPU acceptance run should leave
  one row without a primary artifact, then verify correct lower-LR routing and
  preserved primary rows. This would be a control-flow test, not score evidence.

## Validation and deliverables

The local candidate is
`notebooks/nvarc93k-primary-fill-recovery-20260923.ipynb`, generated by
`scripts/create_nvarc93k_primary_fill_recovery_20260923.py`. The submitted source
and previous builder remain preserved. All notebook code cells compile.

Command:

```sh
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q \
  tests/test_nvarc_primary_fill_recovery_20260923.py \
  tests/test_nvarc_primary_fill_audit_20260922.py \
  --junitxml=eval_out/nvarc_primary_fill_reaudit_20260923/tests.xml
```

**26 passed in 1.49 seconds.** Tests include the submitted failure reproductions,
phase recovery, budget and all-covered skip reasons, multi-test row identity,
target propagation through the worker wrapper, primary-preserving merge,
coordinator failure reporting, hidden partial-answer preservation, and the
previous deadline, artifact-loss and attention-mask regression checks. Model
execution is mocked; numerical attention checks use CPU tensors.

No new GPU run, upload, or competition submission was made during this audit.
The new candidate has not passed GPU acceptance. The existing hidden run's exact
lower-LR participation and the causal explanation of its runtime remain unknown.

If the desired policy is to use spare time for new low-LR guesses on tasks that
already have predictions, both eligibility and candidate selection must change.
That is a different experiment from missing-answer recovery and should be tested
under the same total runtime budget without using evaluation labels to route tasks.


## Authorized upload after audit — version 5

Uploaded the tested recovery candidate to the same Kaggle target as **version 5**
on 2026-09-23 at the user's request. A fresh API pull confirms current version 5,
exact exported source, private/offline configuration, and NvidiaL4/nvidiaL4. The
prior Docker image and input dependencies are preserved. Public validation is
RUNNING with four tasks/five test outputs and a 30-minute session cap; GPU
acceptance remains pending. Hidden configuration retains its 12-hour budget
and ten-minute finalization reserve. No competition submission was made.

The upload used the unchanged candidate that passed 26 tests; the pulled notebook
matches the export after normalizing Kaggle's source-string representation.
Upload evidence: `eval_out/nvarc_primary_fill_reaudit_20260923/upload_v5_receipt.json`
and `uploaded_v5/`.

## Version 5 public results and follow-up validation — 2026-09-23

The visible version-5 run completed successfully in **1,163.3 seconds (19.4
minutes)**. Its four-task panel contained five test outputs. Independent scoring
of the downloaded submission against the public solutions gave **3/5 top-1
(60%) and 4/5 top-2 (80%)**. These are exact test-output scores for the deliberately
small visible panel, not leaderboard scores or evidence of full hidden coverage.

| Task | Test row | Top 1 | Top 2 |
| --- | --- | --- | --- |
| 36a08778 | 0 | Pass | Pass |
| 36a08778 | 1 | Pass | Pass |
| aa4ec2a5 | 0 | Fail | Pass |
| 0934a4d8 | 0 | Fail | Fail |
| 981571dc | 0 | Pass | Pass |

The primary phase produced all five rows. Lower LR admitted **zero tasks and zero
rows**, with receipt status `skipped_no_missing_predictions`; 577.9 seconds of
solver time remained. Runtime receipts show no errors. This validates the primary
run and all-covered skip path, but does not validate lower-LR execution on GPU.
Downloaded evidence and the independent score are in
`eval_out/nvarc_primary_fill_reaudit_20260923/public_results_v5/`.

The final score printout had been lost when the dual-LR builder replaced the last
execution cell with run and artifact-validation code. The replacement did not
retain a call to a score reporter. The follow-up restores top-1/top-2 counts,
percentages, per-row results and a `public_score_report.json` artifact whenever
public solutions are available. It scores the selected panel rather than treating
the intentionally unattempted public tasks as part of that panel. The hidden-run
guard executes before any solution-file existence check or read.

The next public run also deliberately exercises recovery within the existing
30-minute cap. It defers `36a08778_1` (the last row of the first multi-test task)
and `aa4ec2a5_0` (the first single-test task), selected using only visible task
structure and queue order. Primary receives the other three rows. Twelve minutes
are reserved for fill; hidden runs ignore these validation settings and keep the
original primary-first allocation. This public result is a control-flow test of
both LR phases, not a matched quality comparison against version 5.

Before fill, the notebook snapshots both primary guesses. The final public
acceptance check requires both deferred rows to appear in eligibility and lower-LR
targets, actual lower-LR decoder artifacts for both, and unchanged primary guesses.
It saves `public_recovery_check.json`; placeholder submission rows cannot satisfy
the lower-LR artifact check. The merge receipt now identifies the source of every
row as primary, lower LR, or placeholder.

Focused CPU validation passed **33 tests in 3.72 seconds**, including a simulated
end-to-end public run using the real scheduler, decoder and merger, exact test-row
identity, answer preservation, scoring, and hidden label isolation. Evidence:
`eval_out/nvarc_primary_fill_reaudit_20260923/public_report_tests.xml`. Actual GPU
acceptance of the forced recovery path remains pending.

The follow-up was uploaded as **version 6** to the same private/offline Kaggle
notebook. At 2026-09-23 14:34 UTC, a fresh API read confirmed version 6 and the
exact exported source after normalizing source-string representation. The
accelerator is NvidiaL4/nvidiaL4, and the existing image and dependencies are
preserved. Public validation is RUNNING with the 30-minute cap. This is an upload
and validation run, not a competition submission. Evidence:
`eval_out/nvarc_primary_fill_reaudit_20260923/upload_v6_receipt.json` and
`uploaded_v6/`.

## Version 6 public recovery validation passed — 2026-09-23

Live Kaggle status is COMPLETE. The public run finished in **1,757.9 seconds
(29.3 minutes)** including notebook setup/export; the coordinator measured
1,712.8 seconds. The phase/runtime receipts contain no worker or coordinator
errors, and all five selected test rows have real predictions.

The second phase admitted **two tasks / two missing test rows** and generated
both of them at LR `2e-5`. The final merged predictions independently score
**3/5 top-1 (60%) and 4/5 top-2 (80%)**:

| Task | Test row | Source | Top 1 | Top 2 |
| --- | --- | --- | --- | --- |
| 0934a4d8 | 0 | Primary 5e-5 | Fail | Fail |
| 36a08778 | 0 | Primary 5e-5 | Pass | Pass |
| 36a08778 | 1 | Fill 2e-5 | Fail | Pass |
| 981571dc | 0 | Primary 5e-5 | Pass | Pass |
| aa4ec2a5 | 0 | Fill 2e-5 | Pass | Pass |

Both lower-LR rows were correct within two attempts. Both guesses on each of the
three primary rows exactly match the saved pre-fill snapshot. Every recovery
acceptance check passed, including admission, target-row identity and attribution
to actual lower-LR decoder artifacts. The final notebook log visibly prints
top-1/top-2 counts, percentages and per-row results.

Downloaded runtime modules match the uploaded version-6 notebook, and a fresh
API pull matches the archived version-6 source. Independent local checks of the
downloaded submission reproduce its score and answer-preservation claims.
Evidence: `eval_out/nvarc_primary_fill_reaudit_20260923/public_results_v6/`,
especially `independent_validation.json`, `public_score_report.json`,
`public_recovery_check.json` and the phase receipt.

This establishes GPU acceptance of the public recovery path. It is a four-task
control-flow validation, not a new competition score or evidence that the
missing-only policy will improve full hidden coverage. No competition submission
was made during this results check.
