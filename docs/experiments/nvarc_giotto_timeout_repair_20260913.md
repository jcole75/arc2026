# NVARC / Giotto hidden-run timeout repair — 2026-09-13

Competition entry **56196132**, notebook version 2 (`scriptVersionId=349381836`),
failed with Kaggle's explicit error: the submission notebook exceeded the allowed
runtime. The API reports status `COMPLETE` but both scores are null and the
`errorDescription` contains the timeout. This is a failed submission, not a
successful completed score. Evidence is archived at
`eval_out/nvarc_giotto_encoder_reuse_20260912/hidden_timeout_result.json`.

The successful eight-task visible smoke established prediction merging,
encoder reuse, and checkpoint cleanup. It did not exercise deadline shutdown.
The previous assurance that the smoke-only clock discrepancy did not block
submission was too broad: the audit missed unbounded waits around both solver
stages. Hidden logs are unavailable, so the actual stalled stage or worker
cannot be determined from the visible run.

## Confirmed code gaps and repair

- NVARC ran through an unbounded `subprocess.run(run_all.py)`. Its internal
  deadline did not bound the notebook parent's wait.
- The Giotto supervisor polled `process.poll()` indefinitely, without comparing
  against its own `stage_hard_stop`. A worker overrunning the internal deadline
  could consume all notebook time despite atomic partial submissions.
- The shared clock started only when NVARC launched, excluding prior setup.
  The previously discovered visible 12-hour versus two-hour mismatch was also
  still present in submitted version 2.

The notebook now captures its clock in the first executable cell and persists
it after loading visible/hidden settings. Both solver stages use the embedded
`scripts/kaggle_ensemble_deadline.py` supervisor. Each solver launches in its
own process session; the supervisor records descendant process identities,
including workers that detach into separate sessions. At the absolute stage
cutoff it sends SIGTERM, permits at most 30 seconds of grace, then SIGKILL with
bounded waits. It never signals unrelated processes or the notebook itself.

Giotto publishes the last durable phase snapshot after forced shutdown and
then completes the normal primary-preserving merge. Checkpoint cleanup and
encoder-reuse payloads are unchanged. Hidden mode still has a 12-hour clock
and 3.5-hour reserved fallback allocation, with a 15-minute final buffer.
Visible mode uses the same eight fixed tasks and a two-hour overall cap.
NVARC's own stage allocation is additionally bounded by the shared clock.

## Verification

**35 tests passed.** A real process-tree test launched a hanging parent and a
detached child that both ignored SIGTERM. The supervisor escalated to SIGKILL,
returned within the short test bound, retained a previously committed prediction
file, and left an unrelated process running. Other cases cover expired stages,
normal completion, cleanup on publication exceptions, and first-cell clock
propagation in visible/hidden modes.

A test executed the generated Giotto supervisor cell with a fake solver that
committed a candidate and then hung. After cutoff, the notebook cell completed,
preserved the primary first attempt, filled the second attempt from the saved
candidate, and wrote the `secondary_finished` merge receipt.

Compared with the verified version-2 notebook, only cells 0, 1, 2, 10, and 14
change (description, first-cell clock, settings, NVARC supervisor, Giotto
supervisor). The primary solver code, Giotto overlay, and final merge code
remain identical. This repair addresses confirmed deadline-enforcement gaps;
only a subsequent completed hidden submission can establish hidden-run success.

## Deployment

Version **3** was uploaded to the exact existing kernel. Fresh pullback verified
all notebook cell sources, private/offline settings, pinned Docker image, and
`NvidiaL4` / `nvidiaL4`. The eight-task visible smoke is **RUNNING**. No new
competition submission has been created.
