# Coder9 tail task `8f3a5a89`: source-version trajectory audit

This is a label-safe, host-side audit of the still-running tail task
`8f3a5a89` in the coder9 recovery run.  The as-of snapshot is
**2026-09-09 10:31:30.774 UTC**.  It reads remote status/statistics, the
immutable sidecar source-version receipts, and structural counters from the
captured event stream.  It does not read or emit query solutions, model text,
or solver source, and no feedback was sent to the active process.

The source trajectory is not a monotonic repair:

| sidecar snapshot | source SHA-256 | source bytes | training cells | exact training pairs | published Unix |
|---|---|---:|---:|---:|---:|
| 1 | `cbccd7d96e5808b15b61f03deeb91d52fbe9a8b3bd77ca047236884565141582` | 4,290 | 704/756 | 0/3 | 1788948053.0468295 |
| 2 | `633f0528b68b2efb83e3779df83d568ecee585f8f9becb26a21081c5b32fd58a` | 4,184 | 742/756 | 2/3 | 1788948300.3500698 |
| 3 (latest) | `7695ffe8eac235650c1b0cd96322c9f28677abe1ed6924dac5ba8638b48b266b` | 1,930 | 395/756 | 0/3 | 1788949435.7277422 |

The second version improved over the first after about 247.3 seconds, but the
third regressed sharply after another 1,135.4 seconds.  At the audit time,
the latest sidecar publication was 455.0 seconds old and the canonical
`solver.py` stat mtime was 507.7 seconds old.  The captured raw event file was
still being written (mtime 1788949889.5115), so the model process remains
active, but no fourth source snapshot or training result was available.

The event stream contains 753 structured JSONL events: 231 `step_start`, 230
`step_finish`, 76 text events, and 216 tool events.  Tool use is 200 bash, 8
read, 4 edit, 2 glob, 1 write, and 1 invalid call.  Three tool events ended in
the error state (one edit and two glob); the stream has 213 `tool-calls`
finishes and 17 `stop` finishes.  Seventeen text events carry the structured
`compaction_continue` marker.  These counters establish substantial continued
tool/compaction activity, but they do not establish that a new transformation
hypothesis was formed.  With no source publication after snapshot 3, the
available evidence is continued activity without a newer training-verified
candidate, following a regression from the best observed version.

The canonical run is still reported as `state=running`.  Its
`output/records.json` has 20 rows and no row for `8f3a5a89`; the latest
canonical checkpoint remains sequence 14 at Unix 1788949292.5225463.  All
three sidecar receipts mark task terminality and prediction-before-terminal
ordering as `unknown`, so none of these should be called a completed-task
checkpoint or a final result.

The reusable policy implication is to make the durable candidate monotonic in
training verification: retain the best verified source version while a later
attempt is running, and classify a later regression as a failed candidate
rather than replacing the best artifact.  A future uncapped tail can then
continue observing without losing the 742/756, 2/3 intermediate candidate.
This is a checkpoint/observation policy recommendation, not a task-specific
solver edit and not evidence of query performance.

## Reproduction paths and hashes

The canonical run is under
`/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_pseudocode_recovery_coders_random15_20260909/coder9`.
The target scratch is `scratch/scratch_8f3a5a89`; the captured stream is
`.sandbox/opencode.raw.stdout`.  The sidecar candidates and receipts are under
`/media/jcole75/8T/arc2026-runs/opencode_recovery_live_candidate_capture_20260909/coder9/executions/driver_start_v3/worker/candidates/8f3a5a89/`.

The immutable sidecar receipt hashes for snapshots 1, 2, and 3 are,
respectively, `a667d582da775f596b0f187e93c6892058f55b8b658f092dd74df0feb3b3dd1e`,
`737d190b5c56d7b1e053d7f23be9e3752779ce0585cbd3438381617fd2c9c2ad`, and
`8b85163111fa26a343068779066e5c66ae85536a5c07edcd24470024b051bf4a`.
The as-of raw stream SHA-256 is
`d9739cf88f6881957ccd91d91a23c677b867cd57a1f50c61156496d52d792bcd`.
The corresponding canonical `records.json` SHA-256 is
`9030b445240de0cef53c60224a84cd1c9c7304b51a99c21ae2299eae11d8cbb7`, and
`STATUS.json` is
`25fdb10416ee4bea7933e9de77f24430f4576d88ed97e32df8dba5007542c9f2`.

The machine-readable companion contains the sanitized counters, timestamps,
candidate bindings, and explicit limitations.

## Root retention verification

The existing sidecar already implements the retention recommendation. A later
immutable selection manifest keeps source `633f0528…` (2/3 training pairs)
in the first answer slot despite later source regressions. This check read
selection provenance only, with no query solutions or correctness feedback.
The candidate-selection and immutable-submission suites passed 28 tests.
The exact snapshot and manifest hash are recorded in
`coder9/executions/driver_start_v3/BEST_TRAINING_RETENTION_ROOT_REVIEW.json`
under the recovery capture archive. Canonical generation remains unchanged.
