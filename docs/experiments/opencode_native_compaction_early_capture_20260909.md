# Native compaction pair: early candidate capture

Two host-only capture watchers were launched at 10:42:04 UTC on September9,
using the same implementation and worker configuration. Control had already
entered server startup at 10:39:08 UTC; treatment remains queued. The frozen
remote generation plans and queue order are unchanged.

Each watcher verifies its fixed15-task challenge hash, plan hash, execution
configuration and implementation hashes. It scans every task uniformly,
saves immutable source versions, independently verifies training fit and
executes query inputs in the host sandbox. Selection uses training fit and
fixed provenance, with two distinct answer sets. Query solutions are loaded
only by the separate host scorer, never by capture or generation.

Control produced its first durable empty prediction checkpoint at315.30
startup-inclusive seconds. Earlier scans saw no scratch directory while the
server compiled and retried; no answer was lost or marked as a solver failure.
This is pipeline admission evidence, not a model-quality result. Treatment
correctly waits for its explicit STARTED marker and has no scored checkpoint.

The capture runner has7 focused tests, while existing candidate-selection
and immutable-submission tests passed28 tests. Both actual watcher PIDs and
commands were verified. Source and launch/config hashes are retained under
`/media/jcole75/8T/arc2026-runs/opencode_native_compaction_host_candidates_20260909/`.
Its `ROOT_LAUNCH_VERIFICATION.json` records the live status observation.

The capture processes read remote artifacts only and run no inference.
They stop after a final drain scan on an explicit terminal marker. The saved
prediction timestamps use actual durable host publication, never source mtime.
Host scoring and dashboard integration are tracked separately from capture.
