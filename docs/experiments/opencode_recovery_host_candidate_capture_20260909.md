# Recovered coder host candidate capture — 2026-09-09

The host-side capture pipeline now executes immutable snapshots of `solver.py`
and publishes selected predictions after each candidate finishes, without waiting
for the model's task process to end. It reads the frozen remote run without
writing to it. Candidate selection uses training fit only; a separate host process
scores the frozen predictions. The canonical experiment submission is untouched.

## Invalid initial execution and repair

The first user-systemd execution produced fourteen sandbox startup failures:
`bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted`. These were
incorrectly classified as ordinary solver failures. The same numeric smoke
passed from the exec tool context and failed in the user service context.
The observed AppArmor profiles differed; the exact policy cause was not proved.
No security policy or network isolation was disabled.

The worker now requires a nonce-bound driver-start handshake before importing
the solver. Missing startup is an infrastructure failure. Training metrics use
schema v2 with execution statuses; legacy metrics and infrastructure failures
cannot be reused as zero-fit candidate evidence. Old receipts remain preserved
under `opencode_recovery_live_candidate_capture_20260909`, with an explicit
`INITIAL_EXECUTION_INVALIDATION.json`.

A first replay attempt also exposed a queue API path mismatch and stopped before
worker execution. This was repaired to use the integrity-checked nested request
path. The successful retry used a fresh execution root, `driver_start_v3`.
Each execution root is bound to exact implementation, frozen panel, plan, and
worker configuration hashes; repeated scans can reuse only that same binding.

## Successful host retry

Authoritative artifacts:

`/media/jcole75/8T/arc2026-runs/opencode_recovery_live_candidate_capture_20260909/coder27/executions/driver_start_v3/`

- Fifteen source versions from fourteen eligible tasks were executed.
- No infrastructure failures occurred. One source produced only a partial query
  result; successful execution is distinct from complete query coverage.
- The selected submission has 20/23 query predictions over the full 15-task
  denominator, with excluded `dd6b8c4b` retaining empty slots.
- Separate host scoring gives official-equivalent top-1/top-2 **6.5/15 (43.3%)**.
- The final snapshot became durable at **8142.04 seconds** from coder startup.
  The reused teacher is charged separately at **3964.85 seconds**, using its
  container-start-invocation clock. Existing observer accounting uses a slightly
  earlier clock and charges 3964.91 seconds; the bases must remain explicit.

This is a late-capture engineering result, **not evidence of an early speedup**.
The final publication followed the 27B coder's terminal time. No timestamp is
backdated to a source file modification time. `ROOT_REVIEW.json` binds the result
and separate score receipt and explicitly marks early speed comparison invalid.

## Live 9B capture

The GH200 controller naturally advanced to recovered coder9 after coder27
completed. A host-only collector was then started from the working exec context;
`CODER9_WATCH_LAUNCH.json` records its PID, command, and source hashes. It scans all
eligible tasks uniformly every 45 seconds, executes newly captured code in the
isolated worker, and freezes predictions before the next scan. It reads no query
labels and never schedules, stops, or restarts inference. It performs one final
capture after an explicit coder9 terminal receipt, then exits. Missing status or
a transient capture error is not interpreted as model termination.

The first observed scan succeeded with zero sources/predictions, as the model
was still starting. A separate host scoring pass over the initial immutable
snapshots recorded 1/15 top-2 point at 323.36 coder seconds and 2/15 at 330.86
coder seconds, with four query predictions available. These times exclude the
explicit 3964.85-second teacher charge. The canonical run also had two completed
solves at this observation; this does not establish an advantage over its normal
task-completion checkpoints. `coder9/executions/driver_start_v3/HOST_SCORE_CURVE.json`
preserves the observed curve. Later captures continue independently of scoring.

Validation: numeric execution smoke passed; worker, consumer, snapshot-queue and
submission suites passed **76 tests** after the infrastructure/cache repair.
Executable wrapper and watcher tests additionally verify replay paths, immutable
binding reuse/rejection, final capture after explicit terminal state, and waiting
without claiming termination when status is missing.

## Dashboard presentation

The current-work view now has a separate “Saved candidate answers” panel. It
reports query coverage, the age of the last completed capture, and official
top-1/top-2 only when the host score is bound to that exact prediction snapshot.
A newer unscored snapshot says “awaiting host score”; it does not inherit an
older score or display an invented zero. Expand the panel to compare coder-only
and teacher-plus-coder time against the immutable score checkpoints. Open details
remain open across refreshes. The normal task table remains the canonical
completed-task view.

The recovery observer's terminal-arm reporting was also corrected: all fourteen
eligible tasks completing marks that coder arm complete even while the other
coder is running. This does not mark the parent queue complete or change the
original fifteen-task scoring denominator. The fix is applied to the live host
observer; the API now reports coder27 complete and coder9 running.

Dashboard payload, renderer, and recovery-observer tests: **16 passed**.

The existing host recovery observer now scores the registered immutable sidecar
snapshots automatically; no additional scoring daemon was introduced. Its
receipts remain outside the prediction directories. Dashboard/observer/scorer
integration tests passed **19 tests**. Live browser verification confirmed the
separate time columns and exact-snapshot score display.

Finalization was also checked for the capture/scoring race: after the canonical
run terminates, the observer waits only for its registered live capture watcher
to finish its final scan, then scores again after observing completion before
exiting. This prevents a last prediction snapshot from being left unscored.
The expanded score table stayed open and the browser's scroll position stayed
unchanged across live refreshes. The expanded focused suite passed **22 tests**.

At the later live observation, the sidecar had **3/15 top-1 and top-2 points**
while normal completed-task results had **2/15**. The additional correct task was
`8f3a5a89`, whose selected prediction first became durable at Unix
`1788948301.151666`, **576.20 coder seconds** from startup. It still lacked a
normal completed-task checkpoint at the observation. This demonstrates an early
available answer in the current run; it does not demonstrate the overall speed
target, because the reused teacher still costs 3964.85 seconds and the score is
only 20%. Whole-submission hash equality is not required to compare an individual
query prediction across checkpoints with different coverage.
