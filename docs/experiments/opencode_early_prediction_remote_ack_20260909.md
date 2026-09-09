# Early prediction timing across hosts

The screening solver records task admission on the GH200, while the registered
candidate worker publishes prediction snapshots locally. Treating their wall
clocks as identical could misclassify a prediction near the budget boundary.

`scripts/acknowledge_arc_early_snapshot_remote_clock.py` verifies the immutable
snapshot's completion, manifest, submission and receipt hashes, then requests
the GH200 clock over SSH. It publishes a no-clobber local acknowledgment. The
snapshot existed before that request, so the returned remote timestamp is a
conservative availability upper bound in the admission clock domain. It is
not the original publication timestamp and does not estimate clock offset.
As with the existing admission clock, comparing remote wall times assumes no
intervening remote clock discontinuity; the acknowledgment does not prove that
assumption.

Root caught and fixed an SSH quoting issue before live use: OpenSSH reconstructs
its remote command through a shell, so the fixed Python snippet must be quoted
as a single remote command. A shell-execution regression test now covers this.
Root ran all 11 acknowledgment tests and exercised the actual GH200 read.
The live receipt is
`/media/jcole75/8T/arc2026-runs/opencode_native_faa9f03d_tail_audit_20260909/REMOTE_ACK_SMOKE.json`.
It made no model request or remote write and read no query labels.

## Integration boundary

The separate observer is now deployed for both queued development seeds. It
binds each capture configuration, execution, plan and challenge hash. Root ran
20 observer/acknowledgment tests and both actual configurations through `--once`
before deployment. Continuous local services are
`arc-triage-remote-ack-20260909-20260909.service` (PID 1747189) and
`arc-triage-remote-ack-20260910-20260909.service` (PID 1747192), with receipts under
`/media/jcole75/8T/arc2026-runs/opencode_triage_remote_ack_20260909`.
The two capture executions were still waiting for their solver starts and had
zero snapshots at deployment. These observers make no model calls or remote
writes and do not change the frozen solvers/capture modules. They watch until
explicitly stopped; after verified collector final drain and acknowledgment
review, stop these two owned services. A solver COMPLETED marker alone does
not establish capture final drain.

The host scorer now supports the separate ACK policy. Root ran 32 relevant
tests, including the correct-older/wrong-newer regression, then exercised the
exact two queued runs. `HOST_SCORING_COMMAND.json` and
`HOST_SCORING_PREFLIGHT.json` under the observer archive preserve the invocation
and source hash. The preflight produced 30 records, zero observed horizons,
and zero non-null original-policy labels, as expected before either run starts.
Its zero banked policy score describes an empty candidate registry, not a
completed 0% experiment. The scorer reads solutions only on the host and never
sends them to the model, observer, selection code, or scheduler. Rerun the
saved invocation as data arrives; keep its `ack_banking_policy` result separate
from original forecast labels.

An acknowledgment before the budget boundary establishes availability by the
boundary. One after the boundary cannot establish non-availability before it.
Missing acknowledgment likewise is missing timing evidence, not model failure.
The score under a separately declared ACK-banking policy may use acknowledged
candidates with the full task denominator, but it is not necessarily a lower
bound on the original policy's score: a newer unacknowledged answer might
replace an older correct answer with an incorrect one. Keep the policy scores
separate. Do not silently replace the original forecast target or discard
slow/uncertain tasks from calibration.
The live smoke acknowledged an older snapshot at observation time; it cannot
retroactively establish its earlier timing.
