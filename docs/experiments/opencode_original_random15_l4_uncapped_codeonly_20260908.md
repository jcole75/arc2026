# Original code-only Qwen3.8-27B 4xL4 random15 run

This is the independently rooted retry-3 run
`opencode_original_random15_l4_uncapped_codeonly_20260908_retry3`. It uses the
frozen uniform random15 ARC-AGI-2 public-evaluation panel: 15 tasks and 23
queries, challenge SHA-256
`d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0`. Query
labels and solutions remain off the generation host; the dashboard's score
receipts are produced by the workstation-only scorer.

## Dispatch evidence

Direct read-only inspection of Vast host `root@162.210.22.189:40124` confirmed
remote root `/workspace/opencode_original_random15_l4_uncapped_codeonly_20260908_retry3`.
The remote `DISPATCH.json` records controller 52594, capture proxy 52597,
early-answer consumer 52598, generator 52599, dispatch UNIX time
1788856277.9269488, and a fresh server PID 49880. `CONTROLLER_STATUS.json` was
fresh at sync time with all three worker processes alive, no exit codes, and
12 generation requests running with 3 waiting. The model server readiness
clock records origin 1788855640.2797163, ready 1788855752.4158251, and 112.136
seconds of server startup; the controller's preflight/setup gap is 525.511
seconds. These clocks are kept separate from generation time.

The local 8T archive is
`/media/jcole75/8T/arc2026-runs/opencode_original_random15_l4_uncapped_codeonly_20260908_retry3`.
Its first synchronized immutable checkpoint was scored host-side with the
public-evaluation solutions: 0.0/15 official-equivalent top-1 and 0.0/15
top-2, with no selected query answers yet. This is an interim checkpoint,
not a final run score.

## Dashboard registration

The run is an enabled `PUBLIC EVALUATION` entry in
`eval_out/early_submission_dashboard.json`, with explicit remote, archive,
plan, challenge, and host-score paths. It is separate from the repaired 9B
`PUBLIC TRAINING` run and the prior failed/base setup roots. The managed summary
observer refreshes both entries in the same process; the aggregate endpoint
`/api/opencode-early-submission-runs` reports them together without sharing
checkpoint or score state. The selected detailed view remains the repaired 9B
entry, while this run appears as a distinct public-evaluation row with its own
startup clock.

## Later sync state

The last known remote controller observation reported the workers alive with no
exit codes. Subsequent read-only SSH and rsync attempts to port 40124 returned
`connection refused`. The dashboard therefore retains the immutable zero-answer
interim checkpoint and marks the runtime stale/unknown; it does not promote that
checkpoint to a final score or infer a crash from the connectivity failure.
