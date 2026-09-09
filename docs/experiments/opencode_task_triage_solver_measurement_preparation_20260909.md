> Superseded before dispatch by the clockfix2 preparation described below. The original receipt and hashes are retained as history.

# Development15 ordinary-RLM measurement preparation

This is a preparation receipt, not an inference result. No model server,
solver process, queue controller, remote bundle, score observer, or host-label
ledger was started by this preparation.

The staged root is
`/media/jcole75/8T/arc2026-runs/opencode_task_triage_solver_development15_20260909_prepared`.
It contains two independent text-RLM bundles for seeds `20260909` and
`20260910`. Both use the frozen development panel at
`/media/jcole75/8T/arc2026-runs/opencode_task_triage_development15_20260909`:
15 task IDs and 20 query inputs, challenge SHA-256
`6d8f558ba852863deccdbcec413dae7ec32862efd1e3d32c05b4d1608a070e83`, and
panel-manifest SHA-256
`0e09e2a9e78ab8cd1dc70fa9a29bea847e3b9a1d6a9a34f3ca64efdad04ec81d`.
The panel is public-evaluation-derived development data, with prior full120
reference exposure and six known training/collection exposures. It is not an
unseen claim. The exposure audit SHA-256 is
`11f04cacabf51af14fd90b7c0686626a5d78a2339c2b1f6510f84992e48d7c5b`.

The copied generation driver is the importfix1 driver with SHA-256
`40be61e373a3b154dc559b2509ca95da331f8949e94b36bf2ea10a642d68d318`.
Generated text commands retain the source policy, `--stop-on-training-pass`,
`--no-task-timeout`, `--deadline-seconds 0`, context 65536, output 32768,
concurrency 15, and the source compaction policy. Screen responses are not in
either bundle and do not route, pause, stop, or provide feedback to the
solver. The seeds are passed through the existing `ARC_OPENCODE_SAMPLING_SEED`
runtime path at any future dispatch.

The copied fallback contains one telemetry-only adapter, SHA-256
`29952cb9bdda6c67b414cadb229ac38a540997b6a0e989f54cdbfb7a2c4eefff`. Before
the task evaluator starts, it atomically writes
`text/pilot/host_admissions/<task_id>.json`. After the output-first
`records.json` replacement, it writes
`text/pilot/host_checkpoints/<task_id>-<sequence>.json` with the admission
timestamp, publication timestamp, submission hash, and records hash. It does
not change prompts, model settings, candidate selection, or solver behavior.
The staged bundle source manifest was verified entry-by-entry before copying;
31 listed files matched. Existing unlisted Python cache files were excluded
from the staged copies.

The solve-by-budget horizon is `1050.2663223743439` task-active seconds after
admission, with checkpoints at `262.56658059358597`,
`525.1331611871719`, `787.6997417807579`, and
`1050.2663223743439` seconds. Startup-inclusive `CLOCK.json` time remains a
separate measurement. At each checkpoint, only a durable publication marker
whose `published_unix` is before the checkpoint is eligible; unfinished tasks
stay in the full 15-task/20-query denominator and are right-censored for
eventual solvability. A final `seconds` value is not treated as an admission
or publication timestamp, and events are never backdated.

The per-seed receipts are:

* `seed20260909/bundle/PLAN.json` SHA-256
  `fbde5ea4e8ff56ae1214c7529c55d92623d020edd3c84ba66fe852e3b04f097d`,
  command SHA-256 `509d14c9e725903939e0361755d95bda5b3ec5551726d86cef4f1cf775605dba`.
* `seed20260910/bundle/PLAN.json` SHA-256
  `12b049dcc1eb371a8d46facf6edeef46f68ffc82d7097f2b66890350e3dbe983`,
  command SHA-256 `1c7201101595e0495cc9a27765c6132ba97f55cd5a18c0c1733582753c41292a`.

Both bundles have `dispatch_status=prepared_not_dispatched`, no lifecycle
markers, and `runtime_smoke=not_run` in the root receipt. A future owner must
revalidate the remote source image/mounts, model admission, ports, and marker
integrity before dispatch. The preparation establishes the measurement
contract; it reports no solver score or speed result.

## Clockfix2 root review

The active preparation is `/media/jcole75/8T/arc2026-runs/opencode_task_triage_solver_development15_20260909_clockfix2_prepared`. Both seed bundles passed
entry-by-entry SHA256SUMS verification and compilation. Neither is dispatched.

The first adapter reused a metadata timestamp taken before rolling-file writes
and retained only hashes of overwritten files. Clockfix2 instead saves immutable
`submission.json` and completed-task `task_records.json` snapshots, fsyncs their
files and directory entries, then records publication time and a source-bound
marker. Admission markers are also fsynced. Existing live code is unchanged.

Synthetic adapter tests and eventual runtime validation remain required before
using these timestamps for a score-by-budget claim. The separate registered
early-candidate capture must also be configured before dispatch; terminal
checkpoints alone do not preserve every intermediate source candidate.


## Queue deployment after root review

Clockfix2 is now queued, after the fresh current-source original baseline.
The original baseline itself remains after the existing shadow-screen gate.
Seed20260909 remote controller PID801088 waits for that baseline; seed20260910
PID801270 waits for seed20260909. Both require COMPLETED plus TERMINAL and no
FAILED marker, then an empty GPU. Root verified both actual process handles.
No development solver model has started at deployment verification.

Both frozen import gates, remote manifests, and source-image checks passed.
Seven synthetic evaluator/clock-adapter tests passed. Registered early capture
is now deployed for each seed, with watchers1663851/1663854 and active scoring
observer services. Config paths are under each seed's `control/CONFIG.json`;
`control` is the reused observer's role label, not a separate treatment arm.
The clocks still require inspection once real admission occurs.

Authoritative current hashes and predecessors are in `QUEUE_ASSIGNMENT.json`;
per-seed `DISPATCH_RECEIPT.json` binds the remote controller. Earlier preparation
receipts retain pre-assignment hashes and must not be used as dispatch evidence.
`OBSERVER_DEPLOYMENT.json` and `ROOT_REVIEW.json` record local watcher/service
bindings and validation. No query outputs or solutions were deployed remotely.
