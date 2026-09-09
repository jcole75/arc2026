# Owned server and captured task integration

Current status: the shared-capacity ARC trial remains prepared, not running.
The revised 46-file v2 bundle is staged and validated on the GH200. A separate
synthetic transport canary is queued after the six existing ARC runs; its
controller PID 33815 was verified waiting for the confirmation run's terminal
marker. It then requires an empty GPU. Existing ARC ordering is unchanged.
No real-GPU canary or shared-throughput result is claimed yet.

`scripts/opencode_owned_tail_runtime.py` now assembles the existing global
task-slot supervisor with the owned Docker server wrapper and the per-task
HTTP capture wrapper. A CPU preparation using the actual public random15
plans creates 30 registered jobs: 15 text/default RLM tasks followed by 15
tasks with nonthinking context summaries. There are 15 global slots. Each
registered job holds its slot through solver exit and capture drain; no
second lease is acquired by the solver or capture process.

The assembly checks the prompt-only challenge hash and task IDs, rejects
query outputs and seeded predictions, and binds each arm's declared policy,
seed, model, concurrency and reasoning budgets. It retains the 65,536-token
root context and 32,768-token configured output limit. Server startup and
capture draining have no implicit deadline. Shutdown has a separate
240-second grace period so Docker inspection and stop retries can finish.
That grace period is not an inference cutoff.

`scripts/run_opencode_owned_server.py` derives a new server from the verified
immutable source image and read-only model mount. It verifies ownership with
container labels and a specification fingerprint, checks both health and the
served model identity, and records failed or unconfirmed cleanup explicitly.
The supervisor's new optional authoritative shutdown gate requires a clean
wrapper exit and a `shutdown_confirmed: true` receipt before it can call the
run completed. This fixes a failure path where the supervisor could kill its
wrapper after five seconds while the Docker container remained running.

The source container was inspected read-only during preparation. The proposed
Docker create command was validated but was not executed. Preparation
artifacts are in
`eval_out/opencode_owned_tail_preparation_20260908/CPU_PREPARATION.json`,
`SERVER_SPEC.json`, `TAIL_PLAN.json`, and `GENERATION_PLANS.json`.

Before dispatch, freeze a new runtime bundle containing these lifecycle
modules; exercise an owned GH200 server and capture canary; and connect the
per-task output layout to checkpoint aggregation and the dashboard. The
original frozen bundles remain unchanged. The proposed shared schedule is a
throughput experiment: alternative-arm timing depends on primary completions
and shared serving/cache contention. It cannot substitute for an isolated,
matched completion-time comparison.

The final native-cost audit is preserved separately in
`opencode_rlm_random15_final_native_cost_20260908.json`. Across all 15 completed
reference tasks, 110 native compactions generated 1,150,870 output tokens,
36.88% of the 3,120,681 recorded assistant output tokens. Their 14,360.288
summed message-seconds are 32.98% of summed assistant message durations.
These overlapping durations are not run wall time or measured GPU time.
The queued nonthinking-summary arm targets this cost while preserving root
reasoning.

Validation: the combined owned-server, runtime-assembly, capture, tail-adapter,
shared-supervisor and shared-dispatch suite passed **56 tests**. Ruff passed.
The exact source/test hashes are in the preparation directory’s
`VALIDATION.json`. The streaming integration uses a local fake HTTP upstream;
it is not a measured GH200 throughput result.

A 44-file runtime bundle is now frozen at
`/media/jcole75/8T/arc2026-runs/opencode_owned_tail_preparation_20260908/bundle_v1`.
Its standalone CLI validation ran from `/tmp` without `PYTHONPATH`, validated
30 jobs and started no processes. This caught an unavailable input-validation
function in the older frozen controller; validation now lives in a separate
new helper, preserving that controller and the solver sources unchanged.
`FROZEN_BUNDLE_VALIDATION.json` records the manifest and exact validation output.
The per-task checkpoint exporter now preserves legitimate black one-cell
predictions using candidate metadata and rejects foreign prior checkpoints.
Capture wrapper diagnostics and actual solver logs use separate files.
The bundle has not been dispatched; real GPU canary and dashboard wiring
remain required.

The same immutable bundle has now been copied to the GH200 at
`/lambda/nfs/east-3/arc2026-drm/bundles/opencode_owned_tail_summary_random15_20260908_v1`.
The remote environment's Python ran the standalone validation from `/tmp`
and accepted all 44 manifest entries and 30 jobs. The manifest SHA-256 is
`cfe7456f588e8e49a4e02bde4bcb639f9e93a34712c758cba4ac97448bb5661a`.
The exact output is preserved in
`eval_out/opencode_owned_tail_preparation_20260908/REMOTE_VALIDATION.json`.
This was `--mode validate`: no controller, model server, or ARC generation
was launched, and the current serialized queue was not modified.

The host dashboard adapter is deployed at `/api/gh200-owned-tail`. It verifies
dispatch identity before displaying the card; the staged bundle correctly
returns `prepared`, `visible=false`, with no score. The live vision API was
checked after the dashboard-only service restart and remained current.
`DASHBOARD_SERVICE_VALIDATION.json` records this API check, not browser visual QA.

The new view reports task/arm/run token totals from each captured request's
last cumulative provider usage. It does not sum intermediate streaming usage
events, add reasoning/cache subsets again, or combine HTTP and solver counts.
Missing usage and unfinished/failed requests remain explicit; totals are
provider-reported, not billed or independently measured GPU tokens. Per-item
usage is shown separately. Seven focused usage/observer tests and JavaScript
syntax validation passed after this addition.

The v2 runtime now includes a label-free checkpoint collector
around the supervisor; the unchanged historical `bundle_v1` above does not.
It starts only after the run's `RUN.lock` and `STARTED`
marker are owned, poll `jobs/*/*/pilot/{submission,records}.json` about every
five seconds, and publish each coherent task projection to that job's default
`pilot/task_checkpoints/` directory.  Missing jobs during startup and
incomplete pilot pairs are recorded as `waiting_for_jobs`/not-ready; identity,
hash, or filesystem integrity failures are recorded in the atomic
`CHECKPOINT_COLLECTOR_STATUS.json` without replacing an earlier immutable
checkpoint.  The collector is stopped and joined before the supervisor
terminal receipt, followed by one final scan.  It never reads challenge
solutions or sends checkpoint data to the model.

Collector accounting distinguishes a published projection from a fully
complete task: a coherent partial pilot pair is retained as `published_jobs`
and `partial_jobs`, while only a projection whose payload covers every test
input contributes to `complete_jobs`.  The live collector uses the
aggregator's opt-in per-job isolation, so a malformed registration is exposed
as `error_jobs` while healthy sibling jobs still publish; direct aggregator
callers remain strict by default.

The exact one-shot local host observer command for a dispatched run is:

```bash
PYTHONPATH=/home/jcole75/arc2026 \
python3 /home/jcole75/arc2026/scripts/observe_opencode_owned_tail.py \
  --control /home/jcole75/arc2026/eval_out/opencode_owned_tail_preparation_20260908 \
  --bundle /media/jcole75/8T/arc2026-runs/opencode_owned_tail_preparation_20260908/bundle_v2 \
  --archive /media/jcole75/8T/arc2026-runs/opencode_owned_tail_summary_random15_20260908 \
  --remote-root /lambda/nfs/east-3/arc2026-drm/runs/opencode_owned_tail_summary_random15_20260908
```

This command is a read-only projection and does not install or start a
service. The deployed dashboard hides the ARC trial until its own dispatch
receipt exists; the canary receipt cannot activate the ARC trial card.

The canonical `FROZEN_BUNDLE_VALIDATION.json` now points to v2, manifest
`92d76f0a0dd1f42c3245ba8bef7a93ac47a295b562c8e35d44aaaa83ed38972c`.
V1 receipts remain separately preserved. V2 includes the matching HTTP
capture dependency: the old copied module lacked the wrapper's `include_usage`
and `response_body_max_bytes` parameters and would have failed at startup.
It also includes the previously implemented streaming `read1` fix.
`FROZEN_CAPTURE_V2_SMOKE.json` proves construction and drain from the frozen
files. `FROZEN_TRANSPORT_V2_SMOKE.json` proves synthetic text/image HTTP
transport, matched solver/capture usage, and shutdown from those frozen files
with a fake server. Neither smoke used model weights or proves GPU throughput.
`REMOTE_V2_VALIDATION.json` records the GH200's standalone 30-job validation.

The real-GPU canary uses `CANARY_SERVER_SPEC.json`, with a separate owned
container name and port, so its retained stopped container cannot collide
with the later ARC trial. Its immutable driver and dispatch evidence are in
`eval_out/opencode_owned_tail_transport_canary_20260908/`. No helper/prompt
changes from the working tree were included in v2; it retains the original
solver source and helper policy.
