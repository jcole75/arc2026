# Same-model tail backfill design

This is a future-run preparation only. No active queue, model server, or GPU workload was changed.

The existing shared supervisor already has the right lifecycle primitive. scripts/opencode_shared_server_supervisor.py registers complete jobs against one model identity and server fingerprint, starts one owned server, holds a whole-task lease through solver exit and capture drain, and admits pending jobs as slots are released. Its existing test test_compatible_experiments_backfill_and_server_waits_for_capture_drain demonstrates the intended slow-tail behavior. scripts/run_rlm_shared_pair.py has a related two-arm path, but it starts both arm-level runners together; it does not give the reference arm an explicit first admission order.

The smallest safe policy is therefore a primary-first job list on the existing supervisor. Register every task for the text reference first, then every task for exactly one alternative arm: either the supplied-board vision arm or the Qwen nonthinking-compaction arm. With global capacity 15, the reference fills the available slots first. Alternative jobs wait in the same flock-backed pool and fill only slots released after a reference task reaches its durable checkpoint and capture drain. This prevents idle tail capacity without introducing a second model or a per-item label decision.

The prepared adapter is scripts/opencode_tail_backfill.py. It validates the current GH200 contract: Qwen3.8-27B, 15 global slots, 65,536 root context, 32,768 configured root output, 262,144 server admission, 40 GiB KV allocation, one explicit matching seed, and no remote query outputs or solution-file reads. It returns per-task supervisor jobs with distinct run, arm, task, and output-root identities. A command factory supplies the existing runner command; the adapter requires one-task admission, runner concurrency 1, no arbitrary task deadline, prompt-only test inputs, RLM training context, disabled direct candidates/runtime recovery, isolated AIRV/sandbox settings, and output paths below that task’s root. It rejects nested shared-slot acquisition and label or score paths.

The reference and alternative remain separate through generation and host-side scoring. The alternative does not overwrite the reference’s records or fill its empty slots in place. A later host-only merge can compare or ensemble arm-local predictions using the frozen task IDs and protocol receipts.

The frozen GH200 plans agree on the serving constraints: the active text reference binding is the `runtime_bundle` recorded by `eval_out/opencode_rlm_matched_public_pairs_20260908/random15/DISPATCH_RECEIPT.json` (receipt SHA256 `6791e05d96fbfd193393312486a94b0c64a407a70b12ecaa822e4d003010536f`), namely `eval_out/opencode_rlm_matched_public_pairs_20260908/random15/bundle_public_priority/PLAN.json`. The vision plan is `eval_out/opencode_rlm_matched_public_vision_random15_20260908/PLAN.json`, and the public nonthinking plan is `eval_out/opencode_rlm_nonthinking_summary_random15_20260908/PLAN.json`. The vision plan raises image admission to 12 because of its supplied board images; that is an input-admission detail and must remain explicit. The nonthinking arm changes the hidden compaction policy while preserving the root model, context and output budgets.

The shared schedule creates a deliberate confound. Alternative wall time is conditional on reference completions, and both arms share server KV capacity, filesystem state, compiler/prefix caches, and model scheduling. The observer must report each job’s queue wait, admission, active interval, capture drain, release, and arm-local checkpoint times. It must not compare arm wall time as if the arms had independent servers.

The adapter now has a concrete factory for the frozen RLM command: it calls the repository's generation_command, changes only the endpoint, one-task admission, per-task output roots and allowed task ID, and carries the frozen seed in the child environment. `scripts/opencode_captured_task.py` can wrap each RegisteredJob so one supervisor lease owns both the solver subprocess and an ephemeral loopback CaptureServer; it substitutes the solver endpoint, records full response/usage sidecars, stops admission after solver exit, and publishes a drain marker only after active handlers finish. A normal solver exit with an individual upstream observation error is recorded as a completed task with `capture_observation_error`, so a recoverable 502 does not discard a valid solver completion; solver failure, interruption, and drain timeout remain failures. Signal handlers stay installed through drain and marker publication. CPU-only tests parse the resulting argv with immutable runners copied into the active reference, public vision, and nonthinking bundles. A real local fake HTTP server canary sends wrapped RegisteredJob values through the supervisor, exercises primary-first tail admission, verifies that a backfill starts while a slow primary is still active, and checks durable capture-drain markers before lease release. The supervisor also accepts an explicit `server_ready_timeout_seconds=None` mode that keeps checking a live process while it compiles; the historical positive default is unchanged. No ARC panel, active queue, model server, or GPU was changed. The adapter is not ready for dispatch until the target server and real capture path are exercised in a fresh owned workspace.

Validation passed:

- PYTHONPATH=scripts pytest -q tests/test_opencode_captured_task.py tests/test_opencode_tail_backfill.py tests/test_opencode_shared_server_supervisor.py tests/test_opencode_shared_dispatch.py — 40 passed
- Ruff and Python compilation passed.

Machine-readable provenance is in docs/experiments/opencode_same_model_tail_backfill_design_20260908.json.

Primary review strengthened the adapter-to-supervisor canary to require an
alternative job to start before the deliberately slow primary task releases
its slot; merely starting after an earlier primary completion could also pass
with a serial scheduler. The canary uses two slots and three synthetic tasks
per arm. All six supervisor tests passed after this assertion was added.
This validates overlap and lifecycle behavior, not actual GPU throughput.

The supervisor now accepts an explicit `server_ready_timeout_seconds=None`
for model-loading/compilation waits while still checking the owned process's
liveness. The existing positive default is unchanged. Future GPU callers must
choose that policy explicitly. Real server startup, capture-proxy draining and
ARC checkpoint integration remain required before dispatching a GPU trial.

## Capture integration follow-up (2026-09-08 17:42 UTC)

The wrapper/supervisor integration is now exercised in
`tests/test_opencode_captured_task.py` with a real local
`SharedServerSupervisor`, a slow streaming fake upstream, and three wrapped
jobs. The test proves that the fast tail job is admitted before the slow
primary releases its slot, while each job's capture result and drain marker
are complete. A separate failure case proves a nonzero solver exit remains a
failed terminal job after the stream has drained. The observation-error case
proves a normal solver exit is completed-but-degraded rather than silently
converted to a solver failure.

The same test file uses only synthetic HTTP payloads and never reads ARC query
answers or scores. The four-file focused suite (captured wrapper, tail adapter,
shared supervisor, shared dispatch) passes 43 tests; Ruff and bytecode
compilation pass. This remains a CPU-only lifecycle proof. It does not
establish GH200 model-server startup, actual OpenCode capture behavior, or ARC
accuracy/throughput.
