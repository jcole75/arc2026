# Native original random15 dashboard provenance audit

This read-only audit compares the local dashboard projection, the 8T archive, and the registered remote controller for `opencode_original_random15_l4_native_tools_verified_20260908`. It did not read query solutions or model predictions.

At the audit time, remote controller PID `37639` was alive and had 15 direct worker children. The remote `pilot/records.json` still contained zero records and had the same hash as the initial checkpoint source. The dashboard therefore correctly showed a live 15-task run with 0 completed tasks and an interim checkpoint. The checkpoint's official top-1 and top-2 fields are null; its zero full-denominator fields mean “no completed tasks,” not a measured official score.

The current corrected namespace uses `CLOCK.json.run_origin_unix` and retains the earlier dispatch-origin receipt under the legacy namespace. The raw frozen challenge hash (`d4c93a…`) and canonical evaluator hash (`9e5155…`) are both present with distinct meanings. The corrected namespace contains one content-addressed receipt, so no duplicate checkpoint was found.

Three concrete contract gaps remain. The fallback controller does not write a final status or terminal marker. Once its PID disappears, the observer cannot distinguish a graceful final merge from a crash or externally interrupted run. A durable terminal receipt needs to be written after the final merge and include the observed exit classification.

The local `snapshot()` path also cannot prove liveness. With a fresh remote PID probe it returned `running`; without that probe, the same archive returned `synced` because there is no heartbeat or terminal marker. The dashboard must label that as a local archive projection or unknown state rather than treating `synced` as active.

Finally, the immutable receipt correctly exposes `official_top1_points=null` and `official_top2_points=null` while `score_status=interim`, but the dashboard arm aliases currently expose `official_top1=0.0` and `official_top2=0.0` from the interim full-denominator rate. Any consumer that ignores `score_status` can display an unfinished run as an official zero. Keep those official aliases null until a final receipt, or rename them as diagnostic interim values.

The focused dashboard tests passed: `5 passed, 48 deselected` for `tests/test_opencode_encoding_dashboard.py -k 'native or l4'`.

## Follow-up verification

After the observer and dashboard restart at 2026-09-08 08:00 UTC, the local API
projects the archive as `status=unknown`, `terminal_status=unknown`, and
`liveness=remote_controller_pid_probe_failed`. It no longer treats the stale
controller status file as proof that the remote run is still live. No terminal
receipt was found, so this is an unconfirmed outcome rather than a claim of
completion or failure. The archive contains 15 completed task records and one
immutable corrected-clock checkpoint with a banked and checkpoint-final
host-side score of 1.0/15 top-1 and 1.0/15 top-2; the nonzero task is `58490d8a`.
The checkpoint score and the run terminal state are intentionally separate.

Per-task rows now project the checkpoint receipt's top-1/top-2 fields instead
of leaving them null. The dashboard labels these columns `Official` when the
checkpoint is final and `Banked` for an interim checkpoint. Seeded
`solver_source_final` text is not counted as delivered code: the native run
currently reports one explicit non-stub delivery. The corrected run-origin
clock is `CLOCK.json.run_origin_unix=1788851848.9828825`; dispatch markers are
retained as conflicting provenance, and elapsed time is recomputed from the
cold origin to observation.
