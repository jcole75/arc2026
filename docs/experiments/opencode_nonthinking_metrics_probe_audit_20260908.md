# Nonthinking single-arm vLLM metrics probe audit — 2026-09-08

**Generated:** 2026-09-08 UTC
**Run:** `opencode_rlm_nonthinking_summary_random15_20260908`, arm `text`, observer PID `1072586`
**Scope:** read-only observer/archive review; no inference, container, or service mutation.

The machine-readable receipt is [METRICS_PROBE_AUDIT_20260908.json](../../eval_out/opencode_rlm_nonthinking_summary_random15_20260908/METRICS_PROBE_AUDIT_20260908.json).

The reported `PermissionError(1, Operation not permitted)` occurred during the second `sudo docker inspect` in the remote probe. The probe catches that `OSError` and returns an explicit `unavailable` observation without archiving it as a metrics sample. A later read-only probe succeeded, so this incident is consistent with a transient observation failure rather than a container restart or persistent endpoint failure. The current remote identity is container `cccd29cf858d1d866a0fd0557da13ff345d245c249995a8cf278d1ee0cd6717d`, status `running`, started at `2026-09-08T20:59:42.10790917Z`; it matches the arm start delta recorded by the observer. `/metrics` responded with `running_requests=2`, `waiting_requests=0`, and the required vLLM cumulative series.

At receipt generation the archived run had eleven successful raw metrics snapshots and an atomic `LATEST.json` pointer; the observer may add later snapshots. Every successful snapshot has the same container ID and `StartedAt`, matching the frozen run/arm/container/port bindings. The snapshots are therefore usable as identity-bound server-lifetime counter samples, with the existing limitations that they include preflight/compaction/in-flight work and are not per-item usage.

There is a separate persistent serialization bug in the successful probe path. At lines 206–211 of `scripts/observe_opencode_eval15_pair.py`, the probe constructs lowercase keys `status` and `running`; at lines 216–220 it emits `state.get("Status")` and `state.get("Running")`. Consequently, all nine archived `container_state_verified` objects contain `status: null` and `running: null`, even though the preceding guard had verified `state_after["Running"] is True`. The container ID and `StartedAt` fields are present and valid, so this is partial provenance metadata rather than evidence that the server was not running.

The future-only fix is to emit `state.get("status")` and `state.get("running")` (or read `state_after` directly), with a regression requiring `status == "running"` and `running is True` on an available probe. Existing immutable snapshots should remain unchanged and should be described as having partial status metadata. The transient unavailable observation should not be converted into an available sample.

The live validation receipt remains an available cumulative-counter sample, separate from completed-task token accounting and scoring. It must not be interpreted as an accuracy, billed-token, or per-task result.

Evidence includes the local [metrics repair receipt](../../eval_out/opencode_rlm_nonthinking_summary_random15_20260908/METRICS_REPAIR_RECEIPT_20260908.json), [live validation receipt](../../eval_out/opencode_rlm_nonthinking_summary_random15_20260908/SINGLE_ARM_METRICS_LIVE_VALIDATION.json), and the immutable snapshots under `/media/jcole75/8T/arc2026-runs/opencode_rlm_nonthinking_summary_random15_20260908/text/runtime_metrics_snapshots/`.

## Follow-up repair

The root agent corrected the emitted running-state keys and used the second Docker inspection for all emitted container-state fields. The actual probe-program regression now requires `running is True`, `status == "running"`, and the expected container ID. All 22 observer tests passed. A fresh live GH200 probe then produced valid state metadata with the same container/start binding. Evidence: `eval_out/opencode_rlm_nonthinking_summary_random15_20260908/SINGLE_ARM_METRICS_METADATA_VALIDATION.json` and its referenced attribution snapshot. Earlier snapshots were not rewritten.
