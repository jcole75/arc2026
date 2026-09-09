# d35bdbdc supplemental native diagnostic recovery

**Recovery audit:** `2026-09-08T10:45:13.946973+00:00` UTC. This was a read-only remote export; it did not restart the run, execute the recovered source, or alter the original archive task.

The original archive for `d35bdbdc` had three protocol-unclean records and a valid records-only receipt, but no recorded session IDs. Its native export therefore said `not_available`, even though the task-scoped GH200 workspace contained an OpenCode database.

## Binding and recovery

The frozen challenge's canonical training fixture hash is `d500a072ca5816371f983772f0d08eefeeb8be2ce080a66000d89cf4d5dc1cf9`. The remote task fixture at `/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_public_eval120_uncapped_20260907/pilot/scratch/scratch_d35bdbdc/arc_data.json` has the same training hash; it has no test section. The frozen full-task content hash is `495ff6fe26d209691e5d50c0a32d723b8583c90fc05acd12a40fd23d459b4129`. The task-scoped DB has exactly one session, `ses_f7ff1da48ffeLBPMsS2uvcOLIQ`, with quick-check `ok`, 77 message rows, and 291 part rows. This binds the discovered session to the task without reading query labels or using predictions.

The existing collector's read-only `_remote_export` and `archive_task` paths wrote a separate immutable supplemental archive at `/media/jcole75/8T/arc2026-runs/opencode_rlm_public_eval120_uncapped_20260907/distillation_archive/recovered_native`. The filtered native SQLite payload is `1433600` bytes with SHA-256 `ab651f88d41d3c51a0953ddd971b990ad7e3eba8d2415cb5316f32651b5782dd`. It contains only the allowed native tables and the scoped session. The supplemental receipt verifies the manifest and trajectory archive; `query_labels_or_solutions_copied=false`.

The recovered item is explicitly marked `diagnostic_recovered`, `protocol_unclean`, `source_training_eligible=false`, and `public_prediction_eligible=false`. The original task marker, receipt, manifest, and records remain unchanged; the original `COMPLETE.json` SHA-256 is `ca349d9ebe0ea615f0d81253ea43f1b85957e3d498a577cfd25ad26b777e87b6`.

## Collector fix

`COMPLETE.json.status=complete` should mean that the archive receipt and all manifest hashes are valid. It should not imply that native traces exist or that the task was protocol-clean. Add separate fields to future receipts:

- `trace_completeness`: `full_native`, `records_only`, or `diagnostic_recovered`;
- `protocol_status`: `clean`, `unclean`, or `unknown`;
- `source_training_eligible`: an explicit boolean.

The verifier should continue to validate receipt/manifest hashes and `query_labels_or_solutions_copied=false`, while the dashboard reports native availability separately. For missing session IDs, a bounded task-scoped DB discovery can be allowed only after the frozen training-fixture hash matches; otherwise retain `records_only`/`unknown` rather than silently treating native data as absent.

Machine-readable details are in [the JSON audit](./opencode_rlm_d35_native_recovery_audit_20260908.json). The recovery index is at `/media/jcole75/8T/arc2026-runs/opencode_rlm_public_eval120_uncapped_20260907/distillation_archive/recovered_native/RECOVERY_INDEX.json` and the diagnostic binding receipt is at `/media/jcole75/8T/arc2026-runs/opencode_rlm_public_eval120_uncapped_20260907/distillation_archive/recovered_native/tasks/d35bdbdc/DIAGNOSTIC_STATUS.json`.
