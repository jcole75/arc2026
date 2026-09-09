# Frozen pseudocode handoff coder recovery

This is a component diagnostic on an already exposed public-evaluation panel,
not an untouched confirmation or a qualifying end-to-end speed result.

The completed checkpointed 27B teacher produced 14 valid, protocol-clean
pseudocode artifacts on the original random15 panel. Task dd6b8c4b failed to
deliver a handoff. Selection for recovery uses only natural artifact completion
and protocol validation, never test scores or query answers. The original
failed run is preserved without modifying its terminal markers.

Both fresh coder arms receive exactly the same 14 artifacts and unchanged
prompt-only challenges. Run the original frozen 27B coder, then 9B coder,
with seed 20260910 and the original model/runtime settings. Requested
concurrency remains 15 (14 eligible tasks). Query answers remain host-only.

Score each arm against the original 15-task denominator, including zero for
the absent task. Charge the entire original teacher startup-inclusive
3964.910916 seconds to each reconstructed pipeline, plus that coder's startup
and generation time. Teacher time alone already exceeds the 1050.266322-second
target; this experiment estimates the cost and quality of the coding component.

Local bundle and receipts:
`/media/jcole75/8T/arc2026-runs/opencode_rlm_pseudocode_recovery_coders_random15_20260909/`.
Remote bundle:
`/lambda/nfs/east-3/arc2026-drm/bundles/opencode_rlm_pseudocode_recovery_coders_random15_20260909`.
Plan SHA256: ec902e503ea1d4dafb782d9976448b84bdc86f6e059dcb7dfd1fbfe8ab17f1a7.
Handoff SHA256: 9c2a76ce4863183f8c500d1ce56093bef4e683be3a9ab0655066d28b8ed2a0e9.

Validation: 30 cohort/controller tests passed. Read-only remote validation
verified source-container identities, runtime files, manifest hashes, original
panel denominator, and full teacher clock. No lifecycle actions occurred.
The declared predecessor is the existing autonomous27B run, so this diagnostic
cannot replace or overlap the active9B, transport check, or autonomous27B queue.
At this documentation checkpoint the bundle is staged, not dispatched; host
observer support is being completed before dispatch.


## Dispatch

The remote controller was dispatched at Unix 1788923274.750622 as PID316077.
Its live process and `queue_status.json` confirm `waiting_for_predecessor`:
the autonomous27B run must publish COMPLETED and release the GPU first.
The original plan hash is unchanged. No coder inference has started.

The host-only recovery observer is implemented separately from the frozen
original observer. It publishes immutable score checkpoints plus LIVE_STATUS
under the new archive; the dashboard now displays this queue and will show
its active coder task table when it starts. Its initial read-only sync
confirmed that both coder stage directories are absent, as expected while
queued. Runtime and score values remain unavailable until actual evidence.


## Continuous host observation

`arc-rlm-recovery-coder-observer-20260909.service` is running locally with
30-second polling. It only reads the named remote run and scores locally;
it cannot launch/restart/stop remote work. The first continuous sync passed
remote run/plan/handoff/teacher-clock binding checks. Unexpected task IDs in
predictions or records are rejected before scoring. Observation failures keep
the previous dashboard timestamp, which becomes visibly stale.

Validation passed: 19 observer tests (new recovery plus existing public
cross-model cases), one JavaScript handover test exercising the actual current
renderer, and 106 dashboard regression tests. Browser verification shows the
real queue. The renderer test confirms that a future active recovered9B coder
replaces completed9B metadata and opens the correct coder task detail route.
