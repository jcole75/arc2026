# Native compaction pair metadata audit (2026-09-09)

Status: **prepared, not dispatched**. This audit covers the separate metadata revision at `/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_native_continue_random15_20260909_metadata_v3`. No inference, GPU, remote mutation, or queue action occurred. The original prepared archive remains unchanged.

The first `_metadata_v2` preparation is retained but explicitly superseded by `SUPERSEDED_BY.json` because it used a newer working-tree driver, dropped the operational `single_arm_command_reference`, and left a non-null transport-canary gate. It must not be dispatched. The corrected archive is the separate `_metadata_v3` root.

The corrected plans remove stale inherited control/result references from the autonomous and nonthinking-summary preparations. They identify a fresh matched pair: both arms keep the same random15 inputs, seed 20260910, Qwen3.8-27B settings, c15, context/output budgets, `qwen27_nonthinking_matched`, and autonomous artifact contract; treatment alone retains `--native-compaction-continue`. `public_eval_single_arm=true` and `single_arm_command_reference=matched_public_rlm_plus_compaction` are intentional operational settings for each separate bundle, not a historical comparison claim.

The actual frozen driver now sees `predecessor_gate=null`, so it uses its ordinary `TERMINAL` then `COMPLETED` path. Control is chained after `/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_pseudocode_recovery_coders_random15_20260909`; treatment is chained after `/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_27b_native_continue_control_random15_20260909`. The earlier transport canary is preserved under `transport_canary_evidence` and is explicitly non-gating. At audit time the recovery-coder local queue was `waiting_for_predecessor` with no local `TERMINAL` or `COMPLETED`, so neither arm is dispatch-ready.

## Verification

- Original and v3 control argv are byte-identical: `6311158c8e40371210b739baa3fe942dc96dbe4ad65397de1984f6fc60702f91`.
- Original and v3 treatment argv are byte-identical: `22835f605b6a5cf397c0cc0621cb5097fea519c9a5f23dded54076cde8414d2a`.
- Both role source snapshots, driver patches, inputs, and selected runtime files match the original prepared pair byte-for-byte.
- Imported v3 frozen drivers passed synthetic predecessor checks for missing markers, `TERMINAL` only, valid `TERMINAL+COMPLETED`, and `FAILED` after completion.
- Exact remote probes on `ubuntu@192.222.56.189` found both planned bundle and output paths absent; this was read-only and is not a dispatch.
- Preparation receipt SHA256: `6fb4f2491354c44fc2ef14f4ffcd36203e5931ae88a028691af473dfbfc441f8`.
- Machine-readable receipt: [opencode_rlm_27b_native_compaction_metadata_v3_20260909.json](/home/jcole75/arc2026/eval_out/opencode_rlm_27b_native_compaction_metadata_v3_20260909.json).

The recovery-coder completion remains the required external gate. No public result or score claim is attached to this preparation.

## Root dispatch after independent review

Both waiting controllers were dispatched after root independently rechecked all manifest entries, unchanged generation argv, predecessor fixtures including symlinks, and the remote source container's image, command and mounts. Control PID `425814` and treatment PID `425822` were live with `QUEUED` markers and no `STARTED` marker at dispatch. The actual execution chain is autonomous27B → recovered27B coder → recovered9B coder → fresh control → native-continuation treatment. No frozen predecessor was changed.

Host observers are running as `arc-native-compaction-control-observer-20260909.service` and `arc-native-compaction-treatment-observer-20260909.service`. Local controls are `eval_out/<run_id>` with a `bundle` link to the reviewed metadata_v3 source. Dispatch receipts bind each exact plan and manifest. Preparation-only statements above describe the earlier audit boundary.

[Root dispatch receipts](/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_native_continue_random15_20260909_metadata_v3/ROOT_DISPATCH_RECEIPTS.json). This is queued work, not a performance result.
