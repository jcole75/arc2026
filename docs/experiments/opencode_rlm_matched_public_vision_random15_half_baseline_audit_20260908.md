# Vision random15 half-baseline checkpoint audit

Generated 2026-09-08T17:53:34.054798+00:00. This is a read-only audit of the active public-evaluation vision arm `opencode_rlm_matched_public_vision_random15_20260908` against the matched original arm's half-baseline threshold.

## Result at the required time

The matched-original threshold is **1050.266322374344 startup-inclusive seconds**. The vision arm's global clock started at Unix `1788888523.4218686`, making the exact threshold Unix time `1788889573.6881909` (`2026-09-08T17:46:13.688191+00:00`).

The latest immutable host-score checkpoint at or before that threshold was sequence 2 at **889.883521s**, with **1.0/15 official-equivalent top-2 points** and one completed task. The next immutable checkpoint was sequence 3 at **1079.785889s**, with 2.0/15 points, but it arrived **29.519567s after the threshold**.

Therefore, the exact durable score banked by the time gate was **1.0/15**, and the 6.0-point target was not met. The 2.0-point checkpoint is a later result and cannot be credited to the half-baseline deadline.

## Binding evidence

- Frozen plan: `/home/jcole75/arc2026/eval_out/opencode_rlm_matched_public_vision_random15_20260908/PLAN.json`; SHA-256 `734f265deec6618789e798d0c6e43145e492670047b01a4e6c969ffdb74d9b16`.
- Dispatch receipt: `/home/jcole75/arc2026/eval_out/opencode_rlm_matched_public_vision_random15_20260908/DISPATCH_RECEIPT.json`; SHA-256 `a73abac0e4e2ebdf7f39eb56aa497d93b64599eda85c372cafc096c9eed22288`; its plan and challenge hashes match the frozen plan.
- Checkpoint directory: `/home/jcole75/arc2026/eval_out/opencode_rlm_matched_public_vision_random15_20260908/live_score/checkpoints/vision_public`. Sequence 2 file SHA-256 `2c9b9a696da0455f27460b07b29425b5ff37fb7d530c5d9c75f5799570d30110`; sequence 3 file SHA-256 `481b76910e2befb04cf70b7e2745ffb1d913a77e15b4ce8e3cf25a0a506cc109`.
- Remote records, submission, and pilot log were read-only hashed and matched the 8T archive. Records/submission/pilot-log mtimes were `1788889603.2026`, `1788889603.2246`, and `1788889603.5595`, all after the threshold.
- The remote run remains active; no terminal marker or final score was used.

## Dashboard distinction

`/home/jcole75/arc2026/eval_out/opencode_rlm_matched_public_vision_random15_20260908/HALF_BASELINE_DASHBOARD_OBSERVATION.json` is explicitly marked `provisional_observation_not_checkpoint_gate_audit`. Its synced snapshot was at 1081.914456s and showed 2.0 points, after the threshold. It is useful for live progress but cannot replace the immutable checkpoint bracket above.

## Limits

There is no immutable receipt exactly at 1050.266322s. A model answer could theoretically have been generated but not published between sequence 2 and sequence 3; the evidence cannot reconstruct that uncheckpointed state. The claim here is specifically the durable host-score bank at the deadline: 1.0 point.

The run is public evaluation random15, with scoring performed host-side. Query labels and solutions were absent from the remote bundle and generation process.

Structured evidence: `/home/jcole75/arc2026/docs/experiments/opencode_rlm_matched_public_vision_random15_half_baseline_audit_20260908.json`.
