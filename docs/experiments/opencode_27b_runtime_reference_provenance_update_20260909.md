# OpenCode score provenance reconciliation

Generated `2026-09-09T08:01:15.139015+00:00`. This supplemental audit resolves the prior raw/canonical hash discrepancy using host-side scoring only. No query labels or predictions were sent to a solver.

The immutable matched-original score snapshot is `live_score/checkpoints/original/00000017-71b114...json` (SHA256 `4cc5b3c1...`). The current `original/pilot/submission.json` raw hash is `e713a4fa...`, but its canonical parsed-JSON hash is `71b1147042...`, exactly matching the checkpoint filename, checkpoint payload, records metadata, `LIVE_SCORE.json`, and final comparison.

Independent host recomputation from the canonical-bound submission gives:

- matched original: **3.0/15 top1, 3.0/15 top2**; checkpoint 2100.257888317108 s, terminal CLOCK 2100.5326447486877 s;
- matched RLM: **7.5/15 top1, 7.5/15 top2**; checkpoint 7836.993706226349 s, terminal CLOCK 7837.533213853836 s;
- autonomous27B: **7.5/15 top1, 7.5/15 top2**; checkpoint 10063.396162509918 s, terminal CLOCK 10064.0446870327 s.

The old half-budget snapshot is retained as interim evidence only (`status=running`, `all_arms_frozen=false`). The prior comparison report was copied before correction to `opencode_27b_runtime_reference_comparison_20260909_pre_provenance.*`.

Machine-readable evidence: [JSON](</home/jcole75/arc2026/docs/experiments/opencode_27b_runtime_reference_provenance_update_20260909.json>).
