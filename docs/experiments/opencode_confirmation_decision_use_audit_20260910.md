# Confirmation-panel decision-use audit for current OpenCode research

**Audit date:** 2026-09-10  
**Scope:** current first-candidate/thinking-repair, visible-context preload, step-3 threshold, and training-only watcher/salvage decisions. This audit reads decision documents and explicit panel metadata only. It does not read `challenges.json`, query labels, predictions, submission grids, query answer files, or per-task result traces.

## Finding

The current OpenCode research panel and `confirmation15` are task-ID disjoint: **0/15 overlap**. The current first-candidate, preload, and step-3 bundles all bind the same exposed random15 metadata: challenge SHA `d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0`, 15 tasks, 23 query rows, and panel-selection seed `202609072127`. Their `SOURCE_PANEL_MANIFEST.json` is SHA-256 `9efad2b107f94130711761b14e9d606f28d881897ec823d3e5a3b229b2385e5e` and explicitly says the panel is not historically untouched and contains no query labels.

The confirmation manifest is SHA-256 `078410a2131ea72af093bd1ec0ab8fc2cad99d49885ef7159d80f461b6e3e98c`; it has 15 different task IDs, 24 metadata-only queries, no labels or outputs in the bundle, and `historical_untouched_claim=false`. Its selection records `full120_uncapped_results_used=false` and `score_or_answer_filter=false`. The confirmation panel is therefore separate from the current research panel at the task-ID level, but it is not model-unseen or historically untouched.

The current candidate decisions **did use per-task trajectory evidence from the exposed research panel**. The early-runnable prompt specification names `4c7dc4dd`, `8e5c0c38`, and `981571dc` and uses their late source-write timing to motivate an executable checkpoint ([`opencode_27b_early_runnable_checkpoint_prompt_spec_20260909.md:10-31`](opencode_27b_early_runnable_checkpoint_prompt_spec_20260909.md)). All three IDs are in the current random15 metadata. The triage decision then explicitly uses the `8e5c0c38` content audit to select an early-runnable intervention ([`opencode_task_triage_protocol_20260909.md:217-241`](opencode_task_triage_protocol_20260909.md)). The visible-preload design likewise derives its proposed treatment from a 15-task initial-turn/read audit ([`opencode_rlm27_visible_context_preload_design_20260910.md:6-14`](opencode_rlm27_visible_context_preload_design_20260910.md)). These are legitimate label-safe development decisions, but they mean the current candidate is tuned from random15 traces.

I found no confirmation task ID in the reviewed current decision documents, and the plans explicitly state that query labels, query solutions, and public outcomes were excluded from generation and selection. The triage protocol also states that random15 and confirmation outcomes are not used to fit, calibrate, threshold, or explain its screen ([`opencode_task_triage_protocol_20260909.md:12-16`](opencode_task_triage_protocol_20260909.md)). Those are useful protocol assertions. They do not prove that no historical confirmation trace was inspected elsewhere, because the readiness audit identifies the absence of a complete research-program use log ([`opencode_confirmation_panel_readiness_20260909.md:25-31`](opencode_confirmation_panel_readiness_20260909.md)).

## Panel comparison

| Metadata | Current first-candidate/preload/step-3 panel | Existing `confirmation15` |
|---|---:|---:|
| Task count | 15 | 15 |
| Query metadata count | 23 | 24 |
| Panel manifest SHA | `9efad2b107f94130711761b14e9d606f28d881897ec823d3e5a3b229b2385e5e` | `078410a2131ea72af093bd1ec0ab8fc2cad99d49885ef7159d80f461b6e3e98c` |
| Task-ID overlap | **0/15** | **0/15** |
| Query labels/outputs in transferable manifest | false/false | false/false |
| Historical untouched claim | false | false |

The current panel manifest describes uniform sampling without size, difficulty, score, or query-answer filtering. The confirmation manifest describes exclusion of random15, holdout30, prior smallest15, and known public-evaluation training/collection exposure. The separate provenance audit reports six conservative training/collection-overlap IDs in random15 and zero in confirmation15, while also reporting prior evaluation coverage for both panels ([`opencode_rlm_provenance_panel_audit_20260908.md:24-34`](opencode_rlm_provenance_panel_audit_20260908.md)).

## Historical full-120 aggregate influence

The evidence supports a narrow claim: the confirmation panel was frozen before the full-120 results and its selection did not use a score or answer filter. The readiness record also says the full-120 retention archive reserved the confirmation IDs for future-training exclusion, and that no training dataset or training run had started ([`opencode_confirmation_panel_readiness_20260909.md:37-45`](opencode_confirmation_panel_readiness_20260909.md)). This separates aggregate full-120 selection influence from later exposure.

It does **not** establish that the full-120 aggregate was irrelevant to every later research decision. The readiness document correctly distinguishes “full-120 results were not used for selection” from a complete audit of later prompt, policy, checkpoint, or routing choices ([`opencode_confirmation_panel_readiness_20260909.md:25-31`](opencode_confirmation_panel_readiness_20260909.md)). The current first-candidate decisions are instead trace-driven by random15 observations, as documented above.

## Decision-use classification

- **Confirmation15 task overlap:** none with current first-candidate/preload/step-3 research; this task-ID separation is verified from the two frozen manifests.
- **Confirmation15 aggregate-result use for panel selection:** no evidence; the confirmation manifest says full-120 results and score/answer filters were not used.
- **Current random15 per-task trace use:** yes. Late source-write/read/re-grounding observations from random15 were used to motivate early executable delivery, visible preload analysis, and watcher/step-threshold choices.
- **Confirmation15 per-task trace use in those current choices:** no positive evidence in the reviewed decision documents; no complete global use log exists, so this remains unproven rather than certified.
- **Model-unseen status:** false for confirmation15 and current random15. Both have prior evaluation evidence; the served model's pretraining/weight lineage remains unknown.

## Actionable protocol

Treat the current first-candidate/preload/step-3 results as **prior-evaluated, training/collection-disjoint exploratory research on random15**, with explicit reuse of random15 per-task traces. Keep confirmation15 reserved for a frozen stateless candidate comparison. Before calling that result independent, attach a narrow candidate-use ledger covering prompt, policy, checkpoint, routing, and operational-limit decisions; record whether any confirmation task outcome or trace was consulted. If that ledger cannot be completed, report confirmation as a prior-evaluated replication with unknown tuning separation, matching the existing readiness rule ([`opencode_confirmation_panel_readiness_20260909.md:82-93`](opencode_confirmation_panel_readiness_20260909.md)).

The step-3 plan's threshold is a research factor, not evidence of confirmation independence: its metadata explicitly says three unchanged solver steps request an earlier provisional program while preserving unrestricted same-session thinking repair and full output allowance. That distinction should remain in any later promotion report.
