# Replacement OpenCode confirmation panel (2026-09-12)

**September 14 status correction:** This panel is frozen but is **not an
independent confirmation panel for the newer c15 harness program**. Three of
its task IDs (`135a2760`, `a395ee82`, `c4d067a0`) overlap the 30-task panel
used by the current DSL and admission-order comparisons. The
[label-free capacity audit](opencode_confirmation_capacity_after_c15_20260914.json)
finds only 12 public-evaluation tasks remaining after all earlier exclusions
and this newer panel. All 120 public-evaluation tasks also have prior direct
generation/scoring evidence. Keep the original frozen artifact for historical
reproducibility; do not use its “confirmation15” name as evidence of new
independence or choose replacement tasks by observed score.

The previously frozen `opencode_rlm_matched_public_pairs_20260908/confirmation15` is disjoint from the September 8 random15 panel but shares **five task IDs** with the September 12 public30 panel now used to make policy and runtime decisions: `0934a4d8`, `3e6067c3`, `5dbc8537`, `9aaea919`, `edb79dae`. It therefore cannot serve as a wholly separate confirmation of decisions made on public30. It remains deferred and unchanged.

The replacement is frozen in [opencode_confirmation15_public30_disjoint_20260912.json](opencode_confirmation15_public30_disjoint_20260912.json) (SHA-256 `170e32e071f895035d0bfce3f737991a69aeb22df1cc6b04c02ba05cd94e7d2e`). Its prompt-only challenges are in `eval_out/opencode_confirmation15_public30_disjoint_20260912/challenges.json`, with the challenge digest recorded in the manifest. The reproducible selection command is `python3 scripts/freeze_opencode_confirmation15_20260912.py`; it rejects changes to any existing frozen artifact.

Selection used only task IDs, the pinned 120-task challenge file, and existing task-ID exposure records. It excluded the current random15 and public30 panels, earlier holdout30 and smallest15 panels, the older deferred confirmation15, and all 51 IDs in the classified training/collection exposure union. A seeded sample selected 15 of the remaining 16 IDs. The selected tasks contain **19 test outputs**; an output-weighted 40% threshold would require **8/19** correct. This is a confirmation panel, not a representative draw from all 120 public-evaluation tasks.

No query labels, scores, or solutions were read to select the panel, and no solver has run on this replacement. The historical provenance audit records prior generation and scoring somewhere in the archive for all 120 public-evaluation IDs; this panel is **not historically untouched**. Known project training/collection task-ID overlap is zero. An exact canonical-JSON comparison against the 1,000-task `data/arc-agi-2_training_challenges.json` (SHA-256 `779eaba89790ebad9af02514a7efc0aefaf2cf8236f046a31bbf8b9ec48f20f5`) found **0 identical tasks** and **0 identical demonstration pairs among the selected panel's 47 pairs**. This does not prove content disjointness from every other training source or base-model pretraining. Freeze future training/distillation exclusions to include these 15 IDs before claiming a training-disjoint confirmation.
