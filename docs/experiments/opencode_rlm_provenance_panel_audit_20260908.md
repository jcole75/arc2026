# Qwen3.8-27B RLM provenance and panel audit — 8 September 2026

Audit updated at **2026-09-08T03:09:32.052867Z**. This is a label-safe metadata audit. It uses task identifiers, frozen plans/manifests, terminal markers, record/submission coverage metadata, aggregate score metadata, and test-list lengths. It does not read query labels or copy query inputs/outputs into the confirmation bundle, and it does not launch or change any run.

The current RLM bundles invoke the recorded `qwen38-nvfp4` model ID through the `qwen38-nvfp4-opencode-taskgroup-c30` service. The bundle `run.sh` files contain no adapter or checkpoint argument. The archived server command records also report model path `/models/Qwen3.8-27B-NVFP4`, served name `qwen38-nvfp4`, compressed-tensors quantization, and the expected container name. This is configuration/container provenance only: no adapter is configured, while the remote weight contents and pretraining data remain unknown. The audit checked only small run metadata and did not hash the large model weights during inference.

## Planned versus observed prior coverage

The six v3 manifests and holdout30 manifest plan **120/120** public-evaluation task IDs. Plan membership alone is not treated as proof of execution. I checked the fixed archive roots named in the machine-readable report. Every v3 arm and both holdout halves has a `GENERATION_FROZEN` marker, `GENERATION_EXIT_CODE=0`, a records file whose top-level task IDs cover its 15-task panel, a submission whose task keys cover the same panel, and publication receipt metadata. The archived `CURRENT_FRONTIER.json` supplies aggregate score evidence for every one of those completed arms; its top-level flag records that labels were used locally only.

| archived panel | planned IDs | directly generated | directly scored | aggregate top1/top2 points by arm |
| --- | ---: | ---: | ---: | --- |
| opencode_pseudocode_opencode_v3_eval15_20260906 | 15 | 15 | 15 | seedede-r0: 3.0/3.0; seedede-r1: 3.0/3.0 |
| opencode_pseudocode_opencode_v3_eval15_batch2_20260906 | 15 | 15 | 15 | seedede2-r0: 3.0/3.0; seedede2-r1: 2.6666666666666665/2.6666666666666665 |
| opencode_pseudocode_opencode_v3_eval15_batch3_20260906 | 15 | 15 | 15 | seedede3-r0: 3.0/3.0; seedede3-r1: 3.0/3.0 |
| opencode_pseudocode_opencode_v3_eval15_batch4_20260906 | 15 | 15 | 15 | seedede4-r0: 2.0/2.0; seedede4-r1: 1.0/1.0 |
| opencode_pseudocode_opencode_v3_eval15_batch5_20260906 | 15 | 15 | 15 | seedede5-r0: 1.0/1.0; seedede5-r1: 0.0/0.0 |
| opencode_pseudocode_opencode_v3_eval15_batch6_20260906 | 15 | 15 | 15 | seedede6-r0: 1.0/1.0; seedede6-r1: 1.0/1.0 |
| arc2_holdout30_batch1_20260906 | 15 | 15 | 15 | holdout1-r0: 1.0/1.0 |
| arc2_holdout30_batch2_20260906 | 15 | 15 | 15 | holdout2-r0: 0.0/0.0 |

Thus the named archive provides direct generated evidence for **120/120** IDs and aggregate score evidence for **120/120** IDs. The audit does not generalize this result to other queued or cancelled studies outside these fixed roots. If a planned panel had no matching terminal records, it would be reported as unknown rather than historically fresh.

The current random15 has direct prior-evaluation evidence for **15/15** IDs and **6/15** overlap with conservative public-evaluation training/collection exposure. Those exposed IDs are `4c7dc4dd, 6e4f6532, 8e5c0c38, 8f3a5a89, db695cfb, dd6b8c4b`. The full120 has **51/120** such exposure by task ID. These corpus/support artifacts establish exposure, not training of the served weights.

The conservative exposure union contains **51 IDs**. It includes the full-context AWBC corpus, verifier/write-tool AWBC corpora, and the public-evaluation support GRPO rollout panel. The current bundle has no adapter configured; the actual served weight/pretraining lineage is unknown.

## Frozen confirmation panel

The frozen [`PANEL_MANIFEST.json`](/home/jcole75/arc2026/eval_out/opencode_rlm_confirmation_eval15_20260908/PANEL_MANIFEST.json) retains SHA-256 `078410a2131ea72af093bd1ec0ab8fc2cad99d49885ef7159d80f461b6e3e98c` and the original 15 selected IDs. It contains task IDs and provenance only; it contains no grids, query inputs, or query outputs. The selection metadata remains seed `20260908`, frozen at `2026-09-08T02:48:43.438501Z`, with **35** candidates in the frozen eligibility inventory and **24** metadata-only test queries.

Selected IDs: `0934a4d8, 142ca369, 20a9e565, 21897d95, 271d71e2, 38007db0, 3e6067c3, 5961cc34, 5dbc8537, 64efde09, 8b7bacbf, 9aaea919, cb2d8a2c, cbebaa4b, edb79dae`.

The selected IDs have **15/15** direct generated coverage and **15/15** aggregate score coverage in the archive audit. They remain disjoint from the scanned training/collection exposure union (**0/15 overlap**) and were frozen before the uncapped full120 results were used (**full120 results were not used for selection**). These IDs are **not historically untouched**, because the direct archive evidence establishes prior evaluation. Model pretraining and weight-training content remain unknown; that separate uncertainty does not erase the observed evaluation history.

## Run snapshots at the audit update

- Current uncapped random15: `complete`, `15/15` tasks, `6.5` top-2 points in the status snapshot.
- Uncapped full120: `running`, `5/120` tasks; the status snapshot may still be partial while the run is active.

The machine-readable audit is [`opencode_rlm_provenance_panel_audit_20260908.json`](/home/jcole75/arc2026/docs/experiments/opencode_rlm_provenance_panel_audit_20260908.json). It records the fixed roots, marker/coverage checks, aggregate score provenance, source hashes, and the lightweight remote identity check.

## Interpretation

The direct evidence supports calling the six v3 panels and both holdout halves completed prior evaluations. It does not support calling every planned or queued experiment historically evaluated, and it does not prove what data are present in the served model's pretraining or weights. The confirmation panel is a selection holdout from the current/full120 protocol, with its IDs fixed before full120 results were used; it is not presented as a historically untouched benchmark.
