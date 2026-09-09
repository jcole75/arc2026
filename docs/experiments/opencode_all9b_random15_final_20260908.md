# All-9B public random15 final result

The frozen Qwen3.5-9B BF16/MTP1 RLM run completed all 15 tasks (23 queries) with **0/15 official top-1 and top-2 points**, in **2832.251 seconds (47.204 minutes)** including server startup and admission. Generation exit code is zero and task/run deadlines were uncapped. It misses both the 6-point target and the 1050.266-second completion target.

| Configuration | Official top-2 | Startup-inclusive minutes | Points/hour |
|---|---:|---:|---:|
| Original 27B OpenCode | 3/15 | 35.01 | 5.142 |
| 27B text RLM | 7.5/15 | 130.63 | 3.445 |
| 27B vision RLM | 7/15 | 163.67 | 2.566 |
| All-9B text RLM | 0/15 | 47.20 | 0 |

All 15 task audits are protocol-clean. Eight task solvers remained unchanged stubs; seven tasks produced non-stub source but none passed all training pairs. Thus the zero score cannot be attributed solely to missing artifacts. The native continuation audit on two unchanged tasks confirmed compaction followed by a synthetic user message inviting clarification and a subsequent interactive stop. The autonomous artifact contract is a hypothesis to test, not an established fix for reasoning quality.

Reported completed-task usage is at least **36,382,521 tokens**: 35,353,169 prompt and 1,029,352 completion, or 2,425,501 tokens per task. These are provider/harness usage totals, not unique input tokens, exact GPU FLOPs, or exact helper-inclusive totals. The small model used substantially fewer output tokens than text27B but more repeated prompt tokens. Final HTTP/helper reconciliation remains separate.

The experiment is a system comparison: model family, BF16 versus NVFP4, speculative decoding and serving admission differ from the27B baseline. Both used the same fixed random15 panel and generation seed20260910 with15 workers. Six panel IDs have known prior collection exposure, so this is not an untouched confirmation result. Query labels stayed host-side and were used only for score calculation.

Authoritative receipts:

- `eval_out/opencode_rlm_all9b_random15_20260908/FINAL_SCORE_INDEPENDENT.json` binds the submission and challenge hashes and terminal clock.
- `eval_out/opencode_rlm_all9b_random15_20260908/FINAL_SOURCE_DELIVERY_AUDIT.json` binds final remote records SHA-256 `8d7d6e130f683123592b109514d831697ce69093806cc7aeb6132e2524dec2be` and records each task's source hash, training result, cleanliness and stage stop metadata.
- `HALF_BASELINE_CHECKPOINT_AUDIT.json` shows zero banked points by half the original baseline wall time.

The existing queue advanced normally to the27B nonthinking-compaction arm. The corrected9B contract ablation remains prepared, with a local training-only integration gate in progress. No completed score is claimed for that treatment.
