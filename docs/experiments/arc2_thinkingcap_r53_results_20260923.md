# R53 matched model comparison: completed

R53 completed at approximately 23:22 UTC on September 23. The unmodified Qwen3.8-27B NVFP4 base scored 10/50 and ThinkingCap scored 5/50 under the same corrected policy and one-hour arm budget. ThinkingCap gained one output and lost six, with four shared solves. This one seed does not support replacing the base with ThinkingCap. It compares models, not an RL checkpoint.

| Arm | Exact top-2 outputs | Charged time | Correct outputs/hour | Actual attempted outputs | Solver-written outputs | Training-verified outputs | Evaluator errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Unmodified base | 10/50 (20%) | 3585.05s | 10.04 | 50/50 | 29/50 | 26/50 | 0 |
| ThinkingCap | 5/50 (10%) | 3578.07s | 5.03 | 50/50 | 27/50 | 21/50 | 0 |

Top-1 equaled top-2 in both arms. Both attempted and returned all 50 output rows, with no evaluator errors or deadline skips. Both native solver acceptance gates and final tool/execution-integrity audits passed. Initial system-prompt and tool-schema hashes matched. Solver-written and training-verified coverage are diagnostics, not additional correct query outputs.

Review of the six lost output traces found four from training-verified but query-incorrect solvers across three tasks, and two from a task that never produced a solver. Those are model outcomes, not a newly detected parser or evaluator failure. This review does not identify a single causal explanation for the score difference.

Completed-request token usage:

| Arm | Completed requests | Completion tokens | Reasoning tokens | Answer/tool tokens | Incomplete captures |
| --- | --- | --- | --- | --- | --- |
| Unmodified base | 361 | 2,389,267 | 2,233,383 | 155,884 | 52 |
| ThinkingCap | 432 | 2,278,551 | 2,102,345 | 176,206 | 49 |

ThinkingCap reported 5.9% fewer aggregate reasoning tokens and 21.3% fewer per completed request, while completing 19.7% more requests. Requests and trajectories differ, and incomplete captures do not provide full interrupted-generation accounting. These figures therefore are not a matched-request measurement of the author's claimed token savings. On this fixed-hour comparison, lower reasoning use did not translate into more correct outputs.

The charged arm clock includes server startup, the training-only solver acceptance canary, evaluation, and shutdown. The canary's solved output is excluded from the 10/50 efficacy score. The panel comprises 30 official public evaluation tasks with 50 outputs; it remains excluded from RL, but repeated development use means it is not an untouched final test.

Authoritative receipts: `/lambda/nfs/east-3/arc2026-drm/runs/arc2_thinkingcap_matched_holdout30_r53_20260923/work/compare/RESULT.json`, per-arm `SCORE.json`, `ACCEPTANCE.json`, and `eval/EXECUTION_INTEGRITY.json` / `TOOL_INTEGRITY.json`. The service exited successfully and its model server was cleaned up. See [the corrected-policy deployment record](arc2_rlvr_eval_repair_r52_20260923.md).
