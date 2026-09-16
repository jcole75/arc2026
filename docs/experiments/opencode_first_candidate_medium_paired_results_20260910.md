# Medium reasoning paired results

The paired medium-reasoning run scored 2/15 official top-1 and top-2 (13.33%) in 994.98 seconds including startup and cleanup, or 7.24 official score points/hour. Two tasks and two queries completed; the denominator remains all 15 tasks and 23 queries. Cutoff artifacts were unchanged before and after shutdown.

Across the two seeds, medium scored 2 and 2 points versus 5 and 2 for the matched xhigh first-candidate configuration. This is the same exposed 15-task panel twice, not an independent confirmation. Medium did not improve score per hour, so we are retiring this branch.

This repeat consumed at least 7,288,811 tokens (6,823,463 prompt and 465,348 completion). Usage was captured for 215 of 240 requests; 25 incomplete streams mean the total is a lower bound. The matched xhigh repeat used 5,680,853 recorded tokens. The wire check confirmed medium reasoning, seed 20260909, and unchanged full output allowance: 32768 configured, 32000 on wire.

The next GH200 pilot keeps xhigh first-candidate delivery and reuses freed worker slots for an independent rotated sample on a task still unverified against its visible training examples. Concurrency remains 15, the maximum is two samples per task, and startup plus generation share the same 990-second budget. The question is whether spare capacity yields extra score before the deadline. No query labels or prior scored predictions guide scheduling or selection.

For actual four-L4 feasibility, private Kaggle version 3 is running with the canonical model alias and a synthetic evaluator workspace admission check before model startup. The old alias is rejected in the CPU test. The prior version failed before inference and provided no model score. Version 3 preserves the 30-minute public cap. These GH200 results are not L4 speed evidence, and the goal still requires 6/15 within half the original time, separate-panel confirmation, and real L4 evidence.

## Effective-effort audit

The exact deployed Qwen3.8 Jinja template (SHA25612827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce) defaults omitted reasoning_effort to xhigh with thinking enabled. Explicit medium reaches the template and changes its instruction, without a reasoning-token ceiling. Thus this comparison is a real instruction/effort ablation, not an ignored parameter and not a compute throttle. The full output allowance is unchanged (32768 configured,32000 on observed wire requests). Read-only source evidence is in `eval_out/opencode_medium_effective_template_audit_20260910/RECEIPT.json`.
