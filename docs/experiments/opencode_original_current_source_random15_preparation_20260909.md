# Fresh original-control preparation

Prepared bundle: [/media/jcole75/8T/arc2026-runs/opencode_original_current_source_random15_20260909_prepared/bundle](/media/jcole75/8T/arc2026-runs/opencode_original_current_source_random15_20260909_prepared/bundle).

The native importfix1 control bundle was copied with its manifest verified. Only PLAN.json and COMMANDS.json differ; every executable source file and every task input is byte-identical. A fresh isolated Python process imported the frozen driver, validated prompt-only inputs, and generated the original-policy command. It retains seed 20260910, c15, Qwen3.8-27B NVFP4, 65536 root context, 32768 output allowance, and the same 15 tasks/23 queries.

The established original policy retains a 1200-second stage limit and its rescue/direct-candidate procedures. It is outer-run uncapped, not stage-uncapped. The RLM candidate's no-task-timeout, training-context, artifact-watch, and compaction behavior remain intentional differences between complete approaches. Do not call this a single-factor policy ablation or hide stage censoring in the report.

Status: staged and queued behind the local shadow-screen gate. Ports 8046/8047 were checked free before staging; the frozen remote runner retains its empty-GPU admission check. The local dispatcher and observer are live. No model inference, score, completion time, or promotion claim exists yet. Queue evidence is in LOCAL_QUEUE_RECEIPT.json and GATE_STATUS.json beside the prepared bundle.

[Preparation receipt](/media/jcole75/8T/arc2026-runs/opencode_original_current_source_random15_20260909_prepared/PREPARATION_RECEIPT.json).
