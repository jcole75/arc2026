# Qwen3.8-27B RLVR checkpoint-48 matched dev8 result

- Panel: frozen task-disjoint development dev8, 8 tasks / 8 outputs.
- Shared startup-through-cleanup clock: 1701.7 seconds.
- Base: top-1/top-2 **4/8 and 4/8**; 466,748 tokens; arm wall 1035.3s.
- Checkpoint 48: top-1/top-2 **4/8 and 4/8**; 539,747 tokens; arm wall 1550.4s.
- Checkpoint token delta: **+15.6% total**, including **+30.2% completion tokens**.
- Checkpoint arm wall-time delta: **+49.7%**.
- Common solves: 0ca9ddb6, 3ac3eb23, b91ae062. Base-only: 2697da3f. Checkpoint-only: cb227835.

The checkpoint tied base accuracy while consuming more tokens and taking longer. The promotion gate failed. Stop this RL recipe and do not spend the frozen holdout30 confirmation.

Generation completed successfully for both arms. The launcher failed afterward because its bundled scorer path was absent; immutable records were independently host-scored with the repository scorer, with no generation rerun.
