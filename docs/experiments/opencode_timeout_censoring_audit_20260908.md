# OpenCode timeout audit — 2026-09-08

Version 2 includes failed AIRV attempts, planned task counts, empty-result runs, and outer-cutoff receipts. The earlier Sept7 scan examined final rows only and therefore undercounted failures in AIRV runs. Counts identify stopping evidence, not hypothetical extra solves.

| Run / relative artifact | Final task rows / planned | Tasks with timeout evidence | Timeout, no prediction | Token-limit tasks | Pending workers at last checkpoint |
|---|---:|---:|---:|---:|---:|
| arc2_eval_support_fold_hard15_base27_rewrite_v1_20260907 / base27rewrite-r0/pilot/records.json | 2 / 15 | 10 | 10 | 10 | 14 |
| arc2_eval_support_fold_hard15_base27_v1_20260907 / base27-r0/pilot/records.json | 2 / 15 | 0 | 0 | 9 | 29 |
| arc2_eval_support_fold_hard15_evalsupport_grpo27_v1_20260907 / evalsupport-grpo27-r0/pilot/records.json | 1 / 15 | 0 | 0 | 2 | 29 |
| arc2_eval_support_fold_hard15_stagealigned_grpo27_v1_20260907 / stagealigned-grpo27-r0/pilot/records.json | 2 / 15 | 0 | 0 | 5 | 28 |
| arc2_eval_support_fold_hard15_stagealigned_matched_base27_v1_20260907 / stagealignedmatchedbase27-r0/pilot/records.json | 1 / 15 | 0 | 0 | 8 | 29 |
| arc2_eval_support_fold_hard15_stagealigned_stageonly_adapter27_v1_20260907 / stagealignedstageonly27-r0/pilot/records.json | 1 / 15 | 0 | 0 | 3 | 29 |
| arc2_eval_support_fold_hard15_v1_20260907 / concise9b-r0/pilot/records.json | 0 / 15 | 2 | 2 | 14 | 27 |
| opencode-v25-vast-l4x4-smoke-retry3-20260907 / final.records.json | 4 / 4 | 4 | 4 | 0 | — |
| opencode-v25-vast-l4x4-smoke-retry4-20260907 / final.records.json | 4 / 4 | 4 | 4 | 0 | — |
| opencode_9b_native_training15_20260907 / pilot/records.json | 15 / 15 | 5 | 5 | 1 | — |
| opencode_eval15_original_v3_seed20260908_20260907 / original_digits/pilot/records.json | 15 / 15 | 9 | 9 | 0 | — |
| opencode_eval15_original_v3_seed20260908_20260907 / v3_digits/pilot/records.json | 15 / 15 | 10 | 10 | 5 | — |
| opencode_eval15_original_v3_single_replication_20260907_run2 / original_digits/pilot/records.json | 15 / 15 | 7 | 7 | 0 | — |
| opencode_eval15_original_v3_single_replication_20260907_run2 / v3_digits/pilot/records.json | 15 / 15 | 10 | 10 | 5 | — |
| opencode_failure_replay14_20260907_retry2 / run/results/records.json | 14 / ? | 0 | 0 | 10 | — |
| opencode_failure_replay_budget_compare14_20260907 / run/results/records.json | 14 / ? | 0 | 0 | 9 | — |
| opencode_original_random_eval15_control_20260907 / pilot/records.json | 15 / 15 | 14 | 14 | 2 | — |
| opencode_reasoning_code_handoff14_20260907 / run/results/records.json | 14 / ? | 0 | 0 | 0 | — |
| opencode_reserved_delivery_canary_20260907 / pilot/records.json | 15 / 15 | 2 | 2 | 0 | — |
| opencode_rlm_exploratory_random_eval15_20260907 / pilot/records.json | 15 / 15 | 13 | 13 | 0 | — |
| opencode_rlm_public_eval120_20260907 / pilot/records.json | 2 / 120 | 0 | 0 | 0 | — |
| opencode_rlm_random_eval15_uncapped_20260907 / c68a1dcf6389626d59e649b20fbe2ffb550497619ab25a8ddcb3f2c6f3e7fbb8.records.json | 14 / 15 | 1 | 0 | 1 | — |
| opencode_rlm_training15_20260907 / pilot/records.json | 15 / 15 | 3 | 0 | 0 | — |
| opencode_tool_delivery_training15_20260907 / pilot/records.json | 15 / 15 | 3 | 2 | 0 | — |
| opencode_training_analysis_train15_20260907 / pilot/records.json | 15 / 15 | 2 | 2 | 0 | — |
| opencode_training_inspection_selected_eval15_20260907 / pilot/records.json | 15 / 15 | 13 | 13 | 1 | — |
| opencode_training_repl_train15_20260907 / pilot/records.json | 15 / 15 | 3 | 3 | 0 | — |
| opencode_visual_cascade_eval15_20260907 / cascade/pilot/records.json | 15 / ? | 8 | 8 | 0 | — |
| opencode_visual_cascade_eval15_20260907 / cascade/pilot/executable/records.json | 13 / 13 | 0 | 0 | 0 | — |
| opencode_visual_cascade_eval15_20260907 / cascade/pilot/visual/records.json | 15 / ? | 8 | 8 | 0 | — |
| opencode_visual_cascade_train15_20260907 / cascade/pilot/records.json | 15 / ? | 0 | 0 | 0 | — |
| opencode_visual_cascade_train15_20260907 / cascade/pilot/executable/records.json | 7 / 7 | 0 | 0 | 0 | — |
| opencode_visual_cascade_train15_20260907 / cascade/pilot/visual/records.json | 15 / ? | 0 | 0 | 0 | — |
| opencode_visual_correction_streamed_20260907 / 27b_images/pilot/records.json | 15 / ? | 0 | 0 | 1 | — |
| opencode_visual_correction_streamed_20260907 / 27b_text/pilot/records.json | 15 / ? | 0 | 0 | 3 | — |
| opencode_visual_eval15_20260907 / 27b_images/pilot/records.json | 15 / ? | 0 | 0 | 0 | — |
| opencode_visual_pair_20260907 / 9b_images/pilot/records.json | 15 / ? | 0 | 0 | 13 | — |
| opencode_visual_pair_20260907 / 9b_text/pilot/records.json | 15 / ? | 0 | 0 | 13 | — |
| opencode_visual_pair_v2_20260907 / 27b_images/pilot/records.json | 15 / ? | 0 | 0 | 0 | — |
| opencode_visual_pair_v2_20260907 / 27b_text/pilot/records.json | 15 / ? | 0 | 0 | 3 | — |
| opencode_visual_pair_v2_20260907 / 9b_images/pilot/records.json | 15 / ? | 1 | 1 | 4 | — |
| opencode_visual_pair_v2_20260907 / 9b_text/pilot/records.json | 15 / ? | 0 | 0 | 3 | — |
| opencode_visual_random_eval15_20260907 / 27b_images/pilot/records.json | 15 / ? | 0 | 0 | 2 | — |
| opencode_visual_residual_tools_20260907 / pilot/records.json | 3 / 3 | 2 | 2 | 0 | — |
| opencode_visual_seeded_tools_20260907 / pilot/records.json | 3 / 3 | 0 | 0 | 0 | — |
| qwen35_9b_concise_reasoning_distill_eval_v1_20260907 / concise9b-r0/pilot/records.json | 2 / 16 | 1 | 1 | 14 | 28 |
| qwen35_9b_concise_reasoning_distill_eval_v1_20260907 / concise9b-r1/pilot/records.json | 1 / 16 | 2 | 2 | 13 | 24 |
| qwen35_9b_reasoning_distill_eval_stratified15_v1_20260907 / reasondistill-r0/pilot/records.json | 0 / 15 | 0 | 0 | 15 | 31 |
| qwen35_9b_reasoning_distill_eval_stratified15_v1_20260907 / step5-r0/pilot/records.json | 0 / 15 | 0 | 0 | 0 | — |
| qwen35_9b_reasoning_distill_hard_mixed16_v1_20260907 / reasoning64_4k-r0/pilot/records.json | 0 / 16 | 0 | 0 | 16 | 29 |
| qwen35_9b_reasoning_distill_hard_mixed16_v1_20260907 / reasoning64_8k-r0/pilot/records.json | 0 / 16 | 1 | 1 | 8 | 31 |
| qwen38_27b_pseudocode_direct_self_distill_eval_v1_20260907 / direct27u16-r0/pilot/records.json | 4 / 16 | 0 | 0 | 1 | 29 |
| qwen38_27b_pseudocode_direct_self_distill_eval_v1_20260907 / direct27u32-r0/pilot/records.json | 5 / 16 | 0 | 0 | 4 | 26 |
| qwen38_27b_stage_aligned_grpo_rollouts_v1_20260907 / stagealigned-base27-r0/pilot/records.json | 5 / 32 | 0 | 0 | 29 | 0 |
| opencode_27b_v3_original_joint_eval15_v2_20260906 / frozen_remote/records.json | 15 / ? | 13 | 0 | 8 | — |
| opencode_27b_v3_original_joint_eval15_v2_20260906 / frozen_remote/v3-digits/records.json | 11 / 15 | 9 | 9 | 5 | — |
| opencode_27b_v3_original_joint_eval15_v2_20260906 / frozen_remote/v3-punctuation/records.json | 12 / 15 | 9 | 9 | 5 | — |
| opencode_27b_v3_original_joint_eval15_v2_20260906 / frozen_remote/original/records.json | 15 / 15 | 12 | 12 | 0 | — |
| opencode_original_fullconcurrency_eval15_20260906 / frozen_candidate/records.json | 15 / 15 | 8 | 8 | 0 | — |
| opencode_qwen38_27b_outer_airv_eval15_v2_20260906 / frozen_remote/airv27b-r0/pilot/records.json | 4 / 15 | 1 | 0 | 14 | 23 |
| opencode_v23_kaggle_submission_20260906 / kernel_output/opencode_fallback_records.json | 0 / 4 | 0 | 0 | 0 | — |
| opencode_v23_kaggle_submission_20260906 / kernel_output/opencode_retry_records.json | 0 / 4 | 0 | 0 | 0 | — |
| opencode_v3_dualseed_punctuation_airv_eval15_20260906 / frozen/records.json | 15 / ? | 14 | 0 | 12 | — |
| opencode_v3_thirdseed_evalmatched_train16_20260906 / frozen/old0/pilot/records.json | 16 / 16 | 7 | 7 | 5 | — |
| opencode_v3_thirdseed_evalmatched_train16_20260906 / frozen/third/pilot/records.json | 16 / 16 | 9 | 9 | 9 | — |
| opencode_v3_thirdseed_evalmatched_train16_20260906 / frozen/old1/pilot/records.json | 16 / 16 | 7 | 7 | 4 | — |
| opencode_v3_tripleseed_consensus_eval15_20260906 / frozen_candidate/records.json | 14 / ? | 11 | 0 | 9 | — |
| qwen35_9b_arc_grpo_eval_validation16_v1_20260906 / control_step5/records.json | 4 / 16 | 0 | 0 | 0 | 31 |
| qwen35_9b_arc_grpo_eval_validation16_v1_20260906 / frozen_remote/records.json | 3 / 16 | 0 | 0 | 0 | 31 |
| qwen38_27b_arc_grpo_eval_validation16_v1_20260907 / frozen_remote/grpo27-r1/pilot/records.json | 9 / 16 | 1 | 1 | 7 | 6 |
| qwen38_27b_arc_grpo_eval_validation16_v1_20260907 / frozen_remote/grpo27-r0/pilot/records.json | 11 / 16 | 1 | 1 | 9 | 3 |

Read the JSON for source hashes, explicit per-task evidence, budget/exit receipts, and missing IDs. No inference is made from similar elapsed seconds alone. Pending workers are from the last saved checkpoint; terminal receipts are needed before calling these interrupted. Valid budgeted scores are preserved. Uncapped quality, causal model rankings, and speed claims require matched controls and complete timing.

The old full120 RLM run was intentionally superseded. The new uncapped runs are interim snapshots. This audit does not feed held-out labels to workers.
