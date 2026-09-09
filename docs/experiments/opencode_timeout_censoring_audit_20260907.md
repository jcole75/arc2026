# OpenCode timeout audit — 2026-09-07

> Superseded by the [expanded Sept8 audit](opencode_timeout_censoring_audit_20260908.md). This first pass omitted failed AIRV attempts stored in metadata and zero-final-record runs. Its no-timeout rows are not a clean bill of health.

The prior public RLM result was heavily censored by task deadlines. Existing scores remain budgeted measurements; claims about uncapped capability and intrinsic model/strategy rankings require reconsideration. Successful predictions are not invalidated by another task timing out.

Task counts below deduplicate shared query receipts. Exact duplicate files are counted once. A timeout can be followed by recovery, so timed-out tasks are not synonymous with failed tasks.

| Run / artifact | Tasks | Explicit timeout | Timeout, unverified | Timeout, no prediction |
|---|---:|---:|---:|---:|
| arc2_eval_support_fold_hard15_base27_rewrite_v1_20260907 / pilot | 2 | 0 | 0 | 0 |
| arc2_eval_support_fold_hard15_base27_v1_20260907 / pilot | 2 | 0 | 0 | 0 |
| arc2_eval_support_fold_hard15_evalsupport_grpo27_v1_20260907 / pilot | 1 | 0 | 0 | 0 |
| arc2_eval_support_fold_hard15_stagealigned_grpo27_v1_20260907 / pilot | 2 | 0 | 0 | 0 |
| arc2_eval_support_fold_hard15_stagealigned_matched_base27_v1_20260907 / pilot | 1 | 0 | 0 | 0 |
| arc2_eval_support_fold_hard15_stagealigned_stageonly_adapter27_v1_20260907 / pilot | 1 | 0 | 0 | 0 |
| opencode-v25-vast-l4x4-smoke-retry3-20260907 / opencode-v25-vast-l4x4-smoke-retry3-20260907 | 4 | 4 | 4 | 4 |
| opencode-v25-vast-l4x4-smoke-retry4-20260907 / opencode-v25-vast-l4x4-smoke-retry4-20260907 | 4 | 4 | 4 | 4 |
| opencode_9b_native_training15_20260907 / pilot | 15 | 5 | 5 | 5 |
| opencode_eval15_original_v3_seed20260908_20260907 / pilot | 15 | 9 | 9 | 9 |
| opencode_eval15_original_v3_seed20260908_20260907 / pilot | 15 | 10 | 10 | 10 |
| opencode_eval15_original_v3_single_replication_20260907_run2 / pilot | 15 | 7 | 7 | 7 |
| opencode_eval15_original_v3_single_replication_20260907_run2 / pilot | 15 | 10 | 10 | 10 |
| opencode_failure_replay14_20260907_retry2 / results | 14 | 0 | 0 | 0 |
| opencode_failure_replay_budget_compare14_20260907 / results | 14 | 0 | 0 | 0 |
| opencode_original_random_eval15_control_20260907 / pilot | 15 | 14 | 14 | 14 |
| opencode_reasoning_code_handoff14_20260907 / results | 14 | 0 | 0 | 0 |
| opencode_reserved_delivery_canary_20260907 / pilot | 15 | 2 | 2 | 2 |
| opencode_rlm_exploratory_random_eval15_20260907 / pilot | 15 | 13 | 13 | 13 |
| opencode_rlm_public_eval120_20260907 / pilot | 2 | 0 | 0 | 0 |
| opencode_rlm_training15_20260907 / pilot | 15 | 3 | 0 | 0 |
| opencode_tool_delivery_training15_20260907 / pilot | 15 | 3 | 2 | 2 |
| opencode_training_analysis_train15_20260907 / pilot | 15 | 2 | 2 | 2 |
| opencode_training_inspection_selected_eval15_20260907 / pilot | 15 | 13 | 13 | 13 |
| opencode_training_repl_train15_20260907 / pilot | 15 | 3 | 3 | 3 |
| opencode_visual_cascade_eval15_20260907 / pilot | 15 | 8 | 8 | 8 |
| opencode_visual_cascade_eval15_20260907 / executable | 13 | 0 | 0 | 0 |
| opencode_visual_cascade_eval15_20260907 / visual | 15 | 8 | 8 | 8 |
| opencode_visual_cascade_train15_20260907 / pilot | 15 | 0 | 0 | 0 |
| opencode_visual_cascade_train15_20260907 / executable | 7 | 0 | 0 | 0 |
| opencode_visual_cascade_train15_20260907 / visual | 15 | 0 | 0 | 0 |
| opencode_visual_correction_streamed_20260907 / pilot | 15 | 0 | 0 | 0 |
| opencode_visual_correction_streamed_20260907 / pilot | 15 | 0 | 0 | 0 |
| opencode_visual_eval15_20260907 / pilot | 15 | 0 | 0 | 0 |
| opencode_visual_pair_20260907 / pilot | 15 | 0 | 0 | 0 |
| opencode_visual_pair_20260907 / pilot | 15 | 0 | 0 | 0 |
| opencode_visual_pair_v2_20260907 / pilot | 15 | 0 | 0 | 0 |
| opencode_visual_pair_v2_20260907 / pilot | 15 | 0 | 0 | 0 |
| opencode_visual_pair_v2_20260907 / pilot | 15 | 1 | 1 | 1 |
| opencode_visual_pair_v2_20260907 / pilot | 15 | 0 | 0 | 0 |
| opencode_visual_random_eval15_20260907 / pilot | 15 | 0 | 0 | 0 |
| opencode_visual_residual_tools_20260907 / pilot | 3 | 2 | 2 | 2 |
| opencode_visual_seeded_tools_20260907 / pilot | 3 | 0 | 0 | 0 |
| qwen35_9b_concise_reasoning_distill_eval_v1_20260907 / pilot | 2 | 0 | 0 | 0 |
| qwen35_9b_concise_reasoning_distill_eval_v1_20260907 / pilot | 1 | 0 | 0 | 0 |
| qwen38_27b_pseudocode_direct_self_distill_eval_v1_20260907 / pilot | 4 | 0 | 0 | 0 |
| qwen38_27b_pseudocode_direct_self_distill_eval_v1_20260907 / pilot | 5 | 0 | 0 | 0 |
| qwen38_27b_stage_aligned_grpo_rollouts_v1_20260907 / pilot | 5 | 0 | 0 | 0 |
| opencode_27b_v3_original_joint_eval15_v2_20260906 / frozen_remote | 15 | 13 | 12 | 0 |
| opencode_27b_v3_original_joint_eval15_v2_20260906 / v3-digits | 11 | 9 | 9 | 9 |
| opencode_27b_v3_original_joint_eval15_v2_20260906 / v3-punctuation | 12 | 9 | 9 | 9 |
| opencode_27b_v3_original_joint_eval15_v2_20260906 / original | 15 | 12 | 12 | 12 |
| opencode_original_fullconcurrency_eval15_20260906 / frozen_candidate | 15 | 8 | 8 | 8 |
| opencode_qwen38_27b_outer_airv_eval15_v2_20260906 / pilot | 4 | 0 | 0 | 0 |
| opencode_v3_dualseed_punctuation_airv_eval15_20260906 / frozen | 15 | 14 | 10 | 0 |
| opencode_v3_thirdseed_evalmatched_train16_20260906 / pilot | 16 | 7 | 7 | 7 |
| opencode_v3_thirdseed_evalmatched_train16_20260906 / pilot | 16 | 9 | 9 | 9 |
| opencode_v3_thirdseed_evalmatched_train16_20260906 / pilot | 16 | 7 | 7 | 7 |
| opencode_v3_tripleseed_consensus_eval15_20260906 / frozen_candidate | 14 | 11 | 9 | 0 |
| qwen35_9b_arc_grpo_eval_validation16_v1_20260906 / control_step5 | 4 | 0 | 0 | 0 |
| qwen35_9b_arc_grpo_eval_validation16_v1_20260906 / frozen_remote | 3 | 0 | 0 | 0 |
| qwen38_27b_arc_grpo_eval_validation16_v1_20260907 / pilot | 9 | 0 | 0 | 0 |
| qwen38_27b_arc_grpo_eval_validation16_v1_20260907 / pilot | 11 | 0 | 0 | 0 |

This audit reads explicit receipts rather than guessing from similar elapsed times. See the JSON for paths, hashes, per-task evidence, and duplicate locations. It does not establish missing-task coverage, undo global cutoffs, or recover unavailable Vast runs. No-timeout reruns retain output-token limits, helper-call guards, and executable verification limits; these are separate constraints.

The bounded full120 RLM run was intentionally interrupted to replace it with the requested uncapped runs. Do not report that partial run as a completed full120 benchmark.
