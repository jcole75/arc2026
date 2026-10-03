# R50 first-candidate rescue ablation (September 23, 2026)

> September 24 audit: this pair is invalid as a checkpoint comparison. The served checkpoint74 tensor namespace matched no language modules, so the recorded arm differences cannot establish RL gain or loss. Raw scores and traces below are preserved. See [the historical namespace audit](arc2_rlvr_lora_namespace_history_audit_20260924.md).

R50 completed on the existing public ARC2 holdout30 (30 tasks, 50 outputs). It compared the unmodified Qwen3.8-27B NVFP4 base with the preserved R29 checkpoint74 under the same seed, multiple-test-first order, c15 rolling queue, and one-hour maximum per arm. The only intended change from R49 was the historical first-candidate rescue sequence: try a nonthinking code candidate, check it against visible training pairs, and permit a thinking repair stage. This did not restore the full historical inference policy.

| Arm | Exact top-2 | Charged seconds | Correct outputs/hour | Returned | Solver written | Training verified | Parsed native tools |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 2/50 | 3673.86 | 1.96 | 50/50 | 26 | 15 | 814 |
| Checkpoint74 | 3/50 | 3695.75 | 2.92 | 50/50 | 26 | 13 | 861 |

The arms shared two correct output rows; checkpoint74 gained one and lost none. Native tool-integrity audits were valid. Both arms performed worse than the corresponding R49 thinking-rescue arms (7/50 base and 6/50 checkpoint74). This paired single-seed ablation does not justify making nonthinking first-candidate rescue the default, and it does not establish a robust RL gain. R50 retained the known late-dispatch configuration defect, so administrative receipts and model-execution coverage must not be conflated. Charged time includes server startup and arm runtime, not cleanup.

Preserve the frozen run and its receipts. The next candidate is the separately downloaded and locally SHA256-verified ThinkingCap NVFP4 model; it requires complete GH200 staging and bounded tool/solver acceptance before a matched holdout30 comparison. Do not apply checkpoint74's adapter to ThinkingCap.

Evidence: [plan](arc2_rlvr_firstcandidate_ablation_r50_result_20260923/PLAN.json), [result](arc2_rlvr_firstcandidate_ablation_r50_result_20260923/RESULT.json), [base score](arc2_rlvr_firstcandidate_ablation_r50_result_20260923/base/SCORE.json), [checkpoint score](arc2_rlvr_firstcandidate_ablation_r50_result_20260923/trained/SCORE.json), and native tool audits in the same receipt folder.
