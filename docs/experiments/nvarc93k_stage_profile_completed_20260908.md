# NVARC 4B timing profile: completed September 8, 2026

The local RTX 3090 diagnostic completed task `8e5c0c38`, both query outputs, all eight decoding batches, and normal 32-update TTT. No solutions were opened and no accuracy score was computed. There were no runtime errors or fallback outputs. The service journal confirms natural completion of all batches; the process used 702.285s against an 1800s outer budget. This reconstructed runtime is not claimed to match historical Kaggle exactly.

| Stage | Seconds | Share of process wall |
|---|---:|---:|
| Training, including first-run compilation | 217.23 | 30.9% |
| Decoding, including prefill and DFS | 312.98 | 44.6% |
| Rescoring | 38.00 | 5.4% |
| Loading, setup, selection and other overhead | 134.07 | 19.1% |
| Total | 702.28 | 100% |

If the entire measured decoding stage were 2x faster, projected total time would be 9.10 minutes, a 22.3% reduction. At 3x it would be 8.23 minutes, a 29.7% reduction. These are arithmetic scenarios, not achieved speedups. Generation-only acceleration may affect less than this timer, and new draft/adapter overhead must be measured. Cold startup and first-run compilation are included; this one task is not representative L4 competition throughput.

NVARC remains a worthwhile acceleration target. Its 16-token grid vocabulary and threshold DFS require a model-specific adapter and preservation of search candidates, likelihoods, EOS and cache rollback. The released Uno 8B adapter cannot directly serve as its 4B adapter. Next qualify search correctness before spending on adapter training, then measure paired end-to-end runtime and official top-2 under a fixed public panel. Keep training labels disjoint from evaluation labels.

Evidence: `eval_out/uno_nvarc_qwen3_4b_step93000_20260908/NVARC_STAGE_PROFILE_FINAL.json` binds controller, summary, timing and journal hashes. Live timing instrumentation was v1; its completed status alone was not used to infer absence of censoring. No notebook or active experiment settings were changed in this completion audit.
