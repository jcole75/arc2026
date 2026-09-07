# Results checkpoint and pivot to single-pass efficiency

Recorded 2026-09-05 at the user's request. Machine-readable final-submission scores, startup-inclusive times, and reported token counters are in `opencode_results_efficiency_pivot_20260905.json`. No deployment or competition submission is made by this decision.

## Completed encoding comparisons

Scores use final committed grids and official-equivalent task-macro aggregation: average queries within each task, then weight tasks equally. Top-1 and top-2 were identical for these individual runs. The two training panels contain different tasks and must not be compared as if they were the same difficulty.

| Source panel | Encoding | Replicate 1 | Replicate 2 | Mean accuracy | Mean startup-inclusive minutes |
|---|---|---:|---:|---:|---:|
| Training A, 16 tasks | Digits | 9/16 | 12/16 | 65.625% | 38.93 |
| Training A | Lowercase | 9/16 | 8/16 | 53.125% | 43.73 |
| Training A | Uppercase | 9/16 | 11/16 | 62.500% | 42.51 |
| Training B, 16 tasks | Digits | 14/16 | 16/16 | 93.750% | 36.14 |
| Training B | Uppercase border / lowercase interior | 11/16 | 11/16 | 68.750% | 40.44 |
| Training B | Punctuation | 15/16 | 11/16 | 81.250% | 38.91 |
| Evaluation, smallest 15 outside holdout30 | Digits | 6/15 | 6.5/15 | 41.667% | 45.51 |
| Same evaluation15 | Lowercase | 5/15 | 7.5/15 | 41.667% | 48.00 |

Both training panels passed all arm protocol audits. Lowercase evaluation replicate 2 failed the production protocol audit on task `2b83f449` (`record_0_unclean_or_not_task_grouped`); that task was not solved. The result remains qualified and does not support promotion. All alternative encodings failed the original paired promotion gate.

### Provenance and limitations

Training A is the frozen retry1 training16; Training B is the next fresh wave2 training16 from the prior eligible hash order after exclusions. Their split manifests are in `eval_out/opencode_board_encoding_panels_retry1_20260905` and `eval_out/opencode_board_encoding_wave2_panels_20260905`. Both derive from `data/arc-agi-2_training_challenges.json`, not holdout30. Evaluation15 derives from `data/arc-agi-2_evaluation_challenges.json`, selecting the 15 smallest visible-cell tasks among the 90 outside holdout30. It is an exploratory small-task subset, not a representative full-evaluation estimate or historically untouched holdout.

Audited results are under `/media/jcole75/8T/arc2026-runs/opencode-board-encoding-retry1-v2-20260905/development`, `opencode-board-encoding-eval15-20260905/confirmation`, and `opencode-board-encoding-wave2-20260905/development`.

Older external observation receipts missed final publications in uppercase training replicate 1 and lowercase evaluation replicate 2. Their captured cutoff scores are respectively 8/16 and 6.5/15, whereas final submissions score 9/16 and 7.5/15. This report does not backdate receipts or change the frozen gate. The observer shutdown fix applies only to the new wave2 runtime. See `opencode_encoding_uppercase_snapshot_gap_20260905.md`.

The seed-scope audit correction and local per-completed-task score-visibility amendment remain part of provenance. Scores were visible to the user during generation but were never fed to the learner. See `opencode_encoding_seed_scope_correction_20260905.md` and `opencode_encoding_score_visibility_amendment_20260905.md`.

## Two-slot ensemble analysis

Each slot takes the first-choice grid from one predetermined run. No selection among more than two grids using labels is performed. These combinations consume two runs; they are not a single-pass speed improvement.

| Panel | Pair | Replicate 1 top-2 | Replicate 2 top-2 |
|---|---|---:|---:|
| Training A | Digits + lowercase | 68.75% | 75.00% |
| Training A | Digits + uppercase | 75.00% | 81.25% |
| Training A | Lowercase + uppercase | 75.00% | 68.75% |
| Training B | Digits + punctuation | 100.00% | 100.00% |
| Training B | Digits + border case | 93.75% | 100.00% |
| Training B | Border case + punctuation | 100.00% | 81.25% |
| Evaluation15 | Digits + lowercase | 60.00% | 73.33% (qualified audit) |

Using two digits seeds instead yields 75% on Training A, 100% on Training B, and 56.67% on evaluation15. The clean mixed-encoding evaluation pair improves by only half a task-point over two digits seeds. Small panels and shared run components mean these are not independent estimates of a general ensemble advantage.

## Efficiency conclusion

Keep digits as the default. Border-case evaluation was cancelled by explicit user request; completed training evidence is retained. Punctuation evaluation is still pending at this checkpoint. Pseudocode/direct-grid runs remain queued and have no quality results yet. Difficulty screening has no results yet.

Prompt compression is real but insufficient. Across the two Training B runs, punctuation used 7,083,781 reported tokens versus 7,210,968 for digits, a reduction of only 1.76%, and took longer on average. These counters cover recorded OpenCode stages, exclude some host fallback calls, and must not be represented as total billing/serving usage. Evaluation OpenCode runs report roughly 65–70K output tokens per task; long generation and repeated repair are the more relevant targets.

Current L4x4 notebook topology is four independent Qwen3.8-27B UD-Q4_K_XL llama.cpp servers, one 65K context per L4. GH200 uses a different NVFP4/vLLM runtime. GH200 timing cannot establish L4 competition feasibility. An actual L4x4 quality/throughput test is required for any promising policy.

The user clarified that even one full pass is too expensive, so two full-pass ensembles are deferred. The primary objective is now correct task-points within a fixed single-pass wall-clock budget, counting model startup, screening, retries, and all reported generation. Coverage, top-1/top-2, token usage, malformed responses, and duplication rates must be reported together.

Next experiment: retain the queued pseudocode baseline, add a four-minute-per-task variant with 2,048 pseudocode tokens and 4,096 tokens per direct grid call, and compare visible-size ordering against a bounded model screening pass. Screening has no access to labels or scored artifacts, and its latency/tokens count against the same budget. New experiments remain exploratory on the reused panels; confirm promising changes on fresh tasks before promotion.

## Queue correction after user clarification

The remaining encoding evaluation was stopped, including the active partial digits run, and the queued encoding arms were cancelled. Their evidence is retained separately as cancelled evaluation, not completed scores. Original pseudocode replicate 1 on training16 started on GH200 immediately afterward. Short-budget and screening trials follow the pseudocode baseline. See `opencode_efficiency_queue_pivot_20260905.json`.
