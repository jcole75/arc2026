# OpenCode public-evaluation score-unit audit (2026-09-12)

Kaggle's ARC Prize 2026 ARC-AGI-2 [evaluation rule](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/overview/abstract) gives each task **test output** a score of 1 if either submitted attempt matches its solution exactly, then divides the sum by the total number of test outputs. Multi-query tasks therefore contribute multiple units. This is the leaderboard metric, subject to the public/private hidden split.

Our `scripts/observe_opencode_eval15_pair.py` host observer computes each task's correct-query fraction and then adds those fractions over tasks. Its fields named `official_top1_points`/`official_top2_points` are **task-macro diagnostics**, not output-weighted Kaggle scores when tasks have different test-query counts. This distinction was already documented for the broader submission scorer in `docs/SUBMISSION_SCORING_VERIFICATION.md` (2026-05-26), but was not carried through to the OpenCode observer/dashboard labels.

The fixed seed-1846 30-task public-evaluation panel has 40 test outputs. The completed original control `opencode_original_n30_s2700_r261_20260911` has 7.0/30 task-macro top-2 points, versus 9/40 output-weighted top-2 hits = 22.5%. The independent direct score of its saved submission matches the 9/40 reconstructed from immutable observer checkpoints. Its frozen challenge SHA-256 is `89d09a4dbdbbe5c512fae2e58457443620fb5b39fba6a7da983980869b937eea`. The current RLM30 run uses the identical challenge digest and task order; its live output-weighted score is in `eval_out/opencode_rlm27_fc_thinking_repair_n30_seed1846_20260912/live_score/OFFICIAL_QUERY_SCORE.json` and must not be treated as terminal until its run is finished.

The host-only supplemental scorer `scripts/score_opencode_query_weighted.py` reconstructs output hits at each immutable checkpoint and independently scores a saved `submission.json` only when its digest matches the record journal. Query solutions remain on the workstation and are never sent to GH200. The dashboard displays both measures separately for this live panel; historical OpenCode cards labeled “official-equivalent” require output-weighted recomputation before comparison with Kaggle or promotion under a Kaggle-score target. The frozen task-macro receipts and original curves are preserved, not rewritten.

## Recomputed headline panel scores

These are local public-evaluation subsets, **not Kaggle hidden scores**. The random15 matched rows use 15 tasks with 23 test outputs; they share a frozen task panel but have different policies and wall times. Each supplemental receipt independently scores the saved submission and checks its digest against the record journal.

| Policy / run | Old task-macro top-2 | Output-weighted top-2 | Wall seconds |
|---|---:|---:|---:|
| Original OpenCode, matched random15 | 3/15 = 20.0% | 3/23 = 13.0% | 2,100.5 |
| RLM text, matched random15 | 7.5/15 = 50.0% | 9/23 = 39.1% | 7,837.5 |
| RLM text + vision, matched random15 | 7/15 = 46.7% | 9/23 = 39.1% | 9,820.4 |
| RLM nonthinking compaction, same random15 | 8/15 = 53.3% | 10/23 = 43.5% | 13,586.3 |
| Original OpenCode, seed-1846 30 | 7/30 = 23.3% | 9/40 = 22.5% | 3,321.6 |
| Four-L4 public diagnostic, different 15 | 5.5/15 = 36.7% | 6/23 = 26.1% | See its `HOST_SCORE.json` clock |

The four-L4 query-hit count was already present in `/media/jcole75/8T/arc2026-runs/opencode_kaggle_l4_diagnostic_20260909_proot_v5_live/HOST_SCORE.json`; no new inference was run. The 30-task and matched random15 output scores are reproduced by the supplemental receipts under their `live_score` directories. The 6.53 Kaggle leaderboard submission remains an external scored outcome and cannot be directly equated to any of these small panels.
