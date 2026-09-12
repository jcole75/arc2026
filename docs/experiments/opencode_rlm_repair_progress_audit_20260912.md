# RLM repair progress audit (September 12)

This is a read-only, training-trace audit of the finished seed-1846 public-eval30 RLM c15 and c8 runs. It uses the 14 completed c15 tasks and 12 completed c8 tasks, including 23 `first_candidate_thinking_repair` stages. The input is each archived `text/pilot/records.json`; query solutions and per-task query correctness were not inspected or used to choose a task or candidate. The two runs reuse the same tasks, so these are **23 attempts, not 23 independent tasks**. All figures describe completed tasks only; budget-censored in-flight tasks are absent.

| Repair outcome | Attempts | First source edit/write in repair | Repair duration |
|---|---:|---:|---:|
| Training verifier passed | 13 | 13/13 | 116–2,139 s |
| Training verifier did not pass | 10 | 1/10 | 504–2,923 s |

The model's successful executable hypothesis was often late: 9 of 13 passes took more than 600 seconds of repair and 6 took more than 1,000 seconds. The first edit/write was as late as the tenth repair-stage tool call in a successful c8 attempt; a successful c15 attempt first wrote after seven read-only calls and passed only at 1,492 seconds. Another c15 success first wrote and passed at 2,139 seconds. Thus a blanket 600- or 1,000-second repair cutoff, or a threshold of seven read-only calls, would have discarded training-verified programs that these exact runs produced. Training fit is not query correctness, so this is not an estimated score loss.

Conversely, nine of ten unsuccessful completed repairs never wrote a source edit, despite some lasting more than 2,000 seconds. This makes an intervention after prolonged no-write behavior worth testing, but the late successful writers show that no-write time alone is not a safe stop criterion. A controlled arm should preserve the current answer and redirect to a different hypothesis or task using **training-only** progress signals; compare its output-weighted score-over-time against the fixed policy on the same panel, including every censored output in the denominator. Do not infer a gain from these retrospective traces or change the active c12 run.

The separate nonthinking-compaction random15 run reinforces the cost of a long tail: its host-reconstructed Kaggle-equivalent top-2 curve had 8/23 output hits by 1,949 seconds, 9/23 at 7,695 seconds, and 10/23 at 9,035 seconds; the terminal score remained 10/23 at 13,585 seconds. This is a different policy and panel from public-eval30, and its early 8/23 is still below the goal's 40% score threshold. It supports measuring marginal output hits/hour rather than treating natural completion as the only endpoint.

Sources: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_fc_thinking_repair_n30_seed1846_20260912/text/pilot/records.json`, `/media/jcole75/8T/arc2026-runs/opencode_rlm27_fc_thinking_repair_n30_c8_seed1846_20260912/text/pilot/records.json`, and `eval_out/opencode_rlm_nonthinking_summary_random15_20260908/live_score/OFFICIAL_QUERY_SCORE.json`. The score curve receipt is host-only and never entered either solver bundle.
