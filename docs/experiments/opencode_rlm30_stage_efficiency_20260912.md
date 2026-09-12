# RLM30 c15 stage and opportunity audit (2026-09-12)

This is a retrospective, host-side audit of `opencode_rlm27_fc_thinking_repair_n30_seed1846_20260912` on the frozen seed-1846 public-evaluation 30-task/40-output panel. It uses archived task records and the host-only output-weighted score receipt. Test labels were not available to the solver or its scheduler. These observations can guide a new policy, but must not become runtime access to query outcomes.

The one-hour startup-inclusive run completed 14 tasks, obtained **6/40 official-metric top-2 output hits**, and left 16 tasks budget-censored. The matching original OpenCode control completed 30 tasks with **9/40** hits. Five of the 14 RLM-completed tasks produced all six hits; nine produced none. All five hit tasks passed training-only verification. Four additional tasks passed training verification but missed their test outputs, so a training pass is a useful filter, not a guarantee of generalization.

The `first_candidate_thinking_repair` stage ran on 12 of the 14 completed tasks. Its recorded durations sum to **13,169 worker-seconds**, with **10,489 (79.6%)** spent on the nine test-miss tasks and **2,680** on the five hit tasks. These are concurrent *worker* durations, not 13,169 seconds of wall time. The stage records show that it changed the first candidate's source on several tasks and obtained final training passes; treating all repair as overhead would be wrong. But the large miss-side cost makes a training-signal-based early exit or task redirection worth a controlled test.

| Test outcome | Completed tasks | Repair worker-seconds | Examples of total worker time to first recorded training pass |
|---|---:|---:|---|
| At least one exact test output | 5 | 2,680 | 341, 668, 1,262, 1,403, 2,165 s |
| No exact test output | 9 | 10,489 | Four training passes still missed; five never passed |

A blunt 900-second per-task cap would have censored three of the five *observed* hit tasks before their first training pass. That does not prove the cap would reduce end-to-end score, because freed slots could admit other tasks; it means the cap needs a work-conserving replay or a prospective paired test, not a claim from this table alone. More discriminating candidate signals include verified training-fit trend, changed hypotheses, repeated failing snapshots, and time since the last meaningful code improvement. Score labels must remain outside that policy.

Retrospectively, the original control and RLM hit different outputs: the control had 9, RLM had 6, and they shared 2, giving an oracle union of **13/40** on this panel. This is **not** an attainable online score or a justification for a full second pass; selecting those RLM tasks using their known query outcomes would leak labels. A visible-feature or training-only selector would have to earn that complementarity on a disjoint panel within the four-L4 clock.

The matched c8 run is in progress. At about 790 seconds after arm start, archived vLLM metrics showed KV-cache usage **37.5% at c8** versus **62.3% at c15** at the same arm age, with zero preemptions in both snapshots. This establishes that c8 initially uses less KV capacity; it does **not** establish better points/hour. The terminal c8 score curve and later preemption history are needed for that decision.

Evidence: archived `text/pilot/records.json` and `text/runtime_metrics_snapshots/` under `/media/jcole75/8T/arc2026-runs/opencode_rlm27_fc_thinking_repair_n30_seed1846_20260912/`; `eval_out/opencode_rlm27_fc_thinking_repair_n30_seed1846_20260912/live_score/OFFICIAL_QUERY_SCORE.json`; matched original `eval_out/opencode_original_n30_s2700_r261_20260911/live_score/OFFICIAL_QUERY_SCORE.json`.
