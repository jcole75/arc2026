# RLM30 c8 terminal result (September 12)

The frozen GH200 c8 run `opencode_rlm27_fc_thinking_repair_n30_c8_seed1846_20260912` ended at its **3,600-second startup-inclusive budget**, rather than natural completion. It returned 12 of 30 task groups; the saved submission and immutable host score checkpoints agree on **7/40 correct public-evaluation test outputs, top-1 and top-2 (17.5%)**. Unfinished tasks and unanswered outputs remain in the denominator. The source challenge SHA-256 is `89d09a4dbdbbe5c512fae2e58457443620fb5b39fba6a7da983980869b937eea`; query answers were never in the solver bundle.

| Matched seed-1846 public30 policy | GH200 terminal top-2 | Tasks complete | Startup-inclusive clock | Correct outputs/hour |
|---|---:|---:|---:|---:|
| Original OpenCode c15 | 9/40 (22.5%) | 30/30 | 3,321.6 s | 9.75 |
| RLM c15 | 6/40 (15.0%) | 14/30 | 3,603.7 s, censored | 5.99 |
| **RLM c8** | **7/40 (17.5%)** | **12/30** | **3,604.1 s, censored** | **6.99** |

The c8 saved submission digest matches its record journal. Its direct host-only submission score is 7/40, as independently reconstructed from the checkpoint curve. The final vLLM snapshot showed eight running requests, zero waiting, 56.5% KV occupancy, and zero cumulative preemptions; the c15 run had 218 cumulative preemptions at its last snapshot. Those counters include preflight and in-flight work and are not billed or completed-task tokens. Lower concurrency reduced preemption but did not make RLM competitive with the original OpenCode control on this fixed panel.

Both RLM arms solved **five whole tasks** (5.0/30 task-macro points). c8's one extra output hit comes from the identity of the solved tasks: it solved two-output `13e47133`, while c15 instead solved one-output `e8686506` and `9aaea919`. The arms shared only three solved tasks. Thus 7 versus 6 output hits in one run is too thin to call c8 a better accuracy policy, even though output-weighted scoring correctly favors c8 on this observed panel.

The admission observer saw 20 of 30 tasks start: the initial eight plus twelve replacements following task completions. Twelve returned and ten remained unadmitted at cutoff. Starts and completion sightings can differ by the 16-second polling interval; together with the runner's `FIRST_COMPLETED` admission loop, they support actual slot reuse. The final `active=8` is an observed workspace proxy, not proof of GPU utilization after the stop.

The next decision-bearing question is whether the already-started **RLM c12** run preserves the c8 reduction in KV preemption while increasing correct outputs per startup-inclusive hour. Its frozen bundle differs from c8 only in concurrency and uses the same panel, order, prompt, seed, and budget. A physical Vast four-L4 c8 transport bundle is also frozen. Two no-model Vast starts were stopped after a changing SSH port exposed stale endpoint handling; a third start reached model readiness but the adapted runner rejected an unsupported `--proot-rlm-bridge` flag. The launcher now validates every adapted option against the frozen runner's own help before provider mutation. A further provider start was rejected as `resources_unavailable`, its queued start was cancelled, and the exact instance is stopped. **No physical L4 solve-rate calibration exists yet.**

Evidence: `eval_out/opencode_rlm27_fc_thinking_repair_n30_c8_seed1846_20260912/live_score/OFFICIAL_QUERY_SCORE.json`, `live_score/ADMISSION_STATE.json`, the 8T archive's `BUDGET_RESULT.json`, saved `text/pilot/submission.json` and `records.json`, and `text/runtime_metrics_snapshots/LATEST.json`. The highlighted output-weighted score chart is `/media/jcole75/8T/arc2026-runs/opencode_rlm27_fc_thinking_repair_n30_c8_seed1846_20260912/score_timeline_top2.png`.
