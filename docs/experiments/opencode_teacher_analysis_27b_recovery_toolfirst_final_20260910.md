# Early executable teacher/coder recovery: final public random15 result

Run: `opencode_teacher_analysis_to_27b_recovery_toolfirst_random15_20260910`. Frozen public-evaluation random15, 15 tasks and 23 queries; same exposed panel and seed20260910 as the previous recovery arm. Query labels remained host-side.

- Official-equivalent top1/top2: **6/15 (40%)**. All15 tasks/23queries returned.
- Coder startup-inclusive lifecycle: **41.88 minutes**.
- Teacher charge: **12.86 minutes**.
- Whole pipeline: **54.73 minutes**, **6.578 official points/hour** on GH200.
- Recorded pipeline tokens: **9,548,543**, including teacher.
- First host-observed checkpoint at40%: **42.22 pipeline minutes**. Observation timestamps include host polling delay and must not be backdated; this is not a label-safe stopping rule.

The previous recovery arm scored5/15 in49.76minutes (6.029points/hour). Adding the early-code instruction gained one point with a longer lifecycle: about9% higher points/hour in this single paired panel. This does not establish a robust improvement. The usual strong original configuration scored6/15 in34.97minutes; this teacher/coder run is slower, and misses the17.484-minute half-time target substantially. Confirmation and four-L4 acceptance remain unmet.

The next experiment removes teacher handoff entirely: direct text RLM with early code and recovery, same15-task panel, full262144 context and32768 output allowance, c15. It has an explicit990-second startup-inclusive generation cutoff and1049.046848-second whole-lifecycle acceptance target. Queue dispatch began1789010106.682889,5.676seconds after this run's terminal marker. No compatible GPU workload was interrupted.

Evidence: `eval_out/opencode_teacher_analysis_to_27b_recovery_toolfirst_random15_20260910/HOST_FINAL_SCORE.json`, `LIVE_STATUS.json`, and the immutable host checkpoint submissions/receipts in the8T archive. This is public-evaluation evidence, not a Kaggle leaderboard score. The separately submitted four-L4 kernel56135363 remains a different tested configuration.
