# Matched random15 RLM helper and compaction cost audit

This is a read-only, metadata-only audit of the completed Qwen3.8-27B text RLM arm in `opencode_rlm_matched_random15_20260908`, as of 2026-09-08T20:12:49Z. No query labels, query inputs, predictions, or candidate contents were read. The native SQLite audit used `PRAGMA query_only=ON` and the helper audit used journal metadata only.

## Measured accounting

The final native cost audit and the independent SQLite audit agree on the same 15 task databases and aggregate assistant-message counters:

| Component | Messages | Input tokens | Output tokens | Summed message wall |
| --- | ---: | ---: | ---: | ---: |
| Root solver (`assistant_build`) | 571 | 12,648,432 | 1,969,811 | 29,186.407 s |
| Native compaction | 110 | 2,494,789 | 1,150,870 | 14,360.288 s |
| Root + compaction | 681 | 15,143,221 | 3,120,681 | 43,546.695 s |

Compaction accounts for 32.98% of summed assistant-message wall and 36.88% of assistant output tokens. Its per-message averages are 130.55 seconds and 10,462 output tokens, versus 51.11 seconds and 3,450 output tokens for root messages. The largest per-task compaction wall sums were 3,533.273 s (`6e4f6532`), 2,592.107 s (`faa9f03d`), 1,923.875 s (`4c7dc4dd`), and 1,739.054 s (`2d0172a1`). These are summed message times within tasks, not wall time that can be subtracted directly from the run.

The final RLM arm’s startup-inclusive wall was 7,837.533 s. Summed message time exceeds that wall because requests overlap at concurrency 15. Removing or shortening compaction could therefore affect a large cost component, but the 32.98% figure is not a projected wall-speed gain. It also cannot be replaced with “zero compaction” without changing context availability and root behavior. The queued nonthinking treatment is the appropriate one-factor test for this component.

## Depth-one helper accounting

The helper journal contains four depth-one calls across four task groups. Each reached the configured approximately 90-second wall deadline:

- call-wall sum: 360.019 s;
- reasoning characters retained: 62,672;
- final-content characters: 0;
- calls with usage or finish metadata: 0/4;
- calls with a delivered final answer: 0/4.

The earlier trajectory summary was an interim 16:22 snapshot with only 11 unique tasks and two helper stages totaling 180.013 s. The terminal records archive (15 tasks, records SHA-256 `9a2b0685e994f3c7085446a90715e97cf5a424cf42ebb3387fc0c0998e001412`) contains seven raw `rlm_helper_1` stage rows. Collapsing multi-query duplicates by `task_id`, stage name, and start time yields four unique stages for `2d0172a1`, `aa4ec2a5`, `dd6b8c4b`, and `faa9f03d`, matching the four helper-journal task IDs and their 90-second timings. The apparent join gap was therefore a stale interim snapshot; terminal metadata resolves the stage/call identity. The raw seven rows must still not be summed because three are repeated task rows. The four unique stage durations sum to 360.019 s, and this observed task-stage work must not be added to the 7,837.533-second run wall without critical-path evidence.

The current run gives no same-host 9B helper latency. The interim 180.013-second subset is useful as a historical snapshot, but the terminal archive establishes 360.019 seconds of unique helper-stage work. A fixed-trace sensitivity that removes all four observed call durations while assuming every call was critical changes the arithmetic by 4.59% (1.048x); this is deliberately loose because task overlap, batching, and root trajectories change, so it is not a causal wall-saving bound. A 2x or 5x helper-speed calculation should likewise be reported only as a sensitivity, not guaranteed savings. A real 9B helper could alter answer availability and the root trajectory.

The helper calls produced no final content in this arm, so a faster helper could change answer availability and root trajectory, not merely reduce latency. A helper-model experiment must therefore report delivery, finish reason, usage, and root behavior separately from speed. The prior local 9B delivery smokes used Q4 weights and a different server, so they do not supply a GH200 27B-root speed multiplier.

## Practical direction

Native compaction is the larger measured optimization target: 14,360 summed message-seconds and 1.15M output tokens versus 360.019 seconds of unique helper-stage work (the interim snapshot contained 180.013 seconds). The correct next comparison is the already prepared nonthinking-compaction arm, preserving root prompts, root thinking, context, output allowance, concurrency, and panel. Its result should be judged by terminal public score, startup-inclusive wall, task-tail distribution, and native compaction request counters.

The helper27/helper9 pair remains useful as a separate model-identity experiment. It must use stable stage/call IDs and compare the same native OpenCode/Bash/REPL budget in both arms. It should first pass a training-only delivery canary, then report public results host-side. It cannot be used to claim that a 9B helper alone explains the RLM arm’s runtime until endpoint identity and critical-path timing are bound.

## Evidence and limits

- Native aggregate: `docs/experiments/opencode_rlm_random15_final_native_cost_20260908.json` (generated 17:39:58Z).
- Independent SQLite aggregate: `docs/experiments/opencode_rlm_matched_random15_final_native_sqlite_20260908.json` (generated 18:15:11Z).
- Helper metadata: `docs/experiments/opencode_rlm_matched_random15_behavior_audit_20260908.json`.
- Trajectory accounting: `docs/experiments/opencode_matched_random15_rlm_trajectory_audit_20260908.json`.
- Final run wall and token lower bound: `docs/experiments/opencode_matched_random15_final_comparison_20260908.json`.
- Terminal records used for the stage/call join: `/media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/rlm/pilot/records.json` (SHA-256 `9a2b0685e994f3c7085446a90715e97cf5a424cf42ebb3387fc0c0998e001412`).

Native message wall sums include serving wait and overlap. Provider usage omits helper usage and can omit interrupted fields, so token totals are lower bounds. The four helper calls are not evidence that recursion improves or harms ARC correctness; all helper final content was absent. The final stage/call join resolves the earlier interim-snapshot discrepancy, but critical-path overlap remains unmeasured. This audit makes no new score claim and changed no code, queue, GPU, or service.
