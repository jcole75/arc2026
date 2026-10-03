# Quick-conclusion task-disjoint pair trace analysis

The frozen task-disjoint comparison replicated the score and throughput gain. The concise treatment returned 3 tasks and 4/43 correct outputs, worth 2.1667 official task points, in 1,310.24 seconds through cleanup. The exact-panel default-prompt control returned 1 task and 1/43 correct output, worth 1.0 point, in 1,203.70 seconds. This is 10.99 versus 2.99 correct outputs per startup-through-cleanup hour.

The trace mechanism is broader than a small latency shift. Neither arm wrote code in the primary reasoning stage; every observed first solver write came from rescue. The treatment produced modified solvers in 15 of 18 admitted workspaces, versus 8 of 16 for control. Median time from a task's first event to its first rescue write was 234.97 seconds for treatment and 285.32 seconds for control. Median first verifier call was 261.79 versus 401.44 seconds. Thus the concise instruction both increased the fraction of active tasks that reached executable code and moved verification earlier.

The treatment's 110-second cleanup overrun came from a host verifier still executing at the fixed cutoff. Its pre- and post-stop submission/records hashes were identical, so no post-cutoff answer entered scoring. The fixed-budget supervisor now escalates from identity-bound SIGTERM to identity-bound SIGKILL after 30 seconds; the matched control exited naturally 3.70 seconds after cutoff and did not require escalation.

Evidence:

- Treatment trace summary SHA-256: `3af1aa6ca981f470853c3f7c34d8033394f762ecd256ddb3d20acc52828b03a8`
- Control trace summary SHA-256: `9fb2242dde970cbbf97f46500b9fe674280eacc5bb465cea66f4876075cdf764`
- Matched result: `opencode_quick_conclusion_disjoint_pair_result_20260919.json`

Decision: promote the concise quick-conclusion prompt as the current OpenCode competition-policy candidate. Treat its observed gain as a replicated policy effect on these two 30-task panels, while retaining stochastic uncertainty about the exact magnitude.
