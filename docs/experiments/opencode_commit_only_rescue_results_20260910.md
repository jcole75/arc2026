# Commit-only no-write rescue

Commit-only no-write rescue scored 1/15 official top-2 (6.7%) in 16.57 minutes including startup and cleanup. All 15 public evaluation tasks and 23 queries remain in the denominator. 3 tasks / 5 query records returned. Recorded total tokens: 2,574,092 (2,204,015 input and 370,077 output), a lower bound because 24 responses lacked final usage.

The same-seed first-candidate control scored 5/15 in 993.22 seconds; its second seed scored 2/15. This experiment retains the original initial prompt, full reasoning/output allowance, model/server, seed and budget. Only no-write rescue changes: it receives read/write/edit tools and an executable-commitment prompt, then restores normal tools and reasoning before training-based repair.

This result does not support promotion over the stronger control. A single seed does not establish a stable quality difference.

The experiment tests a specific four-L4 failure: rescue sometimes made dozens of exploratory tool calls without writing a solver. Restricting that stage is intended to reduce unproductive context replay. This is GH200 evidence; no new four-L4 speed or score result is claimed. The earlier L4 diagnostic scored 0/15 in 27.85 minutes, including 13.22 minutes to reach model readiness. The competition submission remains a separate run.

The next queued experiment repairs a different observed gap: two executable-first task groups returned real programs, failed training, and never received that feedback in a continuation. The successor adds host training verification and full-reasoning repair in the original session, retaining the executable-first parent prompt and total budget. It compares directly against that parent (1/15), not a clean single change against the strongest original. Query outputs and labels remain unavailable to the solver.

Evidence: eval_out/opencode_rlm27_commit_only_rescue_halfbudget_random15_20260910/HOST_FINAL_SCORE.json, HOST_SCORE_CURVE.json, TOKEN_CAPTURE_AUDIT.json and immutable PLAN. Native GH OpenCode 1.18.23 permission smoke passed with zero model/GPU calls.

The returned records represent two tasks with usable submitted candidates and one task that failed training and produced no candidate. One rescue candidate passed every training pair but missed the query, demonstrating that training fit is not the official score. Another candidate received 575.93 seconds of full-reasoning repair and still failed training. The live audit observed nine rescue stages, each executing exactly one native write or edit with restricted tools and preserved prior reasoning history; this confirms the intended delivery behavior, not improved generalization.

The completed terminal census found 9 rescue stages: one immediate training pass and eight actual same-session thinking-repair stages, totaling31repair steps. All eight had ordinary tools restored; none of their final saved programs passed the training-only check. The earlier missing-event-file observation was incomplete. Across all15scratchworkspaces, two final programs passed training. This diagnostic uses training-only checks and does not backfill any post-cutoff submission. Receipt: eval_out/opencode_rlm27_commit_only_rescue_halfbudget_random15_20260910/COMMIT_ONLY_TERMINAL_AUDIT.json, SHA25689711b220c9141815eca698040eec78cd1baab3431f6b232d61132ae9769eda2.
