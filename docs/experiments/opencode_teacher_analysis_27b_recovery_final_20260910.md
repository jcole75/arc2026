# Terminal-artifact recovery: final public random15 result

The recovery arm returned all 15 tasks and 23 query records with **5/15 official top-1 and top-2 (33.3%)**. Coder startup and execution took 2,214.27 seconds; charging the frozen teacher's 771.32 seconds gives **49.76 minutes and 6.03 points/hour**. This is the repeatedly exposed random15, not independent confirmation or a leaderboard result. It misses both the 40% score gate and the half-time gate.

The aggregate result is better than the matched no-recovery control's 3/15 in 52.77 minutes, but within-run attribution does not show recovery causing any query solves. The six tasks that avoided recovery earned all five points. Nine tasks entered recovery; three eventually wrote programs, two passed training, and none earned query credit. Different initial outcomes despite the same configured seed demonstrate why this one repeat cannot establish a treatment effect.

Recovery itself is functional: raw requests retain the previous assistant reasoning and reuse the native session. One audited task resumed after a 32,000-token finish, wrote a program, and passed training. That is a program-delivery success, not evidence of query generalization.

The nine recovery stages consumed 237,410 output tokens and 2,221,099 total recorded tokens, plus 5,076.57 overlapping worker-seconds. Worker seconds must not be added to wall time. All coder stages recorded 6,551,336 input and 809,270 output tokens; including the teacher gives 7,943,326 recorded pipeline tokens. Repeated input context is not uncached-compute measurement.

Decision: do not broadly promote terminal recovery as a score improvement. Test earlier executable delivery with recovery unchanged, then evaluate removing the expensive teacher stage. The teacher already consumes 12.86 minutes of a roughly 17.5-minute target, before coder startup. This makes the current two-stage design poorly suited to the runtime goal.

The frozen early-executable successor started at 1789007588.185426, 8.04 seconds after this arm's terminal marker. Root remains the sole dispatcher; hardware, panel, handoff, seed, concurrency, reasoning allowance, and global budget are unchanged. No query labels were deployed.

Authoritative local receipts:

- `eval_out/opencode_teacher_analysis_to_27b_recovery_random15_20260909/HOST_FINAL_SCORE.json`
- `eval_out/opencode_teacher_analysis_to_27b_recovery_random15_20260909/RECOVERY_ATTRIBUTION_FINAL.json`
- `eval_out/opencode_teacher_analysis_to_27b_recovery_random15_20260909/RECOVERY_LIVE_AUDIT_20260910.json`

Host scoring used the exact final serialized submission and the frozen 15-task IDs, with local labels selected host-side from the full evaluation solutions. All missing outputs remained in the denominator; training verification did not override query correctness.
