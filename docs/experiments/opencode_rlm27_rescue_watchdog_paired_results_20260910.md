# Rescue watchdog paired results

The seed09 two-step rescue watchdog scored 2/15 official top-1 and top-2 points (13.33%) in 993.803 seconds including startup and cleanup: 7.24 points/hour. Five tasks and seven queries completed; all 15 tasks and 23 queries remain in the denominator.

Recorded tokens: 2,855,893 (2,479,755 prompt and 376,138 completion), from 121/144 requests with usage. Twenty-three incomplete responses lack final usage, so this is a lower bound.

The watchdog scored 1 and 2 points across seeds10 and09, versus 5 and 2 for the six-step first-candidate control. These are repeated measurements on the same 15 exposed public-evaluation tasks, not 30 independent tasks. Lower token use did not improve score/hour; retire the watchdog branch.

The cutoff audit verified identical prediction and record hashes before and after stopping. Missing answers are budget-censored. No query labels were used for generation or candidate selection.

L4 implication: this is GH200 evidence only. The separate four-L4 feasibility v1 reached model readiness after 13.58 minutes but its evaluator rejected an unsupported PRoot bridge flag before inference. That is an infrastructure failure with no valid model score. The bridge is being backported and tested through real CLI admission before another 30-minute public-only test.

Next experiment: finalize a distinct early executable-hypothesis and REPL continuation arm after checking existing ordinary-thinking rescue results, then dispatch it on GH200. The question is whether earlier executable delivery preserves reasoning quality and improves official score per total hour, rather than merely lowering tokens.

Evidence: eval_out/opencode_rlm27_rescue_mutation_watchdog_halfbudget_seed09_random15_20260910/HOST_FINAL_SCORE.json, HOST_SCORE_CURVE.json, TOKEN_CAPTURE_AUDIT.json.
