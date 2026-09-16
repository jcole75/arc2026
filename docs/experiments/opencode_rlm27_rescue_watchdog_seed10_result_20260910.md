# Two-step rescue watchdog: first seed

Two-step rescue watchdog seed10: 1/15 official top-1/top-2 (6.67%) in 16.57 minutes; one completed task and one query. 2,474,158 recorded tokens across 111/137 requests with usage. Token total is a lower bound.

The same-seed six-step first-candidate control scored 5/15 in 16.55 minutes using 3,649,044 recorded tokens. The watchdog reduced recorded token use but lost four score points in this pilot; it is not an improvement in points per hour and is not being promoted. A paired seed09 repeat is already running to separate a repeatable effect from the large observed seed variation.

Live wire evidence confirmed return to ordinary reasoning after the bounded rescue, with max_tokens 32000 retained. Actual frozen run_stage tests also verified literal tool-call replay at the step boundary and the phase-wide step cap despite stub mutations. Mechanism correctness is separate from solve quality.

Next: the paired seed09 watchdog repeat on the same 15 tasks, preserving context, output limit, initial six-step trigger, concurrency15, and the global startup-inclusive budget. In parallel, a read-only protocol audit is measuring malformed tool-call replay and recursive-helper overhead to choose the next substantive experiment.

The separate 30-minute Kaggle first-candidate feasibility test is still running. Live Kaggle logs confirm actual four L4s; model startup was still progressing around12 minutes, so startup cost is a substantial part of the short-run budget. No L4 score or speedup is established yet. Competition submission56135363 remains separate. The aim remains official score points per total hour, not fewer tokens alone.

Evidence: eval_out/opencode_rlm27_rescue_mutation_watchdog_halfbudget_random15_20260910/HOST_FINAL_SCORE.json, TOKEN_CAPTURE_AUDIT.json, WATCHDOG_WIRE_OBSERVATION.json (interim phase audit), HOST_SCORE_CURVE.json; frozen bundle manifest eddc0385150d4d49e7679052cfad213104d568a65b8a12081203d6d4e27684d4.
