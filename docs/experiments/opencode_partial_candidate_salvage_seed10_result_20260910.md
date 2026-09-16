# Partial candidate salvage: seed20260910

The strict solver, training-ranked side selector, and strict-preserving combined submission each scored **1/15 official top-1 and top-2 (6.67%)**. The auxiliary candidate stream added **zero score points**. Completion time including model startup, verification and cleanup was **996.60 seconds**, equivalent to **3.61 points/hour**. Two strict tasks and two query records returned; every task and query remains in the15/23 denominator.

The independently frozen combined submission passed the registered policy check against the strict submission and pre-cutoff side snapshot. Its receipt was published at990.258 seconds using only a checkpoint already durable before990 seconds. The auxiliary consumer and main controller exited, and the next queued run dispatched3.86 seconds later.

The matched no-salvage seed10 run previously scored5/15 in993.22 seconds. This current repetition was substantially weaker, but its strict score equalled its combined score: this pilot does not show a candidate-selection gain. The solver source, prompt, model, seed and resource budget were preserved; the extra source capture and CPU worker are the treatment. This single repetition is insufficient to assign the strict-score difference to the additional worker. Do not promote salvage as a measured efficiency improvement. The seed09 salvage bundle is prepared but not queued.

Next: finish the paired seed09 preload run already executing, then request provisional code after three unchanged solver steps instead of six, retaining unrestricted same-session thinking repair and the full output allowance. No task is abandoned by this provisional-code threshold.

Evidence: eval_out/opencode_rlm27_partial_candidate_salvage_halfbudget_random15_20260910/HOST_FINAL_SCORE.json, HOST_SALVAGE_FINAL_SCORE.json, HOST_SALVAGE_SCORE_CURVE.json, TOKEN_CAPTURE_AUDIT.json, ROOT_PREFLIGHT.json and RUNTIME_TELEMETRY.jsonl.
