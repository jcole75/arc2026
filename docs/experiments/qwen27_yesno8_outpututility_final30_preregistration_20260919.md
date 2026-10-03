# Final-panel output-utility admission test

The active third-panel experiment revealed that task-level YES ranking selected only 20 visible test-output opportunities in its first wave, compared with 28 for the multi-test-first control. This mismatch was identified before the matched control completed. On the separate historical development panel, multiplying YES fraction by visible query count selected 37 historical correct outputs and four repeatedly-fast tasks, compared with 32 outputs and two repeatedly-fast tasks for YES alone. That analysis is exploratory and does not change the active pair.

The exact remaining 30 public-evaluation tasks and 43 test outputs are frozen before this screen. First run the promoted step-6 multi-test-first control. Then collect four identity and four 90-degree-rotation YES/NO votes per task with thinking disabled, a four-token completion cap, temperature 0.8, top-p 0.95, and seed 20260934.

Rank tasks by `YES fraction * visible query count`, breaking ties by YES fraction and then task ID. Select the top 12, add three exploration tasks sampled with seed 20260934 from ranks 16 through 30, and append remaining tasks in utility order. Run that treatment under the same promoted quick-conclusion step-6 OpenCode policy, inference seed 20260918, concurrency 15, and fixed 1,200-second startup-inclusive clock as the already-frozen control.

The primary gate charges the full observed screen startup-through-cleanup time. Promote only if composite treatment correct outputs per hour exceed control and official task-averaged points do not decrease. Report the integrated-server projection separately. Query answers and prior outcomes remain host-only and cannot affect prompts or routing.
