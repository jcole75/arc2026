# Original-policy repeat: large observed seed variation

Both repetitions completed all15tasks and23queries on the same exposed public-evaluation random15 panel and identical GH200 model/resources. Independent host-side comparison of submission.json against the evaluation solutions reproduced the dashboard scores exactly.

| Sampling seed | Official top1/top2 | Startup-inclusive completion | Points/hour |
|---|---:|---:|---:|
|20260910|6.0/15 (40.0%)|2098.09s (34.97min)|10.30|
|20260909|1.0/15 (6.67%)|2102.09s (35.03min)|1.71|

The observed mean is3.5/15 (23.33%) over two repetitions of the same15tasks. This is not a30-task evaluation, an estimate with tight uncertainty, or independent confirmation. The one repeat solve overlaps the seed10 solves. The earlier6/15 result should no longer be described as a stable40% baseline score.

A frozen-file comparison found only PLAN/COMMANDS path/seed metadata and the seed-validator literal changed. Model image, command, weights mount, context/output limits, concurrency15, challenge digest and KV allocation match. The runner sets ARC_OPENCODE_SAMPLING_SEED from each plan, and the isolated proxy forwards it as the request seed. Existing1200-second stage and600-second rescue limits remain in both runs; an all-task terminal result does not mean every task reached a usable executable solution.

The repeat's completed-task token lower bound is3,406,582 (2,369,902prompt and1,036,680completion), about227,105/task. This excludes incomplete HTTP/helper accounting and is not an exact compute total. Training-only trace review found the dominant failure was executable delivery: seed10 wrote6 programs and verified6; seed09 wrote2 and verified2. Rescue was entered by12 versus14tasks and produced3 versus1 immediate training passes. Both runs had15 protocol-clean tasks and no protected-fixture mutations. All failed final records retained the seeded NotImplementedError stub; there were no recorded transport, parser or sandbox failures. The seed09 result also contains one training-passing program that failed the query test, so training fit is not equivalent to an official solve.

The original repeat controller exited successfully and removed its owned server. The independently queued earlier-rescue2 pilot started at Unix1788996853.889, less than one second after the repeat terminal marker at1788996853.014. This preserves isolated timing with negligible inter-run idle time. The pilot retains seed10 and the original allowances, changes only the no-write step trigger6→2, and has a predeclared2100-second external budget. Its half-time score target remains6/15 by1049.05seconds; even a promising result needs a second-seed repeat and independent-panel confirmation.

Reproduction: `python3 scripts/analyze_opencode_original_seed_repeat_20260909.py`. Detailed per-task paired scores, token records and submission SHA256 values are in `opencode_original_seed_repeat_20260909.json` beside this file. This analysis and the query solutions are host-only; neither is deployed to the solver.
