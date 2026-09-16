# Six-step coding transition, seed10

The completed pilot scored **2/15 official top-1 and top-2 (13.33%)** in **993.583 seconds (16.56 minutes)** including model startup and cleanup. Two tasks and two queries returned; thirteen tasks remained unfinished at the global cutoff. The fixed exposed random15 panel contains 23 queries. Unfinished tasks remain in the full official denominator.

The six-step no-write transition actually fired, confirmed by captured resumed requests. It did not improve final score over the matched terminal-only control: the submitted grids are byte-identical (SHA256 `7d215c547af050df4129b33e7f5eec489eff1d8d4921b43c0a59a4c0e643f955`). Predictions were unchanged before and after cutoff. Host-only final scoring used the exact saved submission.

Captured final usage totals 2,176,749 tokens: 1,748,360 prompt and 428,389 completion. This is a lower bound because 18 of 115 captured requests lacked final usage. The lower recorded count cannot establish a precise token saving against control while streams are incomplete.

The pilot achieved the half-baseline runtime constraint, but missed the six-point score target. Score throughput was 7.2465 points/hour on GH200. This supplies no new four-L4 evidence. The paired seed09 repeat began at 2026-09-10 04:25:02 UTC; it was precommitted before treatment outcomes. No model receives query labels or scored artifacts.

Receipts are in `eval_out/opencode_rlm27_nowrite6_resume_halfbudget_random15_20260910/`: HOST_FINAL_SCORE.json, HOST_SCORE_CURVE.json, TOKEN_CAPTURE_AUDIT.json, and the HTML/PNG report. Full runtime archives remain on the mounted 8T disk.

The host-observed curve reached two points at 761.15 seconds, versus 863.82 seconds in the matched control: about 103 seconds earlier. Checkpoints are sampled observations and are never backdated, so this is approximate delivery timing, not a precise solver-latency estimate. Earlier delivery of the same two answers is useful evidence; it did not translate into additional final points before the fixed cutoff.
