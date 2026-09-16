# Early-signal opportunity audit

This is a bounded, label-safe **retrospective** analysis of the completed
native-control random15 panel. It joins the immutable execution-efficiency
receipt to an immutable frozen host-side score checkpoint. It does not feed
scores or query labels into generation, scheduling, or solver selection, and it
made no model or GPU calls.

The reproducible analysis is
[analyze_opencode_early_signal_opportunity_20260909.py](/media/jcole75/8T/arc2026-runs/opencode_early_signal_opportunity_20260909/analyze_opencode_early_signal_opportunity_20260909.py),
with output in
[ANALYSIS.json](/media/jcole75/8T/arc2026-runs/opencode_early_signal_opportunity_20260909/ANALYSIS.json).
The final task-points source is the frozen checkpoint
`00000017-34a7ac44e64dd72c1ab721429cb0c2ff4eb24dc5c895b2bc6bd5c08e40d88c7b.json`,
SHA-256
`36dfbd6a7c202bfbb363a35a1a8c8bcde70f6742634cee2949fb0cea9c1f6286`.
The panel has 15 tasks and 23 query rows; its official-equivalent final score
is 7.5/15 top-1 and 7.5/15 top-2.

The two tables use different clocks and must not be compared row by row. The
timing receipt contains first-write and first-training-pass times elapsed
within each task stage, without task admission timestamps. The host checkpoint
table uses a run-global startup-inclusive clock. Since there are no aligned
absolute admission and event timestamps joining those clocks, the threshold
table is a stage-relative opportunity analysis and the checkpoint table is a
separate host-observer history. This artifact makes no publication-lag or
lost-score inference.

## Stage-relative retrospective cohorts

The point columns are eventual final points belonging to each retrospective
cohort. They are opportunity measures, not points known to a scheduler at the
listed stage-relative threshold.

| Illustrative stage threshold | Tasks with no solver write by threshold | Eventual top-2 points in no-write cohort | Tasks with a training pass by threshold | Eventual top-2 points in pass cohort |
| ---: | ---: | ---: | ---: | ---: |
| 300 s | 15 | 7.5 | 0 | 0.0 |
| 600 s | 14 | 6.5 | 1 | 1.0 |
| 1,050 s | 11 | 3.5 | 4 | 4.0 |
| 1,200 s | 11 | 3.5 | 4 | 4.0 |
| 2,400 s | 5 | 1.0 | 9 | 6.5 |

A hard 300–600 second no-write gate would expose 7.5 and 6.5 eventual points,
respectively, to rejection in this panel. At 1,050–1,200 seconds, the
no-write cohort still contains 3.5 eventual points, from `7b3084d4`,
`8e5c0c38`, `8f3a5a89`, and `aa4ec2a5`. At 2,400 seconds, the no-write cohort
still contains the eventual 1.0-point task `7b3084d4`.

The pass-by-threshold columns are also retrospective: four tasks had a pass by
1,050 seconds and those tasks eventually contributed 4.0 points; nine had a
pass by 2,400 seconds and eventually contributed 6.5 points. Those totals do
not represent a score available at either instant.

## Host-side score checkpoints

These are the immutable host-observer checkpoints, shown on their own
startup-inclusive clock. They provide provenance for the final 7.5/15 result;
they are not threshold matches for the stage-relative table above.

| Checkpoint sequence | Startup-inclusive seconds | Complete tasks | Official top-2 points | Available query rows | Status |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 294.2 | 0 | 0.0 | 0 | running |
| 2 | 705.0 | 1 | 1.0 | 1 | running |
| 3 | 928.3 | 2 | 2.0 | 2 | running |
| 4 | 1,067.5 | 3 | 3.0 | 3 | running |
| 5 | 1,224.7 | 4 | 4.0 | 5 | running |
| 6 | 1,807.9 | 5 | 4.0 | 7 | running |
| 7 | 1,937.5 | 6 | 4.5 | 9 | running |
| 8 | 2,114.4 | 7 | 5.5 | 10 | running |
| 9 | 2,249.2 | 8 | 5.5 | 12 | running |
| 10 | 2,416.3 | 9 | 6.5 | 13 | running |
| 11 | 3,966.9 | 10 | 6.5 | 14 | running |
| 12 | 6,613.7 | 11 | 6.5 | 16 | running |
| 13 | 8,145.6 | 12 | 6.5 | 18 | running |
| 14 | 8,402.9 | 13 | 7.5 | 19 | running |
| 15 | 8,765.5 | 14 | 7.5 | 21 | running |
| 17 | 14,880.4 | 15 | 7.5 | 23 | frozen |

The next useful measurement is to record task admission, solver-stage start,
first write, first pass, and host publication with absolute timestamps in the
same receipt. That would support a real scheduling cutoff analysis; this
artifact intentionally does not manufacture that alignment.
