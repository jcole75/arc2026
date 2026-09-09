# Interim task-cost evidence for screening

Observed 2026-09-09 12:58 UTC. The native-continuation control remains running;
its remote controller PID 687867 was verified alive and GPU utilization was
100%. This is descriptive accounting, not evidence of a successful routing policy.

The dashboard's bound snapshot contains 11 completed tasks out of 15, with
6.5 official top-2 points on the full denominator. Four tasks remain unresolved.

| Completed-task group | Tasks | Official top-2 points | Recorded tokens | Sum of task seconds |
|---|---:|---:|---:|---:|
| Positive query credit | 7 | 6.5 | 3,177,918 | 8,334.26 |
| Zero query credit | 4 | 0 | 4,910,717 | 13,460.83 |

Zero-credit completions account for 60.7% of recorded completed-task tokens.
These groups are defined retrospectively using host scores. They must not be
used to select tasks, tune screening thresholds, or terminate this frozen run.
Tokens exclude unfinished work and are incomplete pending final accounting.
Summed task durations overlap under concurrency and are not batch wall time.

The first captured 6.5-point prediction checkpoint appeared at 2,463.005
startup-inclusive seconds (41.05 minutes). Current elapsed time is much longer;
this distinction motivates measuring banked answers over time, rather than
only final completion. It does not establish the matched half-time goal.
The panel has six known training/collection overlaps, and is not an unseen
confirmation panel.

The next screening decision remains based on the separate frozen development
shadow experiment: compare forecasts with immutable, time-bound host outcomes,
charge screening overhead, and include false negatives. Any later routing
policy needs an equal-budget comparison and a separate confirmation panel.

Evidence: [snapshot and derived counts](/media/jcole75/8T/arc2026-runs/opencode_triage_cost_diagnostic_20260909/DIAGNOSTIC.json).
The receipt binds the exact source snapshot by SHA-256.

## Later observation — 13:20 UTC

The same frozen run reached 14/15 completed tasks and 7.5/15 official top-2
points, with only `faa9f03d` unfinished. Completed-task token accounting rose
to 20,176,565 (still incomplete): 9,774,986 on eight positive-credit tasks and
10,401,579 on six zero-credit tasks. The first captured 7.5-point snapshot was
at 8,429.647 startup-inclusive seconds (140.49 minutes), compared with the
6.5-point snapshot at 41.05 minutes. Thus an additional point arrived after
roughly 99.44 more minutes of batch wall time. This is retrospective marginal
return accounting, not a trained stopping rule or a prediction of future runs.

The complete source snapshot is archived as
`opencode_triage_cost_diagnostic_20260909/NATIVE_CONTROL_SNAPSHOT_1788960054.json`.
The original table above remains the earlier 11-completion observation.
