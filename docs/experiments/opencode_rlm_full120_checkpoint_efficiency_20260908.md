# Full120 observed score versus wall time

Snapshot: 2026-09-08T10:34:43.934778+00:00. This is an interim descriptive report with 93 immutable checkpoints; query scores do not feed generation or scheduling.

| Startup-inclusive wall budget | Completed tasks at last checkpoint | Banked top-2 points / 120 |
|---|---:|---:|
| 30 min | 5 | 4.0 |
| 60 min | 11 | 9.0 |
| 120 min | 32 | 21.5 |
| 180 min | 47 | 26.5 |
| 240 min | 64 | 31.0 |
| 300 min | 76 | 38.0 |
| 360 min | 90 | 46.0 |
| 420 min | 99 | 51.5 |

The first checkpoint recording at least 48/120 points (40%) was observed at 6.32 hours, with 93 tasks complete and 48.0 points.

These times include server startup and host observation delay. They are not inferred first-answer times. The missing matched original-code L4 baseline and known prior task exposure still prevent a goal claim. The archived source snapshot and per-window checkpoint IDs are bound in the JSON companion. No stopping policy was selected from these scores.

![Interim observed checkpoint curve](opencode_rlm_full120_checkpoint_efficiency_20260908.png)
