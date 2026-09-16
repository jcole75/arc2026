# Native-control execution efficiency audit

This audit covers all 15 tasks in the completed GH200 native-continuation
control run `opencode_rlm_27b_native_continue_control_random15_20260909_importfix1`.
It uses only durable timing and metadata: `records.json`, the verifier snapshot
journals, and sanitized event-log timestamps/tool names. It excludes query
inputs and outputs, host scores, raw model text, raw solver source, and verifier
stdout.

The machine-readable per-task artifact is
`/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_native_continue_control_random15_20260909_importfix1/NATIVE_CONTROL_EXECUTION_EFFICIENCY_20260909.json`.
The archived records snapshot has SHA-256
`724f30b294f3168d0a109dc44a109f156048ceab4e54472270c35e9eda0e11ee`.

## Timing results

The first explicit `solver.py` write is the available proxy for a first
executable artifact. The first training pass is the first journal entry with
`training_only_marker=true` and `passed=true`.

| measure | median | mean | range | count |
| --- | ---: | ---: | ---: | ---: |
| first `solver.py` write | 1,938.749 s | 3,172.839 s | 395.202–8,454.696 s | 15/15 |
| first training pass | 1,953.985 s | 4,052.832 s | 409.777–14,583.319 s | 15/15 |
| first write → first pass | 15.264 s | 879.993 s | 14.050–6,495.730 s | 15/15 |
| stage time after first pass | 0.255 s | 0.295 s | 0.196–0.551 s | 15/15 |

Eleven of 15 tasks took more than 1,000 seconds to reach both the first write
and the first passing verifier result. The post-pass tail contained **zero
tool uses, zero event-log events, and zero further solver writes** on every
task; the harness stopped immediately after the validated training artifact.
This makes post-pass repair or a second answer a negligible speed target for
this configuration.

The costly tail is before the first passing artifact. The largest cases were:

| task | first write | first pass | write → pass | tool uses | reported tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| `faa9f03d` | 8,087.589 s | 14,583.319 s | 6,495.730 s | 250 | 6.112 M |
| `6e4f6532` | 1,975.345 s | 7,849.712 s | 5,874.367 s | 49 | 1.148 M |
| `8f3a5a89` | 1,326.046 s | 1,818.645 s | 492.599 s | 30 | 0.687 M |
| `dd6b8c4b` | 801.502 s | 929.373 s | 127.871 s | 19 | 0.298 M |

The control reported 26,288,215 tokens across the 15 tasks (21,682,155 input
and 4,606,060 output), or 1.753 M per task on average and 725,050 at the
median. These are completed-step usage totals; separately reported reasoning
tokens were zero/unavailable and should not be interpreted as a full billing
or wall-time account.

## Helper and continuation metadata

No task used a helper call. The records contain 161 continuation metadata
events across 14 tasks, median 4 and maximum 45 per task. All 15 records say
the native-compaction continuation plugin was disabled, and duplicate
continuation events ignored was zero. The metadata identifies continuation
activity but does not provide its elapsed seconds or token slice, so it is not
valid to call 161 events a measured overhead. It does show that the two long
tails had markedly different profiles: `faa9f03d` had 45 events and `6e4f6532`
had 7.

## Decision for the next experiment

The evidence points to early artifact production and early verifier feedback
as the useful speed direction. The queued early-runnable-artifact/source-capture
experiment should use the same panel and model, record the first write and each
training-only verification, and report how many tasks have a bankable passing
artifact by fixed horizons. A write-triggered verifier or an escalation rule
after repeated failed training snapshots is the smallest policy worth testing;
it directly targets the 6,495-second and 5,874-second write-to-pass tails.

The native control already stops within roughly 0.3 seconds after a passing
artifact. Spending time on post-pass repair, helper calls, or a second answer
is therefore unlikely to improve solves per hour until the pre-pass tail is
shortened.

This is a timing diagnosis, not a score claim. The first-write proxy does not
establish that the intermediate source was correct or executable on the test
inputs.
