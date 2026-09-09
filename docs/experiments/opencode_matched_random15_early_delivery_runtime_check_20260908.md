# Matched random15 early-delivery hypothesis: runtime check

This follow-up audits the actual frozen implementation behind the earlier
early-delivery recommendation. It reads evaluator source and retained
training/runtime metadata only. Expected query outputs and gold labels were not
used. A preliminary debug print accidentally exposed a truncated candidate row;
it was not analyzed, persisted, or used for this conclusion.

The recommendation is **retracted as a speed priority**. The current runner
already stops at the first observed training pass; the measured delay after that
pass is sub-second. The run did not enable the separate early-source queue, but
there is no evidence that a verified candidate was waiting on publication or
host checkpointing for a material amount of time.

## What the implementation actually does

In `scripts/eval_opencode_precommit_reconcile_arc2.py`, `run_stage()` selects
`validate_training_snapshot` as the `stop_validator` when
`stop_on_training_pass` is enabled. The callback is passed to
`harness.run_opencode_agent()` with `solver.py` as `stop_watch_path`.

In `src/modules/opencode_arc_runner.py`, the watcher:

1. polls the watched file every 0.25 seconds;
2. requires the size and mtime to remain unchanged for 0.75 seconds;
3. runs `tests.py` in the host training fixture with a 15-second verifier bound;
4. atomically escrows a passing source through a pending file and `os.replace`;
5. sends SIGTERM to the OpenCode process and returns `stop_reason=validated_watch`.

The matched RLM records show `code_delivery_reserve_seconds=0`, an empty
`source_snapshot_journal` for all 15 unique tasks, and `source_snapshot_sink`
was therefore not part of this run. That sink is an optional preterminal source
queue for a different diagnostic; it is not evidence of a delayed publication
in this arm.

## Measured pass-to-stage and checkpoint timing

The table uses the training journal's final passing timestamp and the stage
return time. `solver.py` mtime is retained only as a source-write proxy because
the matched arm did not publish a source-sink event. The first host checkpoint
observed after that proxy is shown separately; it is not treated as an exact
source-publication timestamp.

| Task | Final pass elapsed | Stage end | Pass to stage end | Source mtime to first later host checkpoint |
| --- | ---: | ---: | ---: | ---: |
| `16b78196` | 2790.695 s | 2790.900 s | 0.205 s | ~3.6 s to checkpoint 10 |
| `4c7dc4dd` | 3318.842 s | 3319.190 s | 0.348 s | ~9.9 s to checkpoint 11 |
| `6e4f6532` | 5699.985 s | 5700.280 s | 0.295 s | ~5.2 s to checkpoint 15 |
| `faa9f03d` | 7722.586 s | 7722.960 s | 0.374 s | ~17.2 s to checkpoint 17 |

The host-checkpoint lag is measured from a filesystem mtime proxy and includes
record merge, observer work, and checkpoint file publication. Even the largest
observed value is tiny relative to the 5700–7726 second task trajectories. The
implementation therefore does not support the claim that moving verified-source
publication earlier would recover the missing 6/15 checkpoint by 1050 seconds.

The final native SQLite audit is now authoritative for compaction accounting:
110 native compaction messages, 2,494,789 input tokens, 1,150,870 output
tokens, and 36.8788% of assistant output. The queued nonthinking-compaction
arm remains the relevant one-factor context experiment.

Evidence bindings:

- `scripts/eval_opencode_precommit_reconcile_arc2.py:1668-1750,1896-1922,2016-2032`
- `src/modules/opencode_arc_runner.py:2576-2598`
- `/media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/rlm/pilot/records.json`
- `eval_out/opencode_rlm_matched_public_pairs_20260908/random15/live_score/checkpoints/rlm/`
- `docs/experiments/opencode_rlm_random15_final_native_cost_20260908.json`
