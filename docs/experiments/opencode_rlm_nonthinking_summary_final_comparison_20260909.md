# Nonthinking RLM random15 final comparison

Generated 2026-09-09T01:12:07.123005+00:00. This report records the completed host-only public-evaluation score for `opencode_rlm_nonthinking_summary_random15_20260908` and preserves the earlier partial budget audit unchanged.

## Verified final run

The Qwen3.8-27B NVFP4 single-arm RLM with `qwen27_nonthinking_matched` compaction finished all 15 tasks and 23 query rows. Host-side official-equivalent task-macro scoring gives **8.0/15 top-1 and 8.0/15 top-2** after **13,586.302 startup-inclusive seconds** (226.44 minutes). The independent host rescore matches the final immutable checkpoint.

Remote `COMPLETED`, `TERMINAL`, `CLOCK`, `records.json`, and `submission.json` were read-only verified. Their hashes match the local 8T archive; generation exit code is 0. The broader archive receipt was still marked `running` when this report was written, so that receipt is not treated as final archive completion.

Reported task-record usage is **28,301,749 tokens** (23,392,483 prompt + 4,909,266 completion), with `exact=false` and `incomplete=true`. This is a completed-record lower bound pending final HTTP/helper accounting, not a billed-token total.

## Comparison

| arm | top-1 / top-2 | startup-inclusive wall | points/hour | wall vs original |
|---|---:|---:|---:|---:|
| Matched original baseline | 3.0 / 3.0 | 2100.533s | 5.142 | 1.000x |
| Matched text RLM | 7.5 / 7.5 | 7837.533s | 3.445 | 3.731x |
| Matched text + vision RLM | 7.0 / 7.0 | 9820.391s | 2.566 | 4.675x |
| **Current nonthinking RLM** | **8.0 / 8.0** | **13586.302s** | **2.120** | **6.468x** |

The nonthinking run adds 0.5 point over the prior text RLM (at 1.733x its wall time), 1.0 point over text+vision (at 1.383x its wall time), and 5.0 points over the original baseline (at 6.468x its wall time). Its absolute score is highest, while its 2.120 points/hour is lower than every comparison arm.

The panel has six explicitly disclosed prior collection/validation exposure IDs. Query labels and outputs stayed out of remote generation and selection; the score was computed on the host from the fixed evaluation solutions.

## Fixed-budget curve

The preserved partial curve has no checkpoint for sequences 15 or 16. The final endpoint is appended as sequence 17 without interpolation.

| checkpoint | elapsed (s) | complete tasks | banked top-2 points | points/hour |
|---:|---:|---:|---:|---:|
| 1 | 294.074 | 0 | 0.0 | 0.000 |
| 2 | 843.892 | 1 | 1.0 | 4.266 |
| 3 | 1263.263 | 2 | 2.0 | 5.700 |
| 4 | 1306.957 | 3 | 3.0 | 8.263 |
| 5 | 1637.224 | 4 | 4.0 | 8.795 |
| 6 | 1707.753 | 5 | 4.5 | 9.486 |
| 7 | 1845.556 | 6 | 5.5 | 10.728 |
| 8 | 1949.458 | 7 | 6.5 | 12.003 |
| 9 | 2111.666 | 8 | 6.5 | 11.081 |
| 10 | 2253.450 | 9 | 6.5 | 10.384 |
| 11 | 2465.487 | 10 | 6.5 | 9.491 |
| 12 | 7694.541 | 11 | 7.5 | 3.509 |
| 13 | 7754.145 | 12 | 7.5 | 3.482 |
| 14 | 8390.125 | 13 | 7.5 | 3.218 |
| 17 | 13586.302 | 15 | 8.0 | 2.120 |

| budget | banked points | complete tasks | points/hour at budget |
|---|---:|---:|---:|
| matched half-baseline target (1050.266s) | 1.0 | 1 | 3.428 |
| matched original baseline wall (2100.533s) | 6.5 | 7 | 11.140 |
| one hour (3600.000s) | 6.5 | 10 | 6.500 |
| two hours (7200.000s) | 6.5 | 10 | 3.250 |

At the 1,050.266-second half-baseline boundary, the run had banked 1.0 point across one completed task, so the preregistered 6-point/half-baseline gate was not met. The final 8.0-point score meets the score target but not the runtime target; the combined gate remains unmet.

## Completion occupancy and tail

The 23 record rows collapse to 15 task durations. Their deduplicated service-area proxy is 59431.36 task-seconds, or 0.292 of the 15-slot configured capacity proxy. The median task duration is 1817.51s, p25/p75 are 1378.35/7430.18s, and the maximum is 13290.71s (2d0172a1); the next is 8741.07s (6e4f6532). The 4549.64s difference is a task-duration gap, not measured wall-clock tail or idle-GPU time because admission intervals are unavailable.

## Next stage and dashboard

The next public run is `opencode_rlm_pseudocode_crossmodel_random15_checkpointed_20260908`. Read-only remote inspection found controller PID 4098264 and teacher-stage process PID 231616 alive; the last explicit teacher STATUS is `running`, with no completed tasks and no score allowed. The status heartbeat is older than the report, so the report preserves its observed timestamp and does not call it a fresh heartbeat.

The dashboard API already selects the next run at `/api/gh200-rlm-pseudocode-crossmodel-public` while keeping the completed nonthinking result at `/api/gh200-rlm-nonthinking-public-eval15`. The local dashboard suite passes 95 tests after isolating temporary lifecycle fixtures from the real archive. No production dashboard code or GPU scheduling was changed for this report.

Machine-readable bindings and caveats are in [the JSON report](./opencode_rlm_nonthinking_summary_final_comparison_20260909.json).
