# Ready matched eval15 comparison — OpenCode speed/score pair

This note records the exact fixed panel and the two historical runs cited in
the research review. It is a preparation record for the next representative
15-task comparison; it does not launch a run or add any labels to generation.

## Shared panel

Both bundles contain the same 15 ARC-AGI-2 public-evaluation tasks, with no
query outputs in the generation bundle:

```text
20270e3b e8686506 28a6681f dbff022c 7b5033c1 eee78d87 b0039139
4c3d4a41 97d7923e 136b0064 bf45cf4b f931b4a8 2b83f449 31f7f899
291dc1e1
```

The content hash of `challenges.json` is
`e10d84af5063230654dd9bfbc3ac40f6c59a8bec42bbd6817838137b8dccf8ce`.
The local panel source and split manifests are:

- [baseline bundle](/home/jcole75/arc2026/eval_out/opencode_board_encoding_eval15_coordinator_20260905)
- [faster candidate bundle](/home/jcole75/arc2026/eval_out/opencode_v3_dualseed_punctuation_airv_eval15_20260906)
- [full-concurrency control bundle](/home/jcole75/arc2026/eval_out/opencode_original_fullconcurrency_eval15_20260906)

The selected tasks are the 15 smallest eligible evaluation tasks outside the
pre-existing holdout-30. This is an iteration panel, not a claim about the
full 120-task evaluation.

## Historical comparison

| Run | Score | Points/hour | Startup-inclusive time | Tokens | Concurrency | Policy | Score evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| usual OpenCode reference, `digits-r0` | 6/15 official-equivalent top-2 | 7.78 | 2776.883651 s (46.28 min) | 3,889,116; 259,274/item | 4 | Qwen3.8-27B NVFP4, original structured executable OpenCode, digits, seed `20260905`, no pseudocode prepass | [8T `scores.json`](/media/jcole75/8T/arc2026-runs/opencode-board-encoding-eval15-20260905/confirmation/scores.json), final `digits-r0` row |
| faster dual-v3 candidate | 4/15 official-equivalent top-2 | 10.83 | 1329.792 s (22.16 min) | 1,975,587; 131,706/item | phase 1: 15 workers per source (30 total); phase 2: 16 | Qwen3.8-27B NVFP4, digits v3 seed `20260905` + punctuation v3 seed `20260906`, then punctuation outer AIRV on unresolved tasks | [experiment history](/home/jcole75/arc2026/docs/experiments/arc_relaxed_pseudocode_optimization_20260906.md), candidate SHA `fa24e2342ee42ef32372557b02b2ef3a5d14c3a7fac7a41601e991c2c02c10d7` |

The baseline score is directly reproducible from the local 8T cutoff receipt:
`task_points=6.0`, `tasks=15`, `queries=19`, `query_hits=8`, and
`observed_completion_seconds=2776.88365149498`. The research review rounds
this to 6/15 in 2776.9 seconds.

The faster candidate's 4/15 and 1329.792-second result is documented as a
recovered frozen publication. The local repo retains its complete bundle and
submission hash, but no local `RESULT.json` for that remote run; the score
must therefore be attributed to the frozen history/recovery receipt rather
than presented as a newly re-scored local artifact.

## Frozen execution paths and important settings

The baseline coordinator is
`eval_out/opencode_board_encoding_eval15_coordinator_20260905/run_opencode_board_encoding_confirmation.sh`,
which invokes `run_opencode_champion_arm.sh`. Its `digits-r0` arm used:

```text
model-id qwen38-nvfp4
server qwen38-nvfp4-opencode-taskgroup-c30
opencode-variant xhigh, context 65536, output limit 32768
stage timeout 1200, max unmodified solver steps 6
single-code-only + code-only-phase2-prompt, AIRV single
concurrency 4, final buffer 60 s
seed ARC_OPENCODE_SAMPLING_SEED=20260905
```

The actual frozen arm root is
`/media/jcole75/8T/arc2026-runs/opencode-board-encoding-eval15-20260905/confirmation/digits-r0`.
Its generated `GLOBAL_STARTED_UNIX` precedes server startup and its cutoff
score is measured from that common start, so the 2776.883651-second figure is
startup-inclusive. The script did not preserve a separate server-ready
timestamp, so the startup-only component cannot be recovered exactly.

The faster candidate's service is
`eval_out/opencode_v3_dualseed_punctuation_airv_eval15_20260906/arc-opencode-v3-dualseed-punctuation-airv-eval15-20260906.service`.
Its frozen invocation uses runtime
`/home/ubuntu/arc2026-staged/opencode-pseudocode-opencode-runtime-v44-27b-outer-airv-unverified-focus-20260906`
and result root
`/lambda/nfs/east-3/arc2026-drm/runs/opencode_v3_dualseed_punctuation_airv_eval15_20260906`.
The local runner is
`eval_out/opencode_v3_dualseed_punctuation_airv_eval15_20260906/run.sh`.

Phase 1 starts two source arms under one 30-sequence server: digits with
`--board-encoding digits`, seed `20260905`, and punctuation with
`--board-encoding punctuation`, seed `20260906`. Each uses the pseudocode
prepass, xhigh, context 65536, output limit 32768, precommit reasoning 8192,
precommit output 12288, direct output 8192, direct-candidate output 12288,
final-candidate reasoning 2048, `--stop-on-training-pass`, and 15 workers.
The phase-1 process window is 760 seconds. The residual phase uses punctuation
`--pseudocode-seed-only`, `--airv-mode outer_airv`, 16 workers, and the remaining
time of a 1300-second global generation clock. It attempted only tasks with no
phase-1 training-verified program. All scoring remained host-side after the
candidate was frozen.

## Factors that are not matched

This pair is useful for locating the speed/quality tradeoff, but it is not a
one-factor causal comparison:

1. The policy and prompt differ: original code-only versus pseudocode-seeded
   dual encoding plus a residual AIRV phase.
2. Concurrency differs: 4 for the reference, 30 phase-1 workers and 16 phase-2
   workers for the candidate.
3. The runtime bundle paths differ (`opencode-board-encoding-wave2-runtime-20260905`
   versus `opencode-pseudocode-opencode-runtime-v44-27b-outer-airv-unverified-focus-20260906`).
   Both identify the Qwen3.8-27B NVFP4 service, but binary/config identity was
   not independently proven from the surviving local artifacts.
4. The candidate phase-2 command does not explicitly set
   `ARC_OPENCODE_SAMPLING_SEED`; its effective default is not recoverable from
   the local bundle. A next comparison should pin it.
5. The baseline has a direct local cutoff score receipt; the candidate's score
   is a recovered frozen-publication record. Neither artifact provides a clean
   server-ready-only duration, so compare startup-inclusive wall time only.

For the next run, use this same panel and challenge hash, pin one shared
Qwen3.8-27B NVFP4 runtime and seed, run original OpenCode and the candidate
under one global startup-inclusive clock, and record server-ready time,
admitted/completed samples, tokens, and scores at each frozen deadline.
