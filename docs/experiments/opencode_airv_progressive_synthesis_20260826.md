# OpenCode AIRV / progressive synthesis — 2026-08-26

## Scope and evidence boundary

This is a read-only synthesis of completed GH200 artifacts.  It does not
alter the frozen evaluator, notebooks, ensemble implementation, or any live
run.  Scores below are recomputed from the saved per-query dashboard/result
records using the Kaggle-style task macro:

`sum_over_tasks(query_hits / task_test_count) / task_count`.

The authoritative best broad result is:

- `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-earlier.json`
- raw source: `ubuntu@192.222.56.189:/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_taskgroup_precommit_reconcile_c30_20260825.records.json`

The completed lower-concurrency shard aggregate remains useful supporting
evidence, but is no longer the best observed score:

- `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200-production-baseline-finalcoverage.json`

The completed diagnostic archives are:

- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T083014Z-gh200a-airv3-3dc-4c-c6`
- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T084617Z-gh200b-airv2-938-9bb-c4`
- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T091452Z-gh200a-airv2-625-c7-c4`
- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T093340Z-gh200b-airv2-88bc-e12-c4`
- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T0917Z-gh200a-progressive2-smoke-409-783-c2`
- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T093811Z-gh200a-progressive2-88bc-e12-c2`
- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T101607Z-gh200b-airv2-2d-446-c4`
- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T1534Z-gh200a-toolfirst-c30-zero-write-stopped`
- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T1534Z-gh200b-codeonly-toolfirst-c30-zero-write-stopped`
- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T1552Z-gh200a-high-ctx65-c30-zero-write-stopped`

The completed, task-matched strict AIRV3 dashboard is:

- `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-airv3-409-783-c6-20260826.json`

“Stage error” in the archive table is a saved individual stage with a
non-empty `error`; “record error” is a saved view/query record with an
`error`.  The production dashboard additionally has its own aggregate
timeout/stage accounting, reported separately.  This distinction avoids
mistaking a runtime-recovery attempt or invalid candidate for an evaluator
crash.

## Best broad score: completed long-stage c30

`grouped-earlier.json` is a completed single-endpoint c30 run over the full
30-task / 50-query manifest.  It used Qwen3.8-27B-NVFP4, 65,536 context,
32,768 output, a 14,400-second code-stage limit, and an 8,192-token recorded
precommit reasoning budget.  The saved per-query records independently
recompute to:

| Metric | Independently recomputed result |
| --- | ---: |
| Query top-1 / top-2 hits | 21 / 21 of 50 |
| Official task-macro top-1 | 13.333333 / 30 = 44.4444% |
| Official task-macro top-2 | 13.333333 / 30 = 44.4444% |
| Top-2-only lift | 0 query hits; 0.0 task points |
| Run wall | 14,658.01 s (4:04:18) |
| Sum task seconds | 185,415.63 s |
| Mean / median / p90 / max task seconds | 6180.52 / 5247.20 / 11319.02 / 14657.89 s |
| Sum precommit / solver stage seconds | 22,734.37 / 162,669.98 s |
| Task errors / query errors / stage errors | 4 / 7 / 0 |
| Final training verification | 30 / 30 tasks passed |
| Solver changed / explicit solver-done event | 30 / 24 tasks |
| Solver event streams | 30 / 30; 9,501,003 saved bytes |

All 30 precommit calls ended at the length cap.  Their retained API usage is
81,291 prompt tokens plus 983,040 completion tokens (1,064,331 total).  The
OpenCode solver stages do not retain API token usage, so an exact solver-token
total is unavailable; event-stream bytes and stage seconds are the saved
compute proxies.  The scratch tree was removed after completion and the tool
traces have no timestamps, so exact first-solver-write latency cannot be
reconstructed from the surviving artifact.  These unavailable fields must not
be silently estimated.

### Why the persisted merge understated this run

The raw v1 merge reports 50 records, only 10 used, 38 rejected for protocol,
and only 10 attempt-1 slots filled.  That was an audit-classification failure,
not the generated-answer score.  The original audit marked 24 tasks unclean
because ordinary sandbox commands such as `ls /workspace` and
`python3 /workspace/...` were classified as successful forbidden access.  A
path-aware re-audit finds 108 such false-positive events, 0 genuine successful
forbidden events, 0 genuine blocked attempts, and 0 protected-input mutations.
Only 6/30 tasks were recorded clean, while 30/30 are normalized clean.

Consequently, the earlier persisted 4/30 result measures the false-positive
merge filter.  The valid performance evidence is the saved generated records:
13.333333/30 top-1 and top-2.  This corrected long-stage c30 run is now the
reference for matched-task expectation monitoring.

## Supporting lower-concurrency aggregate

The production shard aggregate combines an explicit, duplicate-free manifest
of completed low-concurrency c2/c4 shards.  It covers all 30 tasks and 50
queries, but it is **not** a single c30 run.  It is 1.5 task points below the
corrected long-stage c30 result and is retained as a lower-concurrency
comparison, not the authoritative score reference:

| Metric | Independently recomputed result |
| --- | ---: |
| Query top-1 / top-2 hits | 19 / 19 of 50 |
| Official task-macro top-1 | 11.833333 / 30 = 39.4444% |
| Official task-macro top-2 | 11.833333 / 30 = 39.4444% |
| Top-2-only lift | 0 query hits; 0.0 task points |
| Sum task seconds | 43,501.53 s |
| Mean / median / p90 / max task seconds | 1450.05 / 1342.94 / 2552.65 / 2730.03 s |
| Recovery tasks / aggregate task errors / query errors | 8 / 8 / 15 |
| Aggregate stage errors / timed-out stages | 16 / 16 |
| Protocol-clean tasks | 30 / 30 |
| Successful forbidden access / blocked attempts | 0 / 0 |

The 16 aggregate stage errors are timeouts in this completed shard aggregate, not
evidence of label access: all 30 completed tasks are marked protocol clean,
have clean fresh-workspace preflight, and use the same recorded runtime tool
hash (`59e1…001a3`).

## True c30 stress runs and expectation-based stopping

The following experiments put 30 OpenCode jobs against one GH200 vLLM.  They
measure throughput-pressure behavior and are not direct proxies for Kaggle,
where the fallback has four independent L4 endpoints and admits one worker per
endpoint.

| Configuration | Terminal scope | Wall s | Top-1 / top-2 task points | Query hits | Interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| Long-stage c30, precommit + code | 30 tasks / 50 queries | 14658.01 | 13.3333 / 13.3333 of 30 (44.44%) | 21 / 21 | Best broad score after path-aware audit normalization; 14,400 s stage limit |
| Baseline, stage 1,800 s, precommit + code | 30 tasks / 50 queries | 3067.71 | 2.5 / 2.5 of 30 (8.33%) | 4 / 4 | Completed c30 stress baseline; severe quality loss versus the low-concurrency aggregate |
| Progressive2, identity then optional rot90 | 30 / 50 | 5566.80 | 4.5 / 4.5 of 30 (15.0%) | 6 / 6 | Completed; better than plain c30 but still far below the low-concurrency aggregate |
| Baseline, stage 3,600 s | stopped at 9 / 30 tasks | partial | 1.5 / 1.5 of 30; 16.67% completed-only | 2 / 2 of 14 | Stopped after a matched-task expectation alert; not a full-run score |
| Tool-first, standard direct precommit + code | stopped at 0 / 30 tasks | 1258.18 | not scoreable | not scoreable | Zero solver writes after 20.97 min; stopped on decisive throughput evidence before the score gate |
| Tool-first, single-code-only | stopped at 0 / 30 tasks | 1047.11 | not scoreable | not scoreable | Zero solver writes after 17.45 min; removing precommit did not fix c30 throughput |
| Tool-first, single-code-only, `high`, 65K / 32K | stopped at 0 / 30 tasks | 818.49 lower bound | not scoreable | not scoreable | Zero solver writes; the larger context/output caps still did not make one-endpoint c30 productive |
| Tool-first, single-code-only, `xhigh`, 32K / 16K | stopped at 20 / 30 tasks | terminal wall unavailable | 0 / 0 of completed subset | 0 / 0 of 31 | First write at 705.00 s, but the first eligible eight-task score gate and the later 20-task snapshot were both clearly below expectation |
| Bounded-precommit c4 efficiency variant, `xhigh`, 65K / 32K | stopped at 10 / 30 tasks | 4093 s at gate | 2.5 / 2.5 of completed subset | 4 / 4 of 15 | Faster completion throughput than old c30 at the same wall, but only 0.4167 of the exact matched reference score |

The stopped 3,600-second run completed
`16de56c4,247ef758,3dc255db,409aa875,53fb4810,78332cb0,7b0280bc,c7f57c3e,d35bdbdc`.
Those same task IDs contribute 4.0 points in the corrected long-stage c30
reference but only 1.5 points in the live arm, a 0.375 ratio.  The subset was
exactly representative rather than an unlucky hard prefix: its historical
mean task score equals the full-reference mean.  All nine records were protocol-clean, training-verified,
and free of forbidden-access findings, so stopping addressed model-quality
underperformance rather than an infrastructure or security failure.

The monitor now computes this comparison continuously from exact completed
task IDs against the corrected `grouped-earlier.json` reference.  It requires
at least eight matched tasks, at least two reference
points, and a historically representative/easier subset before declaring a
run clearly low; both top-1 and top-2 must be below 50% of the matched
reference.  This guards against the misleading case where historically wrong
tasks merely finish first.  The stopped artifact is archived at:

- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T131536Z-gh200b-baseline-stage3600-fullc30-c30-stopped`

The two later tool-first c30 arms failed a different gate.  Both selected the
same full 30-task / 50-query manifest, used 65,536 context, 32,768 output, and
a 1,800-second code-stage limit.  Arm A retained the standard direct precommit;
arm B used `single_code_only`.  At their scoped stops, all 30 tasks in each arm
were still in `code`, no `solver.py` differed from the 212-byte stub, no task
had `solver_done`, and the checkpoint still contained zero records and 100
empty slots.  The start timestamps and terminal dashboard timestamps give
first-write lower bounds of 1258.18 seconds (20.97 minutes) for A and 1047.11
seconds (17.45 minutes) for B.  This is not a 0% score: no task reached a
scoreable state, so the eight-matched-task score gate was ineligible.

The streams were active rather than stuck before inference.  Every task had a
non-empty solver event stream (851,676 bytes total for A; 913,629 for B), while
vLLM accumulated 160 and 167 preemptions, respectively.  Neither dashboard
recorded a task error.  The defensible conclusion is a single-endpoint c30
throughput/preemption failure, not a comparison of solution quality and not an
error in the precommit phase.  The preserved artifacts are:

- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T1534Z-gh200a-toolfirst-c30-zero-write-stopped`
- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T1534Z-gh200b-codeonly-toolfirst-c30-zero-write-stopped`

Raising the code-only arm to `high`, 65,536 context, and 32,768 output did not
repair the throughput failure.  Its 30 active solver streams accumulated
919,962 bytes and 160 vLLM preemptions, but none changed the solver stub or
emitted a done event before the scoped stop.  The run-start and archived
dashboard timestamps give an 818.49-second no-write lower bound.  This arm is
preserved at:

- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T1552Z-gh200a-high-ctx65-c30-zero-write-stopped`

The reduced 32,768-context / 16,384-output `xhigh` arm eventually wrote at
705.00 seconds, but speed did not translate into quality.  At the first
eligible eight-task snapshot it had 0.0 top-1/top-2 points against 3.0/3.0 for
the exact same tasks in the corrected reference; historical ease was 0.84375,
so both score ratios of zero satisfied the conservative stop gate.  Before the
scoped stop completed, the terminal dashboard contained 20 tasks / 31 queries,
still 0 hits and 0 task points, against 8.0 matched reference points with ease
0.90.  Nineteen tasks had entered runtime recovery, 28 completed query rows
carried errors, and all 20 completed task audits were clean.  The dashboard is:

- `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-codeonly-toolfirst-high-ctx32-fullc30-c30-repB-20260826.json`

### Best-score reproduction compatibility check

The first nominal reproduction of the 44.44% run was not execution-compatible
despite matching its headline c30, context, output, and stage limits.  Current
direct-precommit code supplied an 8,192-token reasoning budget and could invoke
a new no-thinking format-repair request.  Seventeen solver processes therefore
launched between 148.42 and 352.67 seconds (median 193.66), while the historical
run's precommit minimum / median / maximum were 686.67 / 757.94 / 831.49
seconds.  The phase split was real, not a dashboard artifact.  The arm was
stopped with 17 tasks in code, 13 still in precommit, and zero scoreable records.

Raw historical evidence explains the difference: all 30 old precommits ended
at the 32,768-token length cap, had empty visible content and non-empty
reasoning, failed parsing, and launched no format repair.  They supplied no
attempt-2 candidates and reconciliation never ran.  The current remote solver
prompt is byte-identical to the saved old prompt, `solver_use_precommit_reasoning`
is false, and attempt 1 is still the executable code candidate.  Top-1 prompt
and scoring semantics are therefore comparable, but the staggered mixed
request schedule was not a strict reproduction, and top-2 behavior could have
differed if repaired precommits parsed.  A compatible rerun must omit the
primary reasoning-budget fields and disable precommit format repair; matching
only the recorded numeric budget is insufficient.

The stopped diagnostic dashboard is:

- `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-best44-repro-xhigh-ctx65-out32-fullc30-c30-20260826.json`

### Exact-compatibility concurrency A/B (live interim evidence)

Two later arms restore the historical request shape: unrestricted precommit
reasoning, no format-repair request, `xhigh`, 65,536 context, 32,768 output,
and a 14,400-second limit for both precommit and solver.  They are a configured
one-factor comparison between c8 and c30.  At the 2026-08-26T17:48:29Z scoring snapshot
both were still live; their partial scores below are monitoring evidence, not
terminal run scores.

| Arm | Host / PID | Raw source | Dashboard |
| --- | --- | --- | --- |
| c8 | `ubuntu@192.222.50.245`, `2975438` | `/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_best44_compat_xhigh_ctx65_out32_fullc30_c8_20260826_1204.records.json` | `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-best44-compat-xhigh-ctx65-out32-fullc30-c8-20260826.json` |
| c30 | `ubuntu@192.222.56.189`, `110529` | `/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_best44_compat_xhigh_ctx65_out32_fullc30_c30_20260826_1125.records.json` | `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-best44-compat-xhigh-ctx65-out32-fullc30-c30-20260826.json` |

The exact evaluator argv on each host is the following, with only the three
run-artifact names and `--concurrency` value differing:

```text
/usr/bin/python3 -u scripts/run_nvarc_opencode_fallback.py --challenges dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json --nvarc-submission eval_out/holdout30-empty-nvarc.json --output eval_out/<run>.submission.json --records-output eval_out/<run>.records.json --scratch-root eval_out/<run>.scratch --base-url http://127.0.0.1:8000 --model-id qwen38-nvfp4 --context-size 65536 --output-limit 32768 --stage-timeout 14400 --precommit-timeout 14400 --recovery-timeout 1 --final-candidate-timeout 1 --reconcile-output-limit 12288 --reconcile-timeout 900 --precommit-reasoning-budget 8192 --precommit-output-limit 32768 --precommit-unrestricted-reasoning --no-precommit-format-repair --direct-output-limit 8192 --direct-candidate-output-limit 12288 --final-candidate-reasoning-budget 2048 --concurrency <8-or-30> --airv-mode single --opencode-variant xhigh --opencode-bin /home/ubuntu/.opencode/bin/opencode --bwrap-bin /usr/bin/bwrap --sandbox-network-mode isolated
```

The exact substitutions are:

- c8 `<run>` = `arc_holdout30_opencode_nvfp4_best44_compat_xhigh_ctx65_out32_fullc30_c8_20260826_1204`, `<8-or-30>` = `8`.
- c30 `<run>` = `arc_holdout30_opencode_nvfp4_best44_compat_xhigh_ctx65_out32_fullc30_c30_20260826_1125`, `<8-or-30>` = `30`.

Both remote trees independently hash to the same evaluator, runner, challenge,
and empty-primary artifacts:

| Artifact | SHA-256 on both hosts |
| --- | --- |
| `scripts/run_nvarc_opencode_fallback.py` | `c19e1b64cb5f5b3968627ed32258c425b94b6798203100165977a4364fec6727` |
| `scripts/eval_opencode_precommit_reconcile_arc2.py` | `79c9e43a4de5a0d63b95f488568137c47c0dc29677b5939c87cb12d569c0b354` |
| holdout30 challenges JSON | `5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c` |
| `holdout30-empty-nvarc.json` | `50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e` |

Both dashboards report the same hardened runtime-tool hash
`59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3`.
Both model servers also have byte-identical launch argv:

```text
/usr/bin/python3 /usr/local/bin/vllm serve --model /models/Qwen3.8-27B-NVFP4 --host 0.0.0.0 --port 8000 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --max-model-len 262144 --quantization compressed-tensors --served-model-name qwen38-nvfp4 --kv-cache-memory-bytes 55834574848 --enable-prefix-caching --language-model-only --max-num-batched-tokens 32768 --max-num-seqs 30 --speculative-config {"method":"mtp","num_speculative_tokens":2}
```

After normalizing the run-specific artifact paths, the evaluator argv differ
only at `--concurrency 8` versus `--concurrency 30`; the dashboards' complete
protocol settings dictionaries likewise differ only in `concurrency`.  This
proves a one-factor *configured protocol* comparison.  It does not make the
two stochastic generations bitwise paired: they use separate GH200/model-server
instances with different server histories.

The compatibility check itself succeeded.  The c30 precommit-to-solver launch
distribution was 688.90 / 766.58 / 803.30 / 831.66 seconds
(min/median/p90/max), closely matching the historical 686.67 / 757.94 /
814.57 / 831.49 seconds.  The c8 first cohort transitioned in 309.46 / 324.52 /
354.80 seconds (min/median/max), and its first solver write arrived at 811.99
seconds.  At this interim snapshot c8 had four clean completions / seven
queries and 4.0 task points against 4.0 on the same tasks in the reference;
c30 had twenty-one clean completions / thirty-four queries and 10.833333
points against 11.0, a 0.984848 matched ratio.  Its last three additions were
`d35bdbdc` (1/3), `2d0172a1` (1/2), and `4c416de3` (1/1); all three improved
tasks that contributed zero reference points.  Neither arm satisfied the
conservative stop gate.  c8 had 8 running / 0 waiting requests with no
additional preemptions (160 cumulative); c30 had 9 active solver jobs / 0
vLLM waiting with 224 cumulative preemptions.  Terminal timing and score rows should replace this
paragraph when both arms finish or are intentionally archived.

The later c4 efficiency arm was intentionally not labeled an exact
reproduction.  It retained the current bounded 4,096-token / 8,192-output
precommit plus format repair and used a 1,800-second solver limit.  At 3,116
wall-seconds it had completed eight tasks, versus only six old-c30 tasks whose
saved task elapsed time was at most 3,116 seconds.  Its matched score was then
exactly at the non-triggering boundary: 2.5/5.0 top-1 and top-2.  Two more
clean completions were misses on tasks that added one old-reference point,
so the gate triggered at ten tasks / fifteen queries: 2.5/6.0 = 0.416667 for
both ranks, with historical ease 1.35.  The partial had four top-1/top-2 query
hits, three query errors, three solver-stage timeouts, and ten protocol-clean
task audits.  This is a useful speed/quality tradeoff observation, but not a
production-score estimate or a clean concurrency-only comparison.  Its
terminal dashboard is:

- `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-baseline-control-xhigh-fullc30-c4-20260826.json`

## Strict AIRV diagnostics

Each archived strict cohort uses task-grouped AIRV with 65,536 context, output limit
32,768, a 1,800 s stage limit, and isolated sandbox networking.  AIRV2 has
identity plus rot90; AIRV3 adds vmirror.  All are selected baseline misses,
not random samples.  Thus their zero scores measure failure to recover these
specific holes; they are not a new estimate of overall accuracy.

| Archive / views | Tasks / queries | Macro top-1 / top-2 (points) | Query hits top-1 / top-2 | Wall s | Sum view s | Record errors / stage errors | Recovery views | Train-failed views |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AIRV3 `3dc255db,4c416de3` / identity, rot90, vmirror | 2 / 2 | 0.0% / 0.0% (0 / 0) | 0 / 0 | 2495.44 | 10685.24 | 3 / 0 | 3 | 3 |
| AIRV2 `9385bd28,9bbf930d` / identity, rot90 | 2 / 3 | 0.0% / 0.0% (0 / 0) | 0 / 0 | 2439.79 | 6566.73 | 2 / 0 | 2 | 0 |
| AIRV2 `62593bfd,c7f57c3e` / identity, rot90 | 2 / 3 | 0.0% / 0.0% (0 / 0) | 0 / 0 | 2498.60 | 7084.57 | 2 / 0 | 2 | 2 |
| AIRV2 `88bcf3b4,e12f9a14` / identity, rot90 | 2 / 4 | 0.0% / 0.0% (0 / 0) | 0 / 0 | 2523.42 | 8979.73 | 6 / 0 | 6 | 6 |
| AIRV2 `2d0172a1,446ef5d2` / identity, rot90 | 2 / 4 | 0.0% / 0.0% (0 / 0) | 0 / 0 | 2507.06 | 9858.61 | 8 / 0 | 8 | 8 |

Across these five strict cohorts outside the `409aa875,78332cb0` match: 10
tasks, 16 queries, 0 top-1
and 0 top-2 query hits, 0.0 task-macro points.  Together they contain 43,174.88
saved view-seconds, 21 record-error/recovery rows, 19 train-failed rows, and 0
saved individual stage errors.  The wall duration of each cohort is governed
by the slowest task/view; the sum of per-view elapsed time shows the actual
generation work.  In this unrelated two-task AIRV3 archive, the extra view has
no observed quality gain and costs 10,685 view-seconds; the task-matched AIRV3
result below is materially different and must not be collapsed into this row.

Each strict result summary says `protocol_clean: true`.  The four older
archives have 26/26 clean saved per-view rows with 0 blocked attempts and 0
successful forbidden execution, but their dashboards have
`runtime_tool_clean: false` and no runtime-tool hash.  That is an
evidence-format limitation, not a positive cheat finding.  The newer
`2d0172a1,446ef5d2` archive is stronger: all records are clean, 324 unique
trace entries were scanned, 0 blocked/successful forbidden access was found,
and the hardened runtime-tool hash is present.  Its two raw
solution/checkpoint regex matches are benign model-authored “UNIQUE VALID
SOLUTION” text, not artifact access.

## Matched strict AIRV3 reference: `409aa875,78332cb0`

The additional AIRV3 dashboard is the completed strict reference on the same
two tasks as progressive2.  The dashboard source points to
`ubuntu@192.222.50.245:/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_airv3_409_783_c6_20260826_0715/results.checkpoint.json`.
Its saved checkpoint independently reports protocol
`opencode-true-task-airv-v1`, 6/6 completed/planned view jobs, the two exact
task IDs, three query records, and 1.0/2.0 completed top-1/top-2 task points.

| Configuration | Tasks / queries | Views / concurrency | Query hits top-1 / top-2 | Macro top-1 / top-2 (points) | Per-task wall s | Sum view s | Runtime recovery / record errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Strict AIRV3 c6 | 2 / 3 | 3 / 6 | 2 / 3 | 50.0% / 100.0% (1.0 / 2.0) | 1118.91, 801.08 | 4883.56 | 0 / 0 |

At task level, `409aa875` is top-2-only (0/1 top-1, 1/1 top-2), while both
`78332cb0` queries are top-1 and top-2 correct (2/2, 2/2).  The dashboard
marks both tasks protocol-clean with fresh-workspace preflight, 0 successful
forbidden access, and 0 blocked attempts.  As for the archived strict runs,
its dashboard does not retain a runtime-tool hash (`runtime_tool_clean: false`),
so its security evidence is not identical in format to the hardened progressive
artifact.

This is the first useful quality comparison, but it is not an isolated
algorithmic A/B: AIRV3 has three views at c6, whereas progressive2 has two
views at c2 and immediate phase-A publication followed by optional upgrade.
Generation is also stochastic.  It demonstrates that the strict AIRV3 recipe
can solve these exact tasks; it does not prove that its gain is caused by
vmirror, concurrency, or delayed voting alone.

## Progressive2 fallback smoke

The progressive archive is a different protocol: NVARC had both slots empty
for two whole tasks, then phase A generated an identity view and immediately
atomically published it, while phase C offered rot90 as an optional distinct
upgrade.  It used c2 and 65,536 context / 32,768 output, but a 360 s
precommit limit and 16,384 precommit output limit.  It ran four completed
view attempts:

| Task | Test queries | Identity + rot90 outcome | Top-1 / top-2 hits | Macro points top-1 / top-2 | Task wall s |
| --- | ---: | --- | ---: | ---: | ---: |
| `78332cb0` | 2 | both views clean; rot90 duplicate did not create a distinct slot-2 candidate | 0 / 0 | 0.0 / 0.0 | 689.15 |
| `409aa875` | 1 | both views clean; runner-up became a distinct second candidate | 0 / 1 | 0.0 / 1.0 | 1131.34 |
| Total | 3 | 4 / 4 clean attempts | 0 / 1 | 0.0 / 1.0 | 1131.36 run wall |

The recomputed task-macro is therefore 0.0% top-1 and 50.0% top-2 (1.0 / 2
points).  Its top-2-only lift is one query and one task point.  Phase-A
coverage completed before upgrades: the first identity publication occurred
at 428.04 s for `78332cb0`, and both tasks were covered at 500.11 s.  The four
attempt elapsed times sum to 2820.73 s; c2 run wall time is 1131.36 s.

Raw merge/audit facts are favorable: 3/3 rows used; 0 records rejected for
protocol or structure; 3 attempt-1 slots and 1 distinct attempt-2 slot filled;
2 slots remained empty only because the other task’s second view duplicated
its first candidate.  The six saved view/query audit rows are all clean,
fresh label-free workspaces, all have the hardened runtime-tool hash, and have
0 blocked and 0 successful forbidden-access events.  There were 0 record or
stage errors, 0 recovery views, and 0 train-failed views.

## Matched progressive2 versus strict AIRV2: `88bcf3b4,e12f9a14`

The completed progressive c2 run is task-matched to the strict AIRV2 c4 row
above.  Both score 0.0/2 top-1 and top-2 on four queries, and their wall times
are nearly identical.  The compute and coverage outcomes differ:

| Configuration | Admitted views | Query hits top-1 / top-2 | Macro top-1 / top-2 | Run wall s | Per-task wall s | Final usable fallback slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Strict AIRV2 c4, identity + rot90 | 4 | 0 / 0 | 0.0 / 2, 0.0 / 2 | 2523.42 | 2517.55, 2523.36 | candidates present, but no exact hits |
| Progressive2 c2, identity admitted; rot90 cutoff | 2 | 0 / 0 | 0.0 / 2, 0.0 / 2 | 2507.95 | 2451.61, 2507.95 | 0 / 8 slots |

Progressive used half as many views but did not finish materially faster:
both identity jobs occupied almost the full wall interval, and the cutoff
arrived before either rot90 upgrade was admitted.  More importantly, every
generated identity candidate was exactly its test input.  The copy-input
filter correctly used 0/4 records, filled no slots, and left all eight NVARC
placeholders intact.  There were no protocol/structure rejections; this is a
producer-quality failure, not a merge or task-grouping failure.

The run itself is clean: both whole-task identity bundles published
atomically; 4/4 query rows are present and protocol-clean; 243 unique trace
entries contain no forbidden path, solution/checkpoint access, URL, or network
command; and there are 0 blocked or successful forbidden-access events.  Its
outer records are clean despite nested recovery/training-error metadata.  The
producer now treats exact input copies as missing, promotes a parsed non-copy
second guess when available, and otherwise makes at most one bounded whole-task
replacement request.  This fix is unit-tested and regenerated into both
notebooks, but still requires a runtime rerun before phase A can be called
guaranteed fallback coverage.

## What is and is not a matched comparison

There are now two task-matched comparisons: AIRV3 c6 versus progressive2 c2
on `409aa875,78332cb0`, and AIRV2 c4 versus progressive2 c2 on
`88bcf3b4,e12f9a14`.  The remaining strict tasks (`3dc255db`, `4c416de3`,
`9385bd28`, `9bbf930d`, `62593bfd`, `c7f57c3e`, `2d0172a1`, and `446ef5d2`)
have no progressive match.  All were top-2 misses in the broad baseline, so
the experiments target hard holes rather than randomly sampled tasks.

The matched outcome favors strict AIRV3 on this tiny cohort: AIRV3 c6 has
1.0/2 top-1 and 2.0/2 top-2 task points, while progressive2 c2 has 0.0/2 and
1.0/2.  Progressive's specific contribution is still meaningful but narrower:
it covered both missing tasks quickly, retained coherent whole-task candidates,
and supplied a distinct top-2 answer for `409aa875`; it did not solve
`78332cb0`.  Do not generalize either result without more matched tasks, and
do not attribute the difference to one setting because view count, concurrency,
phase ordering, and stochastic sampling all differ.

The second match is a score tie but an important coverage failure: progressive
spent comparable wall time using half the views, then contributed no usable
non-copy candidate.  That result weakens any claim that identity-first alone
is a dependable fallback producer, while supporting the fail-closed copy-input
filter and placeholder preservation.

## Tool-first evidence remains conditional

The matched GH200 tool-first control does not support enabling the setting in
the production notebook.  On `88bcf3b4,8f215267`, the no-tool-first c2 arm
completed both tasks in 1,000.33 and 572.20 seconds and scored 1.0/2 task
points.  The tool-first arm produced no completed record after roughly 27
minutes and was stopped cleanly.  The preserved dashboards are:

- `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-toolcontrol8k-code32k-cap2-c2-20260826.json`
- `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-toolfirst8k-code32k-cap2-c2-20260826.json`

A final local 3090 comparison shows why the prompt remains interesting as a
bounded repair experiment rather than a global default.  On `c7f57c3e`, the
production-matched no-tool run made its first tool call at 108.4 seconds, never
wrote `solver.py` during its 1,800.23-second code stage, and finished 0/1 in
2,760.35 seconds.  The bounded tool-first arm called a tool at 12.05 seconds,
wrote code at 287.19 seconds, and finished in 968.51 seconds.  It still scored
0/1, although its best direct 28x28 candidate improved cell accuracy from
0.836735 to 0.908163.  Both runs were protocol-clean.  Their archives are:

- `/media/jcole75/8T/arc2026-runs/local3090-opencode-tuning/20260826-baseline8k-code32k-no-toolfirst-c7f57c3e-stage1800-landlock`
- `/media/jcole75/8T/arc2026-runs/local3090-opencode-tuning/20260826-codeonly-toolfirst-code32k-c7f57c3e-stage600-recovery300-landlock`

These controls justify keeping `solver_tool_first=false` for the current L4
notebook.  A shorter tool-first repair stage may still be tested after an
ordinary no-write timeout, but latency improvement alone is not a score gain.

## Scheduling recommendation

1. Preserve valid NVARC candidates exactly.  Apply progressive OpenCode only
   to whole tasks with both attempts genuinely missing/invalid; do not split a
   multi-test task across transformations.
2. Use SJF phase-A identity first and immediately atomically publish only a
   non-copy, structurally valid whole-task bundle.  Do not count a completed
   identity job as coverage until it passes that admission filter.  The
   `409aa875,78332cb0` smoke covered both tasks by 500.11 s, but the matched
   `88bcf3b4,e12f9a14` run spent about 2,508 s and covered neither.
3. Treat rot90 as an optional upgrade, not a requirement.  Deduplicate at the
   whole-task bundle level; do not overwrite a valid identity candidate merely
   to fill slot 2.  If a second answer is still absent near the deadline, a
   bounded direct second-guess request is a separate policy experiment, not a
   reason to delay phase A.
4. Keep AIRV3 as a *scored optional upgrade* rather than discarding it: the
   matched c6 result is materially stronger, but 3 views consumed 4883.56
   saved view-seconds for these two tasks versus progressive's 2820.73 c2
   attempt-seconds.  Under a fixed Kaggle budget, a productive phase-A can run
   first, but AIRV3 is preferable to waiting on an identity job that is only
   producing input copies.
5. Rerun `88bcf3b4,e12f9a14` with the landed copy-input replacement fix before
   locking the L4x4 schedule.  Compare a
   two-view c2/c4 progressive arm against a three-view c6 arm on at least one
   additional matched pair.  Report broad expected performance from the
   corrected 44.44% long-stage c30 result, not by averaging intentionally
   selected tiny cohorts.  Keep the 39.44% low-concurrency shard aggregate as
   a separate efficiency/protocol comparison.
6. Do not schedule 30 simultaneous long-context requests on one endpoint.
   The two tool-first c30 arms produced no solver write in 17.45--20.97 minutes
   and accumulated heavy vLLM preemption.  For Kaggle, retain one admitted
   fallback worker per L4 endpoint (four total) unless a bounded matched test
   demonstrates that a higher per-endpoint setting improves completed,
   non-copy candidates per wall-clock minute.  Keep tool-first disabled by
   default; single-code-only did not rescue the c30 arm.
