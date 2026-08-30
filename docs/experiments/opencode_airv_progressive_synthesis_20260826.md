# OpenCode AIRV / progressive synthesis — 2026-08-26

## Scope and evidence boundary

This synthesis is grounded in completed GH200 artifacts and read-only
monitoring snapshots.  The evaluator, notebook, and ensemble implementation
remain frozen; newly launched controls are identified explicitly rather than
treated as completed evidence.  Scores below are recomputed from the saved
per-query dashboard/result records using the Kaggle-style task macro:

`sum_over_tasks(query_hits / task_test_count) / task_count`.

The authoritative best broad result is:

- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T2305Z-gh200a-best44-compat-c8-complete`
- raw source: `ubuntu@192.222.50.245:/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_best44_compat_xhigh_ctx65_out32_fullc30_c8_20260826_1204.records.json`
- independently verified top-1/top-2: `13.666667/30 = 45.5556%`

The corrected historical c30 result remains the matched expectation reference:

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
- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T2039Z-gh200b-best44-compat-c30-complete`
- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T2305Z-gh200a-best44-compat-c8-complete`

The completed, task-matched strict AIRV3 dashboard is:

- `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-airv3-409-783-c6-20260826.json`

“Stage error” in the archive table is a saved individual stage with a
non-empty `error`; “record error” is a saved view/query record with an
`error`.  The production dashboard additionally has its own aggregate
timeout/stage accounting, reported separately.  This distinction avoids
mistaking a runtime-recovery attempt or invalid candidate for an evaluator
crash.

## Prior broad reference: completed long-stage c30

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
13.333333/30 top-1 and top-2.  This corrected long-stage c30 run remains the
reference for matched-task expectation monitoring, although the later c8 run
is now the best observed full-manifest score.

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
| Long-stage c30, precommit + code | 30 tasks / 50 queries | 14658.01 | 13.3333 / 13.3333 of 30 (44.44%) | 21 / 21 | Historical matched reference after path-aware audit normalization; 14,400 s stage limit |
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

### Exact-compatibility concurrency A/B (both terminal)

Two later arms restore the historical request shape: unrestricted precommit
reasoning, no format-repair request, `xhigh`, 65,536 context, 32,768 output,
and a 14,400-second limit for both precommit and solver.  They are a configured
one-factor comparison between c8 and c30.  Both were live at the initial
2026-08-26T17:48:29Z reproducibility snapshot and both have since finished
naturally.  The chronology below is retained to show why neither arm met an
early stop gate; the terminal comparison supersedes its partial scores.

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
vLLM waiting with 224 cumulative preemptions.

The next material snapshot at 2026-08-26T17:50:57Z strengthened c8 rather
than triggering a stop: `3dc255db` finished correct 1/1 at 2867.28 seconds,
although the historical reference missed it.  c8 therefore reached five
clean tasks / eight queries and 5.0 points against 4.0 matched reference
points, a 1.25 ratio, while admitting the next queued task.  c30 had 21 clean
completions plus one protocol-clean task-level runtime error on `16b78196`;
that task was also a reference miss, so c30 remained at 10.833333 / 11.0
matched points.  Direct vLLM health remained 8 running / 0 waiting on both
hosts, with cumulative preemptions unchanged at 160 and 224.  Terminal timing
and score rows should replace this paragraph when both arms finish or are
intentionally archived.

At the formal c8 score gate (2026-08-26T18:17:08Z, 4444 wall-seconds), the
first eight completions covered 13 queries and scored 6.5 top-1/top-2 task
points against 6.0 on the exact same tasks in the reference, a 1.083333 ratio.
Historical ease was 1.6875; all eight tasks were protocol-clean with no task
or query errors.  The gate was therefore decisively false and the evidence
supports continuing the arm.

| Task | c8 points / reference | c8 task s | c30 points / task s at gate snapshot |
| --- | ---: | ---: | ---: |
| `16de56c4` | 1.0 / 1.0 | 816.43 | 1.0 / 2401.74 |
| `221dfab4` | 1.0 / 1.0 | 1739.09 | 0.0 / 2348.68 |
| `247ef758` | 1.0 / 1.0 | 960.11 | 0.5 / 4071.60 |
| `332f06d7` | 1.0 / 1.0 | 1365.38 | still running |
| `36a08778` | 0.5 / 1.0 | 4392.00 | 0.5 / 3344.89 |
| `3dc255db` | 1.0 / 0.0 | 2867.28 | 0.0 / 3515.94 |
| `409aa875` | 0.0 / 0.0 | 3095.19 | 0.0 / 3640.28 |
| `4a21e3da` | 1.0 / 1.0 | 1607.53 | 1.0 / 3308.91 |

On the seven tasks already complete in both live arms, c8 scored 5.5 points
versus c30's 3.0.  Their summed task times were 15,477.63 versus 22,632.04
seconds (c8/c30 = 0.6839), and the median per-task ratio was 0.7405; c8 was
faster on six of seven, with `36a08778` the exception.  This is useful paired
evidence but remains stochastic and separate-host.  At the same observation,
c30 had 23 tasks / 36 queries, 11.833333 points against 12.0 matched reference
points (0.986111), 23/23 protocol-clean audits, one task-level runtime error,
and no stop-gate condition.

The later 15-task c8 snapshot strengthened the concurrency signal.  c8 had
10.5 points on 24 queries against 9.0 matched reference points (1.166667), after
solving `16b78196` 1/1 where both the historical reference and live c30 arm
failed.  On the 14 tasks then scored in both live arms, c8 had 9.5 points,
c30 had 6.0, and the reference subset had 8.0.  For the 13 pairs with numeric
task times (c8's `446ef5d2` host-execution timeout has no task-seconds value),
c8 used 28,972.45 saved task-seconds versus 41,822.31 for c30, a 0.6928 ratio;
its median per-task ratio was 0.6242 and it was faster on 11/13.  The tradeoff
is breadth: at approximately 6,700 wall-seconds c30 had scored 23 tasks versus
c8's 15, and had 11.833333 total points versus 10.5.  Thus c8 is the stronger
per-task setting in this partial stochastic comparison, while c30 remains the
faster way to cover the whole manifest on one GH200.

The c30 arm then reached the historical full-run score before its own terminal
state.  At 2026-08-26T19:26:45Z, `f560132c` completed with one of two queries
correct (0.5 task points) after 10,859.94 seconds.  This put c30 at 26 scored
tasks / 41 queries and 13.333333 top-1/top-2 task points, exactly tying the
corrected 30-task reference while four tasks remained active.  Those exact 26
matched tasks contribute 13.0 reference points, so the live arm's matched
ratio was 1.025641 and the stop gate remained false.  At the same observation,
c8 had 21 scored tasks / 34 queries, 12.5 points against 11.0 matched reference
points, two task errors, and nine tasks still in flight or queued.  Both arms
remained protocol-clean with zero successful forbidden access and zero blocked
attempts.  These are still partial milestones; terminal rows below should
supersede them after natural completion.

The c30 arm finished naturally at 15,193.63 wall-seconds (4:13:13.63).  An
independent comparison of its final submission against the 30-task solution
file gives 20/50 top-1 hits and 20/50 top-2 hits, for exactly 13.333333/30
(44.4444%) at both ranks and no top-2-only lift.  This ties the corrected
historical run's task-macro score, although the historical run had 21 query
hits.  The full-manifest comparison is highly stochastic: the new run improved
five tasks by a total of 2.833333 points, regressed five by the same amount,
and tied twenty.

The c30 task-time sum / mean / median / p90 / max were 168,734.38 / 5,624.48 /
3,830.38 / 12,514.96 / 15,193.43 seconds.  Its 30 direct precommits consumed
22,903.07 task-seconds and again all ended at the 32,768-token length cap; the
30 solver stages consumed 145,784.65 task-seconds.  It finished 27 tasks and
recorded three task errors / six query-error rows.  `abc82100` and `b6f77b65`
reached the configured 14,400-second solver cap; `16b78196` failed test-time
host execution.  The deliberately one-second post-code policy supplied no
second candidate: 42 attempt-1 slots were filled, 8 remained missing, and all
50 attempt-2 slots remained missing.

All 30 task audits and all 50 records normalize protocol-clean, with 30/30
fresh-workspace preflights, clean runtime-tool hash `59e1…001a3`, and no
successful forbidden access.  The trace audit scanned 1,274 unique calls.  Its
one raw "attempted-but-blocked network" flag is a regex false positive: a local
Python assignment `nr,nc=...` was parsed as the `nc` netcat command; there was
no network command, external URL, or connection.  Normalized genuine network,
answer-artifact, and forbidden-path attempts are therefore all zero.  Exact
per-task timing, errors, and audit details are preserved at:

- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T2039Z-gh200b-best44-compat-c30-complete/independent_summary.md`

The latest c8 snapshot at 2026-08-26T21:58:34Z is still non-terminal.  It has
scored 28 tasks / 45 queries for 13.0 top-1 and top-2 task points (19 query
hits), exactly 13.0 points on the same tasks in the historical reference.
Twenty-four tasks are complete, four are task errors, and `abc82100` plus
`b6f77b65` remain in the solver stage.  The new error is `f560132c`: its
fallback worker raised `TypeError: data must be str, not NoneType` while
starting the one-second runtime-recovery path, after the solver had written a
candidate program but before either query could be committed.  The fatal
worker exception omitted task-seconds from the record; raw scratch timestamps
span approximately 8,905 seconds from task materialization to failure.  The
other c8 errors are `4c416de3` (training verification), `446ef5d2` (host
execution timeout), and `7b0280bc` (partial grouped solver `KeyError`).  All 28
scored task records normalize protocol-clean, with zero genuine successful or
blocked forbidden access and the clean runtime-tool hash above.  At this point
c8 has matched, rather than exceeded, the historical score on its completed
subset and has not yet finished the manifest; no terminal throughput or score
comparison should be inferred until its last two tasks resolve.

The exact c8-versus-c30 comparison on those same 28 scored tasks separates
quality from breadth.  c8 has 13.0 points and 11 fully exact tasks, versus
13.333333 points and 10 fully exact tasks for terminal c30; c8 wins four tasks,
c30 wins six, and eighteen tie.  c8's gains are `16b78196` (+1), `221dfab4`
(+1), `247ef758` (+0.5), and `3dc255db` (+1).  c30's are `2d0172a1` (+0.5),
`4c416de3` (+1), `7b0280bc` (+1), `d35bdbdc` (+0.333333), `dd6b8c4b`
(+0.5), and `f560132c` (+0.5).  Of 26 pairs with numeric task-seconds, c8
uses 64,105.17 seconds versus c30's 123,250.49 (ratio 0.52012); the median
per-task ratio is 0.54767, and c8 is faster on 22/26.  This is strong evidence
that c8 improves per-task efficiency and preserves comparable stochastic
quality, but it is not yet a whole-manifest throughput win: two c8 tasks remain
unresolved and its wall clock already exceeds terminal c30.

One of those two tasks then produced a late score gain.  `b6f77b65` finished
training-valid and protocol-clean in 13,737.38 seconds, solving two of its
three queries for 0.666667 task points; its precommit / solver / final-stage
times were 431.61 / 13,304.70 / 1.00 seconds.  At the 2026-08-26T22:48:29Z
snapshot, c8 therefore had 29 tasks / 48 queries, 21 query hits, and
13.666667/30 at both ranks.  This already exceeds the 13.333333 terminal c30
and historical task-macro score, with `abc82100` alone still active.  It is a
material quality result, but terminal wall, error, audit, and throughput
figures were still pending until that last task resolved.

c8 then finished naturally at 21,654.79 wall-seconds (6:00:54.79).
Independent scoring gives 21/50 query hits and 11 fully exact tasks, for
13.666667/30 (45.5556%) at both ranks and no top-2-only lift.  `abc82100`
reached the 14,400-second solver cap and ended training-invalid, leaving the
score unchanged.  The terminal run has five task errors / eight query-error
rows.  Among 28 tasks with retained numeric elapsed time, sum / mean / median /
p90 / max are 92,670.31 / 3,309.65 / 1,915.83 / 6,188.38 / 14,827.76
seconds; fatal fallback-worker exceptions on `446ef5d2` and `f560132c`
discarded their task-seconds.

The quality/throughput tradeoff is now explicit.  c8 beats terminal c30 by
0.333333 task points and one fully exact task, but takes 1.4253x as much wall
time.  Its exact-task / task-point / completed-task throughput is 1.8287 /
2.2720 / 4.9873 per hour, versus c30's 2.3694 / 3.1592 / 7.1082 per hour.
All 30 c8 task audits and all 50 records normalize protocol-clean.  An
independent scan of 1,106 unique tool calls and all 30 scratch workspaces finds
zero genuine blocked or successful forbidden access.  Its one raw network
flag is another regex false positive on the local Python variable assignment
`nc=c+dc`.  Exact timing, error, score, trace counts, and frozen hashes are at:

- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T2305Z-gh200a-best44-compat-c8-complete/independent_summary.md`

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

### Label-free dev15 precommit-cap comparison (both terminal)

The fixed, label-free development panel provides a smaller one-factor test of
whether the 32,768-token precommit cap is useful.  The first arm ran on
GH200B as PID `309719`:

- raw run root: `/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_dev15_pre16k_compat_xhigh_c15_retry_20260826_1601`
- dashboard: `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-dev15-pre16k-compat-xhigh-c15-20260826.json`
- selected panel: `dev`, 15 tasks / 25 queries, concurrency 15
- common settings: `xhigh`, 65,536 context, 32,768 solver output,
  unrestricted precommit reasoning, no precommit repair, 14,400-second solver
  and precommit limits, one-second recovery and final-candidate stages,
  single-view identity routing, no tool-first/feed/reconcile, and isolated
  bubblewrap networking
- tested factor: `--precommit-output-limit 16384`

The exact live-source SHA-256 values are
`858ec74a47813bca157ec4e4fc8f452f990b7e6f892851b6ac49be30b6c45607` for
`run_nvarc_opencode_fallback.py`,
`79c9e43a4de5a0d63b95f488568137c47c0dc29677b5939c87cb12d569c0b354` for the
evaluator, `7adb6cdecc1b71ddf8fe97d4d6c62edc910c3743f3cacb1c1026e2e2273e5bad`
for `arc2_holdout30_label_free_panels_v1.json`,
`5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c` for the
challenges, and
`50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e` for the
all-empty NVARC input.  The earlier non-`retry` root failed before model work
because that host lacked the requested virtual environment; it is an
infrastructure artifact, not score evidence.

At 2026-08-26T22:00:44Z the 16K arm had scored 12/15 tasks and 21/25 queries:
3.5 top-1 and top-2 task points (7 query hits), versus 5.0 points on the same
tasks in the historical long-stage reference.  Eleven records were complete,
`f560132c` was a partial task error with one of two queries correct, and
`16b78196`, `7b3084d4`, and `abc82100` remained in the solver stage.  All 12
scored records were protocol-clean.  Every precommit ended at the 16,384-token
length cap, and all tasks reached the solver within approximately 241 wall
seconds.  Twelve tasks had then made a first solver write at 1,292--3,550
seconds from task materialization (median 2,546 seconds); the three active
tasks still had untouched solver stubs at roughly 3,600 wall-seconds.  Thus
16K clearly reduces precommit-transition latency, but the live score and long
solver-write tail cannot establish a net benefit by themselves.

At 2026-08-26T22:17:31Z the 16K arm had advanced to 14/15 tasks and 23/25
queries.  `7b3084d4` added one exact task after 4,437.19 seconds, bringing the
arm to 4.5 top-1/top-2 task points and three fully exact tasks; `abc82100`
alone remained active.  These rates are still partial-panel rates and will be
recomputed only at terminal.

After c8 finished naturally, GH200A was verified to have no evaluator or
OpenCode child and vLLM reported 0 running / 0 waiting.  The exact frozen
bundle above was synced and reverified, including `opencode_arc_runner.py`
SHA-256 `ea8c2ce2e0eca73f911319f0b0da5bdfe15947f33668f2fcc70a30668f7a4f95`
and runtime-tool SHA-256
`59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3`;
all four Python files passed `py_compile`.  The matched 32K arm ran as:

- host/PID: `ubuntu@192.222.50.245`, `3136523`
- run root: `/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_dev15_pre32k_compat_xhigh_c15_20260826_1808`
- dashboard: `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-dev15-pre32k-compat-xhigh-c15-20260826.json`
- dashboard service: `arc-gh200a-dev15-pre32k-dashboard-20260826.service`
- tested factor: `--precommit-output-limit 32768`

The two dashboards select byte-identical ordered task IDs, and their complete
protocol settings dictionaries are equal after deleting only
`precommit_output_limit` (32,768 versus 16,384).  The new arm began with all 15
tasks in precommit, 15 vLLM requests running, 0 waiting, and unchanged 160
cumulative preemptions.  Its dashboard uses the 16K records as the matched
reference.  Apply the conservative stop gate only after at least eight matched
task completions; until then this section is chronology, not a production
recommendation.

The 32K arm's first stage transition is now complete.  All 15 tasks entered
the solver stage by dashboard wall 618 seconds.  Direct scratch timestamps
relative to run initialization put the individual transitions at 407.90--
475.13 seconds (median 451.03), versus approximately 185.18--235.66 seconds
for the first 14 unambiguous 16K transitions.  The 32K arm's first non-fixture
code write was a 502-byte `analyze.py` for `16b78196` at +600.10 seconds; no
task had yet committed a changed `solver.py` or completed.  This establishes
the expected transition-latency cost of the larger cap, but not whether the
extra precommit reasoning improves candidate quality.

The first 32K completion is favorable.  `62593bfd` committed its final
`solver.py` at +1,228.20 seconds and finished protocol-clean and
training-valid in 1,234.17 seconds.  It solved both queries for 1.0 top-1 and
top-2 task points, while the matched 16K arm scored 0 on this task.  This is
only one matched task and therefore far below the eight-task stop-gate sample;
it is useful evidence of possible quality lift, not a cap recommendation.

Two more early 32K completions continued that direction: `16de56c4` scored
0.5 in 1,393.74 seconds and `409aa875` scored 1.0 in 1,459.17 seconds.  At
three matched tasks / five queries the 32K arm therefore has 2.5 task points
against 0.5 for 16K, with all three training-valid and protocol-clean.  The
ratio is 5.0, but historical ease is only 0.556 and the sample remains below
the preregistered eight-task gate.

The formal eight-task gate then favored 32K decisively.  On the same completed
tasks (`16de56c4`, `247ef758`, `36a08778`, `3dc255db`, `409aa875`,
`4a21e3da`, `62593bfd`, and `d35bdbdc`), 32K scored 4.333333 top-1/top-2
points versus 2.0 for 16K, a 2.166667 ratio.  The matched historical-ease
ratio is 0.833333, so every evidence condition is eligible and the stop alert
is false.  32K wins three tasks, loses none, and ties five.  It also used
15,314.34 saved task-seconds versus 17,983.74 for 16K on this cohort (ratio
0.85157); the median per-task time ratio is 0.77175, and 32K is faster on six
of eight.  The longer precommit is therefore already repaid on this matched
subset by better/faster solver outcomes, although both arms must still finish
before a cap is promoted to confirmation.

At 14/15 scored tasks, the 32K arm had 5.833333 top-1/top-2 points versus the
terminal 16K arm's 4.5.  `abc82100` had ended as the sole task error and
`4c416de3` was the only live job.  A predeclared 90-minute no-write throughput
gate did not fire: `4c416de3` changed its exact 212-byte solver stub to a
4,718-byte implementation at approximately 85:44 of solver-stage elapsed,
before the gate.  The process was therefore left eligible to use its configured
14,400-second stage limit.  This is important provenance: the retained job is
slow but made genuine executable progress, rather than merely occupying a
request slot with an untouched stub.

The 32K arm then finished naturally at 6,782.79 wall-seconds (1:53:02.79).
`4c416de3` finished training-valid and exactly correct after 6,782.72 task
seconds, so independent scoring gives 6.833333/15 (45.5556%) at both ranks,
11/25 query hits, five fully exact tasks, and no top-2-only lift.  The sole
task-level failure is the two-query `abc82100`; it accounts for the two query
error rows.  De-duplicated task-stage totals are 6,704.02 seconds of
precommit, 39,340.19 seconds of solver work, one second of runtime recovery,
one second of final two-guess work, and 15 seconds of second-candidate work.
The independent forbidden-access audit is clean across 25 records, 15
workspaces, and 453 unique tool calls, with zero blocked or successful
forbidden access and the clean runtime-tool hash `59e1…001a3`.

There is a separate prompt-compliance caveat.  Two of 15 tasks ran their own
generated solver on the label-free test input during the solver turn:
`4c416de3` has three recorded `solver_output_inspection_attempts` and
`7b3084d4` has two; the other 13 tasks have zero.  Both flagged tasks scored
one exact point.  The calls exposed no labels, gold outputs, host paths, prior
artifacts, or network, so this remains label-safe evidence, but those two
points are not strict no-test-execution prompt evidence.

The completed matched comparison favors 32K on this panel: 6.833333 versus
4.5 points and 6,782.79 versus 10,896.05 wall-seconds (0.6225x).  32K wins
four tasks (`409aa875`, `4c416de3`, `62593bfd`, `d35bdbdc`), loses one
(`9385bd28`), and ties ten.  Saved task-seconds are 46,064.07 versus
49,592.85, with a median per-task 32K/16K ratio of 0.89749.  This is strong
development-panel evidence, but host/order/stochastic effects remain; the
mirrored confirm15 rolling arms below are the preregistered confirmation.

- terminal 32K archive: `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T0100Z-gh200a-dev15-pre32k-complete`
- archived 32K records SHA-256: `f6d8d1f4796742f74ee08eb39be6906ebfade3abc527ab77e47f73914fb0c145`
- independent 32K terminal summary: `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T0100Z-gh200a-dev15-pre32k-complete/independent_summary.md`

The 16K arm then finished naturally at 10,896.05 wall-seconds (3:01:36.05),
with all 15 tasks / 25 queries present.  Independent scoring from the archived
submission gives exactly 4.5/15 (30.00%) at both top-1 and top-2, eight query
hits, three fully exact tasks, and no top-2-only lift.  `abc82100` consumed
10,895.98 task-seconds and ultimately scored zero; `f560132c` remained the
sole task-level partial failure and contributed 0.5 points from its other
query.  De-duplicated stage time over one record per task is 3,100.55 seconds
of precommit, 46,471.33 seconds of solver work, one second of runtime recovery,
15 seconds of second-candidate attempts, and two seconds of final two-guess
attempts.  The independent sandbox audit is clean across 15 workspaces and
527 unique tool calls: zero successful forbidden access and zero workspace
issues.  One `abc82100` command was classified as an external-network attempt,
but it contained no external host and was blocked by the sandbox; it is an
attempted-but-blocked event, not successful access.

`abc82100` is also the only 16K task with a recorded
`solver_output_inspection_attempt`; it ran the generated solver on label-free
test inputs but scored zero.  Therefore both the label-safe official score and
the stricter no-test-execution lower bound remain 4.5/15 at both ranks.

- terminal archive: `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T0002Z-gh200b-dev15-pre16k-complete`
- archived records SHA-256: `cbcb7d232a01a2c1ce50b0b5de1b1a98509db24e70db49fbc8558828e318c784`
- independent terminal summary: `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T0002Z-gh200b-dev15-pre16k-complete/independent_summary.md`

After terminal validation, GH200B was verified evaluator- and
orchestrator-idle with vLLM at 0 running / 0 waiting.  A rolling confirm15
queue then launched without restarting vLLM: all 15 precommit-24K jobs run
first, and each completed slot backfills a precommit-32K job.  The first
attempt failed closed in 2.02 seconds before any model request because the
runner correctly rejects simultaneous `--task-panel` and orchestrator-managed
`--allowed-task-ids`; its `_0006` root is retained as an infrastructure
artifact, not score evidence.  The corrected mirrored A/B plans remove only
the mutually exclusive panel flags while preserving the same frozen ordered
confirm task IDs in the plan; the orchestrator injects one explicit allowed
task per isolated whole-task job.

- live B orchestrator PID/root: `472496`, `/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_confirm15_rolling_mirrorB_c15_20260827_0010`
- B plan file/canonical SHA-256: `28ff40dfe84947567ad4980943ea17ec3a1144d934931382a1320335839d1355` / `316fdc6762c4aef6b202fc9d8530638f21283a774016c91d2a24269112c307ec`
- precommit-24K / precommit-32K settings SHA-256: `f08fe98419d468f1fddb8a8b65a4c9a4bd9e764916cd1f9f521df31f39356fbf` / `60e302e1420c71b15307d505d0b8e58ba3357c53de60c3e0867c9e113297ed7b`
- empty-NVARC SHA-256: `50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e`
- live dashboards: `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-rolling-confirm15-pre24k-c15-20260827.html` and `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200b-rolling-confirm15-pre32k-c15-20260827.html`

At launch verification, the corrected queue had 15 active precommit-24K
children, zero failed jobs, and vLLM reported 15 running / 0 waiting requests.
The precommit-32K dashboard is a queued view until its first backfilled job;
do not interpret its initial `precommit` phase count as 15 admitted requests.
All 15 first-arm tasks had entered code by dashboard wall 372 seconds.  The
earliest changed `solver.py` was `581f7754` at +946.185 seconds.  The first
completed job was instead `dd6b8c4b`: 2/2 exact queries, 1.0 top-1/top-2 task
point, and 1,113.248 task-seconds.  The orchestrator immediately backfilled
one precommit-32K job, producing the intended 14/1 active-arm split while
holding vLLM at 15 running / 0 waiting and retaining zero job failures.  This
is direct proof of rolling admission; the queued-arm dashboard's phase count
still treats unadmitted selected IDs as precommit, so active-arm counts must
come from `orchestrator.state.json` until records are present.

GH200A entered the mirrored queue immediately after the 32K dev15 arm
terminaled and was archived.  No evaluator, orchestrator, or OpenCode child
overlapped the new launch; the frozen runner, orchestrator, challenges,
all-empty NVARC input, and plan hashes matched and Python compilation passed.
The queue preserves vLLM and reverses the order: all 15 precommit-32K jobs are
admitted first, then precommit-24K jobs backfill freed slots.

- live A orchestrator PID/root: `3220370`, `/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_confirm15_rolling_mirrorA_c15_20260827_0101`
- A plan file SHA-256: `9d225c083fa8ab0ddb277a8bae1f6968fa75c13434d0709b191435f77c68e8d4`
- A first-arm / second-arm settings SHA-256: `60e302e1420c71b15307d505d0b8e58ba3357c53de60c3e0867c9e113297ed7b` / `f08fe98419d468f1fddb8a8b65a4c9a4bd9e764916cd1f9f521df31f39356fbf`
- empty-NVARC SHA-256: `50c6b3cf98a97d38ac5a826f0b01bd2eef9038af386975bac426f13071f5fb7e`
- live dashboards: `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-rolling-confirm15-pre32k-c15-20260827.html` and `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200a-rolling-confirm15-pre24k-c15-20260827.html`

At launch verification A had 15 running 32K jobs, 15 pending 24K jobs, zero
orchestrator failures, and vLLM reported 15 running / 0 waiting with 160
cumulative preemptions.  Both A dashboards are managed by persistent user
services.  As on B, the not-yet-admitted second-arm dashboard is only a queued
view; authoritative admission comes from the orchestrator state.

At the 2026-08-27T02:00Z rolling snapshot, B's 24K arm had twelve completed
tasks / 18 queries and 5.5 label-safe official points at both ranks.  Three
exact tasks used one label-free solver-output inspection each: `332f06d7`,
`446ef5d2`, and `7666fa5d`.  Excluding their three points gives a strict
no-test-execution lower bound of 2.5 points; the other nine completions have
zero such attempts.  `2d0172a1` is the sole task error: after 4,733.40
seconds, one of two host executions raised `IndexError: list index out of
range`; its recovery/final paths produced no candidate.  The newest
completion, `7b0280bc`, was a clean miss in 6,680.52 task-seconds.  The
twelve-task official score remains safely above the formal matched-reference
stop threshold; it is not evidence to stop the arm.

B's 32K arm then reached ten completed tasks / fifteen queries, 3.5 official
and strict points, and zero errors or solver-output inspections.  Its new
`88bcf3b4` completion was exact in 3,211.36 task-seconds; `9bbf930d` was a
clean miss in 2,137.57 seconds.  B24 subsequently completed `88bcf3b4` as a
clean miss in 7,411.38 seconds.  The first seven tasks complete in both B arms
plus `7b0280bc`, `88bcf3b4`, and `9bbf930d` make the ten-task matched set:
`221dfab4`, `332f06d7`, `446ef5d2`, `53fb4810`, `581f7754`, `7666fa5d`,
`78332cb0`, `7b0280bc`, `88bcf3b4`, and `9bbf930d`.  On that exact same-host
subset, the arms tie 3.5--3.5 officially, with two task wins each and six
ties, while 24K trails 0.5--3.5 under the strict
no-test-execution rule because all three inspection-flagged 24K successes are
in the matched set.  Their task-time sums are 36,969.29 seconds for 24K and
28,591.60 seconds for 32K (`32K=0.7734x`).  The
preregistered eight-task evidence gate is now eligible but safely false:
treating 24K as the matched reference, the 32K official ratio is 1.0, not
below 0.5.  At this milestone 32K has the stronger strict score and lower
matched compute without sacrificing official points, but the reversed-arm
queue must still finish before selecting a cap.

A's 32K arm then reached ten completions / fifteen queries, 6.0 official and
strict points, no errors, and no solver-output inspections.  The task points
through its first eight completions were
`221dfab4=1`, `446ef5d2=1`, `53fb4810=0`, `581f7754=0.5`,
`78332cb0=0`, `7b0280bc=1`, `8f215267=1`, and `9bbf930d=0`.
It then added `2d0172a1=0.5` in 3,831.48 seconds and `7666fa5d=1` in
4,089.10 seconds.
Its first 24K backfill, `221dfab4`, was a clean miss in 1,320.21 seconds,
versus an exact 32K result in 1,107.54 seconds.  Its second 24K completion,
`78332cb0`, was also a clean miss in 1,748.50 seconds, while A32 missed it in
2,063.61 seconds.  Thus the two-task same-host A subset is 0--1 officially
and strictly, with 3,068.71 versus 3,171.15 summed task-seconds; it is far too
small for a gate or cap decision.  On the five tasks also
complete in B32 at the earlier snapshot, A32 led 2.5--1.5.  The overlap later
grew to eight tasks (`221dfab4`, `446ef5d2`, `53fb4810`, `581f7754`,
`7666fa5d`, `78332cb0`, `7b0280bc`, and `9bbf930d`): A32 led 4.5--2.5 with
task-time sums 20,357.57 versus 21,245.66 seconds.  This cross-host
difference, plus `53fb4810` flipping in the other direction, confirms
substantial stochastic/host/order variability; it is not a cap comparison.
All flagged calls stayed inside the isolated
label-free workspace; this distinction is prompt compliance, not evidence of
label or forbidden-path access.

At the 2026-08-27 02:45 UTC material snapshot, neither mirrored queue nor any
of its four arms was terminal.  A32 was 11/15 tasks and 17/25 queries at 6.0
official=strict points; its eleventh result was a clean `88bcf3b4` miss in
5,112.58 seconds.  A24 was 4/15 and 6/25 at 2.0 official=strict after clean
exact results on `332f06d7` (3,042.95 s) and `53fb4810` (3,166.28 s).
Its three-task same-host overlap with A32 (`221dfab4,53fb4810,78332cb0`)
tied 1.0--1.0 officially and strictly, with one task win each and one tie;
task-time sums were 6,234.99 versus 5,801.79 seconds.

B24 was 13/15 and 20/25 at 5.5 official / 2.5 strict points, with its one
two-query error task and three inspection-flagged successes unchanged.  B32
was 12/15 and 18/25 at 5.0 official=strict after clean gains from `8f215267`
(+1 in 5,606.06 s) and `dd6b8c4b` (+0.5 in 4,289.69 s).  Across the 12
same-host completed tasks, 24K led 5.5--5.0 officially but trailed 2.5--5.0
strictly; 24K won three tasks, 32K won two, and seven tied.  Their matched
task-time sums were 39,321.79 and 38,487.35 seconds.  The official cap choice
therefore remains genuinely unresolved, and the preregistered selection plus
full30 launch gate stays closed until all four arms are terminal and audited.

At the 2026-08-27 04:24 UTC material update, B24 was the first mirrored arm
to terminate naturally.  Independent rescoring of all 15 tasks / 25 queries
gives 5.5/15 at both official ranks (8/25 query hits) and 2.5/15 at both
strict no-test-execution ranks (4/25 hits).  The strict diagnostic removes
the three exact inspection-flagged tasks `332f06d7`, `446ef5d2`, and
`7666fa5d`, which account for 3.0 official points.  Seven query records on
three tasks are errors: `2d0172a1` (2), `b6f77b65` (3), and `e12f9a14`
(2).  Aggregate wall is 14,727.491 seconds; high-precision orchestrator job
time sums to 73,499.874 seconds with a 3,609.536-second median.  The sandbox
audit is clean over 534 unique calls: no forbidden attempt, blocked access,
successful forbidden access, or workspace issue.  The complete archive is
`/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T0413Z-gh200b-rolling-confirm15-pre24k-complete`;
its 484-entry `SHA256SUMS` hashes to
`5740c2b6d982b1437b4e723be0c6badc039c0a4d15cb019abfcafe9b801a9ea2`.

B32 then completed `2d0172a1` as a clean miss in 14,122.53 seconds, reaching
13/15 tasks / 20/25 queries and 5.0/15 at both official and strict ranks;
two tasks remain.  The B queue is 28 complete / 2 active / 0 failed.  A
remains 26 complete / 4 active / 0 failed across both arms: A32 is 14/15 at
7.333333/15 official=strict, while A24 is 12/15 at 6.5/15 with two query
errors and no inspection points.  No cap-selection claim is made before all
four arms terminate.

A second full30 concurrency arm is now frozen and safely armed on B, without
touching its rolling workers or vLLM.  Its pre32K c12 plan differs from the
c8 pre32K plan only at top-level `target_concurrency` (12 versus 8); the 30
task IDs, 50 queries, argv, and settings SHA-256 `9a6feb90…bf45` are
identical.  Plan file/canonical SHA-256 are `8748fe72…6b15` /
`04703c80…94b5b`; dashboard-settings SHA-256 is `2f7d63f3…faa08`.
`arc-gh200b-overnight-full30-c12-32first-20260827.service` is waiting on the
exact rolling PID/starttime, with c12 pre32K pending first and the frozen c8
pre24K arm second.  The stopped predecessor was only a waiting supervisor;
no evaluator or model server was signaled.  Exact procedure, hashes, and
race-abort gates are in
`docs/experiments/full30_c12_pre32k_one_factor_contract_20260827.md`.

A32 subsequently terminated naturally with all 15 tasks / 25 queries and no
runner or query error.  Independent official top-1/top-2 scoring is
7.3333333333/15 at both ranks (12/25 query hits), with no top-2-only lift.
Wall is 12,927.056 seconds; high-precision task time sums to 69,718.675
seconds and has a 3,229.683-second median.  `332f06d7` made one prohibited
execution of its own solver on the label-free test input but scored zero, so
the strict no-test-execution score and hits remain numerically identical to
official.  No other task inspected solver output.

The complete archive is
`/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T0439Z-gh200a-rolling-confirm15-pre32k-complete`.
Its audit covers 25 records, 15/15 workspaces, and 513 unique calls with zero
successful forbidden access.  The scanner's five attempted-but-blocked
network flags on `446ef5d2` are independently adjudicated false positives:
all are local Python heredocs, and the regular expression mistakes a
line-initial variable `nc = Counter(...)` for the netcat command.  There are
zero genuine network attempts.  The 459-entry `SHA256SUMS` hashes to
`a04aa459a6ab88da1199611f137f11b58338f79a7f0a006dcae5221672858a60`
and verifies cleanly.  A's rolling queue remains active only for the two A24
tasks, so its c8 full30 supervisor correctly remains pending.

Dashboard commit `7203c24` fixes the corresponding presentation ambiguity:
an unadmitted arm now renders as `Queued` / `Waiting for preceding
experiment` in both its page and the central index instead of looking like a
stopped or active zero-result run.  Nineteen focused tests, Ruff, and
`py_compile` passed.  Only the 11 read-only dashboard collectors were
restarted; evaluators and vLLMs were untouched.  The waiting B c12 dashboard
now correctly reports 30 queued tasks, 0/50 completed queries,
`active=false`, and `final=false`, while still showing the live B server's
request metrics.  This is a dashboard-state correction, not evaluator or
score evidence.

B32 subsequently terminated naturally, completing the B rolling queue at
30/30 jobs with no orchestrator failure.  Independent scoring of all 15 tasks
/ 25 queries gives **5.0/15** at both official ranks and **5.0/15** at both
strict no-test-execution ranks (7/25 query hits at either rank).  There is no
top-2-only lift and no solver-output-inspection attempt.  All three query
errors belong to zero-point `b6f77b65`; the other 22 records have no error.
Wall is 18,781.115 seconds, high-precision task time sums to 79,397.117
seconds, and the median task time is 3,718.966 seconds.

The terminal B32 archive is
`/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T0540Z-gh200b-rolling-confirm15-pre32k-complete`.
Its audit is clean across 25 records, 15/15 workspaces, and 787 unique model
tool calls, with zero successful forbidden access.  Three scanner flags on
`332f06d7` are false-positive network classifications of a local Python
neighbor-column variable named `nc`; review found no external host, network
command, forbidden path, or successful access.  The 465-entry `SHA256SUMS`
hashes to `a9937a7f42a70f7a6ef60039e4cf0aa9720ef9df01715a6dd71ffd906a55489b`
and verifies cleanly; archived records SHA-256 is
`6ddf067e97d0f8fd752e865533fea9e16f5a6fb2226c441249e54b12066e65c0`.

The terminal same-host B comparison therefore favors 24K narrowly under the
predeclared official-first rule: 5.5 versus 5.0 points, with three 24K task
wins, two 32K task wins, and ten ties.  Summed task time is also lower at
73,499.874 versus 79,397.117 seconds (`32K/24K=1.08023`).  This conclusion
must retain its compliance caveat: the entire 0.5 official advantage depends
on three inspection-flagged 24K successes, while the strict score reverses
decisively to 2.5 versus 5.0 in favor of 32K.  The mirrored cap decision stays
open until A24 terminates and the two-host official/strict evidence is
combined.

A24 subsequently terminated naturally with all 15 tasks / 25 queries and no
orchestrator failure.  Independent scoring gives **7.5/15** at both official
ranks (10/25 query hits) and **6.5/15** at both strict no-test-execution ranks
(8/25 hits), with no top-2-only lift.  `88bcf3b4` contributes one exact
official point from both queries, but its trace contains two executions of the
generated solver on label-free test inputs followed by output-structure/color
inspection; it is the only inspection-flagged A24 task and is excluded from
strict scoring.  `446ef5d2` has two query errors and `b6f77b65` has three; both
score zero.  Wall is 18,887.321 seconds and high-precision task time sums to
81,896.867 seconds, with a 3,711.892-second median.

The complete A24 archive is
`/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260827T0636Z-gh200a-rolling-confirm15-pre24k-complete`.
Its audit is clean across 25 records, 15/15 workspaces, and 779 unique model
tool calls.  Two `446ef5d2` attempts to read
`/home/david54/workspace{,/README.md}` were structurally outside the isolated
sandbox and failed; there are zero successful forbidden accesses, external
network attempts, stale/symlink/label issues, or failed workspace preflights.
The 479-entry `SHA256SUMS` hashes to
`63c3e835342a938a9603550d4ad0ab80ef017dffe442251afcd900916dea7c20`
and verifies cleanly; records/audit/summary SHA-256 values are
`0ab00fbd…ba05`, `24a5b63f…059e`, and `58bd16ca…4b39`.

All four mirrored arms are therefore terminal and independently scored.  The
frozen official-first selection rule chooses **24K** by 13.0/30 versus
12.333333/30 combined task-macro points (+0.666667), despite 18 versus 19 raw
query hits.  The compliance diagnostic points the other way: strict
no-test-execution is 9.0/30 for 24K versus 12.333333/30 for 32K.  Summed task
time also favors 32K: 155,396.741 seconds for 24K versus 149,115.792 seconds
for 32K (`24K/32K=1.04212`).  Same-host task outcomes are noisy rather than a
uniform cap effect: on A, 24K wins three tasks, 32K wins four, and eight tie;
on B, 24K wins three, 32K wins two, and ten tie.  Production scheduling follows
the preregistered official score and therefore keeps 24K as the selected
second full30 arm, while reporting the strict/time evidence separately.  The
already running pre32K c8/c12 full30 experiments provide the next whole-panel
quality/throughput evidence; neither retroactively changes this frozen cap
selection.

The pre-armed B c12/pre32K full30 arm then started automatically only after
the exact rolling PID exited and the host passed the supervisor's stable-idle
gate.  Its root is
`/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_full30_pre32k_compat_xhigh_c12_20260827`,
with orchestrator PID `1081145` under supervisor PID `922807`.  Launch
validation found 12 distinct active whole-task children, 18 pending, zero
completed/failed, peak and target concurrency 12, settings SHA-256
`9a6feb90…bf45`, plan file SHA-256 `8748fe72…6b15`, and canonical plan SHA-256
`04703c80…94b5b`.  The exact first 12 challenge-order tasks are `16b78196`,
`16de56c4`, `221dfab4`, `247ef758`, `2d0172a1`, `332f06d7`, `36a08778`,
`3dc255db`, `409aa875`, `446ef5d2`, `4a21e3da`, and `4c416de3`.  vLLM reported
12 running / 0 waiting requests and retained 224 cumulative preemptions; no
old c8 evaluator or rolling child overlapped the handoff.

The first c12 dashboard refresh incorrectly left all 30 tasks in `queued`
even though the orchestrator had admitted 12.  This was a collector-only
binding defect: the service watched a nonexistent synthetic
`dashboard_scratch`, while whole-task jobs store workspaces at
`<arm>/<task>/scratch/scratch_<task>`.  Dashboard commit `6645b46` makes the
watcher discover that
orchestrated layout locally and remotely; 20 focused tests, Ruff, and
`py_compile` pass.  Only the B c12 collector was restarted, rebound to the
real arm root; evaluator and vLLM PIDs were untouched.  The live dashboard
then showed the correct 12 precommit / 18 queued split and subsequently seven
code / five precommit / 18 queued as solver writes began.  All twelve first
jobs had entered code by wall 670 seconds.  `221dfab4` made the first actual
solver write at +1,168.292 seconds and completed cleanly in 1,184.331 seconds
with both queries exact at top-1 and top-2.  The orchestrator immediately
backfilled a thirteenth task, retaining 12 active / 17 pending / zero failed;
the formal matched stop gate is ineligible with only one scored task.  The
same task was also exact in the terminal c8 reference but took 1,739.09
seconds there, so this first matched c12/c8 time ratio is 0.6810; one task is
far too little for a concurrency conclusion.

The second c12 completion, `247ef758`, was also cleanly exact on both queries
in 1,462.671 seconds.  Cumulative c12 is 2.0/2 official=strict points and 4/4
query hits with zero failure.  The same two tasks are 2.0/2 in c8; summed task
time is 2,647.002 versus 2,699.20 seconds (`c12/c8=0.98066`).  The apparent
time advantage has nearly vanished after only two matched tasks, reinforcing
that neither score nor throughput should be selected this early.

`446ef5d2` was the third c12 completion in 1,716.977 seconds, with one of two
queries exact for 0.5 official=strict point.  Its audit is protocol-clean, but
the task phase is `error`: test 0 raises `RuntimeError: no tiling solution
found`, and that task-level failure is repeated on both query records.  The
fourth result, `3dc255db`, likewise returned runner rc0 but is a zero-point
task error (`IndexError: list assignment index out of range`) after 1,875.191
seconds.  Cumulative c12 is therefore 2.5/4 points versus 3.0/4 in c8, for a
0.8333 score ratio and three error-bearing records.  The formal gate remains
ineligible before eight matched completions.

The c12 arm then reached the formal gate without triggering a stop.  Its
eighth completion was clean `36a08778=0.5` in 2,765.575 seconds, producing
4.0 actual versus 4.5 c8 reference points over the first eight tasks.  Both
top-1 and top-2 ratios are 0.8889; the historical-ease and reference-point
requirements are satisfied, but neither ratio is below 0.5.  The ninth result,
`16de56c4`, was a clean miss in 2,929.934 seconds versus one c8 point; current
c12/reference is 4.0/5.5, ratio 0.7273, with historical-ease 1.3415.  Thus the
agreed `clearly_below_expectations` gate remains false and the natural c12 run
should continue.

At the next material snapshot c12 had 13 terminal tasks / 21 recorded queries,
5.0 official=strict points, four error-bearing query records, 12 active jobs,
and zero orchestrator failures.  The dashboard's authoritative matched
expectation now gives 5.0 actual versus 8.0 c8 reference points over the same
13 task IDs, a 0.625 ratio at both ranks with historical ease 1.3508.  This is
above the strict `<0.5` stop boundary, so the evidence still supports natural
continuation.  vLLM remained at 12 running / 0 waiting with 224 cumulative
preemptions.

### Full30 launch provenance and active one-factor runs

Before the mirrored decision, the underlying 32K contract was frozen for
either GH200.  Both hosts matched the same hashes: checkpoint-fixed fallback runner
`1a63400c…31ab1`, evaluator
`79c9e43a…0b354`, OpenCode runner `ea8c2ce2…a4f95`, read-only runtime helper
`59e1a4d3…001a3`, parser `95ffd37d…e3f0`, and label-free challenges
`5407b5ac…da2c`.  The current all-empty NVARC input is byte-identical on both
hosts at `50c6b3cf…fb7e`; it covers exactly 30 tasks / 50 queries and every
attempt is the `[[0]]` placeholder that the runner classifies as empty, so
the saved slot contract is 50 both-empty rows and no retained candidate.

Both cap candidates are now frozen as directly executable c8 orchestrator
plans.  They contain the same 30 challenge-order task IDs, and their 50-item
runtime argv arrays differ only at `--precommit-output-limit` (24,576 versus
32,768).  Global concurrency is 8; the orchestrator supplies each isolated
whole-task child its managed task ID, `--concurrency 1`, output, records, and
scratch paths.  Neither frozen argv contains a panel or managed flag.
Common settings are `xhigh`, 65,536 context, 32,768 solver output,
unrestricted precommit reasoning, no precommit format repair, 14,400-second
precommit and solver limits, one-second recovery and final-candidate stages,
8,192 direct output, 12,288 direct-candidate output, 2,048 final reasoning,
`airv-mode=single`, no tool-first, no precommit feed, no reconcile flags,
bubblewrap sandboxing, and isolated networking.

- 24K plan file / canonical / settings SHA-256: `472b8f0a…01c7c` / `ab99e480…b0158` / `622a7e6b…bf8a`
- 32K plan file / canonical / settings SHA-256: `cc53d947…2c21` / `f99770a3…adf9` / `9a6feb90…bf45`
- full preflight/launch/dashboard/stop contract: `docs/experiments/full30_c8_launch_preflight_stop_contract_20260827.md`

The dashboard contract is also determined: all 30 task IDs in challenge
order; records/submission/PID/scratch paths bound to one unique run root; a
32K/c8 settings card; and the completed c8 dashboard
`grouped-gh200a-best44-compat-xhigh-ctx65-out32-fullc30-c8-20260826.json`
as the matched expectation reference.  The conservative gate remains: only
after at least eight matched completions, reference points of at least 2.0,
and historical ease at least 0.8, recommend a scoped evaluator stop if both
official top-1 and top-2 ratios are strictly below 0.5.  In parallel, report a
strict no-test-execution lower bound by removing points from any task with a
recorded solver-output inspection; that diagnostic does not rewrite the
label-safe official score.

The two plans and dashboard settings were tracked and diff-clean, with unique
cap-specific roots and dashboard names.  After each rolling queue naturally
terminated, its waiting supervisor enforced the exact PID/start-time and
stable-idle gates, rechecked hashes/no-overlap, preserved vLLM, and admitted
the frozen first arm.  GH200B launched the c12/pre32K one-factor arm described
above.  GH200A launched c8/pre32K at
`/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_full30_pre32k_compat_xhigh_c8_20260827`
under orchestrator PID `3848176`: exactly eight distinct first tasks were
admitted, 22 remained pending, zero jobs failed, plan file/canonical SHA-256
were `cc53d947…2c21` / `f99770a3…adf9`, and vLLM reported 8 running / 0 waiting
with 160 retained preemptions.  Its live dashboard then advanced from eight
precommit tasks to eight code tasks.

The A c8 collector initially displayed all 30 tasks as queued for the same
binding reason fixed on B: it watched the arm's unused `dashboard_scratch`
instead of the orchestrator's per-task directories.  Only that read-only
collector was rebound to the real arm root; evaluator, supervisor, workers,
and vLLM were untouched.  The live dashboard now resolves eight active phases
and 22 queued tasks.  Both hosts retain the frozen selected 24K/c8 plan as the
second supervisor arm.  It must not start until its host's current pre32K
full30 arm terminates and the supervisor again passes the no-overlap/idle
checks.

The overnight sequential supervisor was hardened in commit `ba3887f`.  The
deployed `scripts/run_opencode_plans_sequentially.py` SHA-256 is
`6db83f7e19ab1834d8a28185839add733c71f4bcb6462eafed3af7afa531087b`.
On restart it now loads and validates the identical prior plan/state, preserves
and skips completed arms, resumes only unfinished/failed work, and fails closed
if plan identity changes.  Three focused tests plus Ruff and `py_compile`
passed.  The updated script was synchronized to both GH200 hosts and only the
waiting supervisor services were restarted; the live A/B rolling orchestrator
PIDs were unchanged, each supervisor recorded `restart_count=1`, their pending
order remains 32K then 24K, and both vLLM servers remained healthy.  This is
handoff resilience, not a new solver result.

### Bounded post-selection missing-candidate repair (prepared, not launched)

A fail-closed repair pass is now frozen for the selected full30 result, but it
must not run until that full30 c8 arm itself is terminal and audited.  The
label-free selector admits only whole tasks with a terminal primary error or a
missing/invalid attempt 1; it excludes attempt-2-only holes, orders errors
first and then by visible SJF cost, and caps the pass at six tasks.  The repair
inherits the selected 24K/32K protocol but changes the global concurrency to
6, precommit/solver limits to 900/4,500 seconds, and recovery/final-direct
limits to one second.  Every valid primary slot is fingerprinted and immutable.
The finalizer fills only empty slots, rejects placeholders/input copies/
duplicates, rejects any repair that inspected solver output on test inputs or
failed the sandbox audit, and rewrites merged records to the exact fail-closed
combined submission before dashboard scoring.

The frozen artifacts are:

- generator `scripts/prepare_opencode_missing_candidate_repair.py`, SHA-256
  `8fd98a0b46ae5ae90fcd14da18dcf906117350f11c5310b46016b0f53e6e4bba`;
- policy `docs/experiments/post_selection_missing_candidate_repair_policy_20260827.json`,
  file/canonical SHA-256 `52255b1e…9838c` / `d4871010…df7c6`;
- launch/merge contract
  `docs/experiments/post_selection_missing_candidate_repair_contract_20260827.md`;
- focused tests `src/tests/test_prepare_opencode_missing_candidate_repair.py`,
  SHA-256 `b097c869251d81437a8a33b949773d79e1921321df74d3ee61789e20994ed796`.

The focused and dependent suite is 26/26 passing, with Ruff and `py_compile`
clean.  A terminal c8 dry-run generated and revalidated a concrete six-task /
11-query c6 plan plus all host-dashboard scratch links.  Its selected IDs and
plan hashes are illustrative only: the production plan is generated atomically
from the selected terminal full30 paths, hashes, errors, and hole set, then
validated before launch.

Retrospectively, this exact capped selector and time policy turns the completed
c8 primary's 13.6666667/30 into a 16.0/30 union with the independent c30 run:
`4c416de3` and `7b0280bc` add one point each, while `d35bdbdc` adds one-third,
for +2.3333333 points (+7.7778 percentage points) and three query hits.  Six
observed-or-capped requests total 28,472.97 seconds, implying about a 90-minute
c6 wall bound.  Because this is a post-hoc cross-concurrency/seed replay,
production expectation is preregistered at +2.0 points with +2.3333333 as a
stretch, not a guarantee.  This bounded repair is the next score-improving
change after the selected full30, not a reason to alter any live rolling arm.

The separate Flash-Next smoke contract is frozen at
`docs/experiments/qwen38_flash_next_gh200_smoke_20260827.md`.  It is deliberately
not admitted while either rolling30 queue owns a GH200.  That condition is now
satisfied on GH200A: both of its sequential full30 arms are terminal, no
evaluator or OpenCode worker remains, and the preserved 27B vLLM container is
idle.  GH200B remains occupied by the tail of its c8/pre24K arm and is untouched.
The Flash execution is therefore admitted only on A as a reversible screen.
Its exact `UD-Q2_K_XL` shards are staged under a unique model root, and Unsloth
llama.cpp release `b10639-mix-f6f92fe` / source commit `2a36554f...` was built
locally for ARM64, CUDA 12.8, and SM90.  The existing 27B container is retained
until all model hashes and the native binary pass; it will then be stopped, not
deleted, and can be restored from its captured command.  Flash must pass the
isolated port-8001 health, API, 1,024-token, and tool-use gates before the
four-task c1 smoke is allowed to start.

### Terminal full30 results and production choice

The production-scale experiments materially revise the earlier cap-selection
signal.  The strongest result is GH200A c8/pre32K: 30/30 tasks and 50/50
queries in 15,101.359 seconds (4.195 hours), official top-1=top-2
15.1666667/30 (50.56%), 24 query hits, and 13 fully exact tasks.  Its strict
no-test-execution lower bound is 13.1666667/30; two official points came from
three tasks that executed their solver on label-free test inputs.  It has two
task errors, all 30 workspaces are protocol-clean, and there are zero successful
forbidden accesses.  Throughput is 3.616 official task-macro points/hour or
3.099 fully exact tasks/hour.

The matched A c8/pre24K arm is substantially worse: 8.3333333/30 official,
8.0/30 strict, 14 query hits, six fully exact tasks, five errors, and
19,861.529 seconds (5.517 hours).  Pre32K therefore adds 6.8333334 official
points while reducing wall time by 23.96%; the full30 result overrides the
earlier noisy 15-task official-first preference for 24K.

The concurrency experiment also resolves against c12.  GH200B c12/pre32K
finished 30/30 in 21,001.138 seconds (5.834 hours) at 8.1666667/30
official=strict, 14 query hits, six fully exact tasks, and ten errors.  Relative
to A c8/pre32K, c12 loses 7.0 official points and takes 39.07% longer despite
the higher admission count.  Host/order stochasticity prevents attributing
every difference solely to concurrency, but the direction and magnitude are
large enough that **c8/pre32K is the production default** and c12 should not be
promoted.  GH200B's final c8/pre24K arm remains active at 27/30 tasks and is
allowed to terminate naturally for the remaining matched host evidence.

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

## Local NVARC + OpenCode ensemble validation

A completed local 3090 run validates the fill-only ensemble contract on the
ARC-1.5 hard11 panel.  This is not an ARC-2 score estimate and uses the local
`qwen3.8-27b-ud-q4-k-xl` model, but it is direct evidence that OpenCode can
improve a partial NVARC submission without disturbing valid primary slots.
The run root is:

- `/media/jcole75/8T/arc2026-runs/local3090-nvarc-opencode-hard11-20260826`

Independent comparison of `nvarc_decode_r1/submission.json` and
`combined_submission.json` against the saved hard11 solutions gives:

| Result | Task-macro top-1 | Task-macro top-2 | Query hits top-1 / top-2 |
| --- | ---: | ---: | ---: |
| NVARC alone | 3 / 11 (27.27%) | 4 / 11 (36.36%) | 3 / 4 |
| NVARC + OpenCode | 4 / 11 (36.36%) | 6 / 11 (54.55%) | 4 / 6 |

NVARC already supplied 19 non-placeholder slots; all 19 are byte-for-byte
unchanged in the combined submission.  OpenCode filled exactly three empty
slots: both candidates for `task_38` and only attempt 2 for `task_18`, leaving
zero empty slots.  Both OpenCode records are exact, final-training-verified,
and protocol-clean, with no recovery or reconciliation: `task_38` took 601.79
seconds and `task_18` 504.52 seconds.  Total run wall was 1107.23 seconds.

The routing behavior is the most relevant production implication.  The run
used `airv_mode=single`.  Because `task_38` had both slots empty, it received
the full two-candidate path: precommit (160.44 s), format repair (68.59 s),
then solver (337.94 s).  Its `final_code` and `frozen_precommit` candidates
were distinct, but only `final_code` was exact; the frozen precommit had the
wrong 15x15 shape for a 15x10 target.  `task_18` had only attempt 2 empty, so the
runner automatically skipped precommit and used a single 504.36-second solver
stage; its exact `final_code` candidate filled only the missing slot while the
NVARC attempt 1 remained unchanged.  This is direct evidence for single
mode's slot-aware routing: spend the full two-candidate protocol on both-empty
tasks, but use the cheaper code-only path for one-empty tasks.  It is local
ARC-1.5/Q4 directional evidence rather than a definitive ARC-2/L4 result, and
should be compared with progressive2 only under that caveat.

The primary evidence files are `opencode.records.json`, `slot_report.json`,
`combined_submission.json`, and `AUDIT.md` under the run root.  The combined
dashboard is:

- `/media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-local3090-nvarc-opencode-hard11-combined-20260826.html`

This result supports whole-task, missing-slot-only fallback and immutable
primary preservation.  It does not by itself choose the GH200 concurrency or
the L4 generation budget.

A second completed local run widened only the attempt-2 opening threshold from
occurrence 1/1 to 1/2.  Its root is
`/media/jcole75/8T/arc2026-runs/local3090-nvarc-opencode-hard11-occ1-2-20260826`.
Filtered NVARC remained 3/11 top-1 and 4/11 top-2; the combined result was
4/11 top-1 and **8/11 top-2**, improving the first run's 6/11 top-2 while
preserving all 12 retained slots byte-for-byte.  OpenCode's incremental exact
attempt-2 candidates were `task_37` and `task_54`; together with `task_18`,
`task_38`, and retained NVARC `task_62`, the score audit explains every hit.
All nine OpenCode records were training/protocol audited, with 9/9 clean
Landlock workspaces, zero forbidden/network/host evidence, and zero merge
rejects.  This remains ARC-1.5/Q4 directional evidence.

The runtime tradeoff is decisive for scheduling.  The broader run took
15,444.33 seconds (13.95x the two-task occurrence-1/1 run).  Four
recovery/direct paths consumed 10,690.59 seconds, 69.2% of wall, and added no
exact hit; every incremental exact answer came from a training-valid final
code path.  On this small sample, opening occurrence-1 attempt-2 slots has
real top-2 upside, but production should route those marginal slots through a
bounded code-only pass and keep recovery/direct fallback disabled or capped at
the one-second fail-closed setting.  The complete decomposition and hashes are
in that run's `AUDIT.md`.

## Runtime-recovery effectiveness across frozen GH200 archives

A read-only cross-run audit was made over the canonical final artifact in
each directory under
`/media/jcole75/8T/arc2026-runs/gh200-experiment-archives`.  Final
`results.json` or `records.json` artifacts take precedence over checkpoints;
intermediate `after_*` snapshots are excluded.  A recovery call is counted
once per `(archive, task, AIRV view)`, not once per duplicated query record.
Likewise, task points are recomputed from the local holdout30 solutions per
run/task rather than adding duplicate appearances of the same ARC task across
independent runs.

| Canonical cohort | Recovery-bearing runs | Recovery calls / run-task instances | Recovery stage-seconds | Snapshot restored | Solver source changed | Recovery-produced exact top-1 | Post-code-direct candidate slots / exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Natural-terminal artifacts | 10 | 94 / 64 | 52,813.84 | 91 | 0 | 0 query hits / 0.0 task points | 140 / 0 |
| Intentionally stopped partial artifacts | 3 | 61 / 42 | 36,550.21 | 60 | 1 | 1 query hit / 1.0 task point | 86 / 0 |
| Total | 13 | 155 / 106 | 89,364.05 | 151 | 1 | 1 query hit / 1.0 task point | 226 / 0 |

The stage-seconds are summed request time, not wall time; many calls ran
concurrently.  Of the 94 terminal calls, six are the current one-second
fail-fast recoveries in the exact-compatible c30/c8 runs.  The other 88 used
roughly 600 seconds each and delivered no exact candidate or task point.  The
only verified recovery success is `53fb4810` in the intentionally stopped
partial archive:

- `/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/20260826T1007Z-gh200a-singlebest-copyfix-c30-stopped/arc_holdout30_opencode_nvfp4_singlebest_copyfix_fullc30_c30_repA_20260826_1420.records.json`

Its initial 1,800.20-second solver failed training; a 547.24-second recovery
changed the solver, passed training, and produced an exact `final_code`
attempt 1.  That is +1.0 task point, or +3.333 percentage points against the
full 30-task denominator, in that partial run.  It is counted once even
though grouped records can repeat task stages per query.

The 226 `post_code_*` slots are materially different: they are direct guesses
requested after code/recovery failure, not outputs of the recovered solver.
None is exact in these frozen artifacts.  Thus the evidence supports keeping
the production recovery/final stages at one-second fail-fast settings.  A
long recovery is defensible only as a separately measured, selectively routed
near-miss experiment; the single `53fb4810` success is enough not to delete
the mechanism, but far too sparse to justify a blanket 600-second budget.

## Kaggle notebook provenance

Kaggle notebook version 9 superseded version 8 and subsequently completed.
Its exact pulled source SHA-256 is
`e10f864e05a1183c02df815fc6f233b0d9ebd049ce4a4ec5a22d490512c86c6a`.
It is historical runtime evidence, not the notebook now eligible for
submission and not by itself a scored competition result.

Corrected version 10 was then pushed and its remote pull was independently
verified byte-for-byte at concatenated source SHA-256
`34d81070e32ecc3423d7b79669c79956c2dd29f4dc3e3369f5eecda72bfebf0f`.
The remote kernel is private, offline, and configured for Nvidia L4.  The pull
audit verifies preserve-valid primary handling, holes-only routing, visible
SJF, the 5-hour-45-minute OpenCode reserve expression, 14,400-second solver
and precommit limits, unrestricted 32K precommit with no format repair,
server budget `-1`, and the journal recovery / output-first checkpoint
protocol.  At 2026-08-27T05:54Z the read-only kernel status was
`KernelWorkerStatus.COMPLETE`.  Root then pulled and verified the v10 output
and submitted it exactly once; Kaggle submission reference `55811080` is
terminal at `SubmissionStatus.COMPLETE` with public score **25.69** and no
returned private score.  No automation or operator should submit it again.  The
ephemeral pull-audit workspace was `/tmp/kaggle-v10-pull-amfvD8`.  A completed
kernel was not score evidence, whereas 25.69 is the returned hidden-rerun
competition result tied to this exact reference.  It is below v7's 27.36 and
well below the prior 29.03 NVARC-only outcome, so the visible preserve-valid /
holes-only rationale did not transfer into a better hidden score.

Local Git history also identifies the specific handoff regression risk that
predated the current notebook.  In
`git show 9016d97^:scripts/create_nvarc_opencode_ensemble_notebook.py`, the
handoff writes the slot-filtered object with
`atomic_write_json(final_path, filtered)`.  Commit `9016d97` changes the
handoff to classify with `preserve_all_valid_candidates=True` and writes the
unfiltered NVARC object with `atomic_write_json(final_path, nvarc)`.  This is
direct source provenance for the v7 loss-risk mechanism: a valid NVARC slot
opened for fallback could be absent from the handed-off checkpoint before
OpenCode successfully replaced it.  Kaggle does not permit pulling the
historical v7 source/output now, so this establishes the code path, not the
contents or score of the inaccessible v7 run.  Versions 8/9 retain the
submission-first, preserve-valid-primary behavior.

Commit `c4639c7` closes a separate durability window in that submission-first
checkpoint.  The fallback now writes a small write-ahead journal, atomically
writes the submission, atomically writes the matching records checkpoint, and
only then removes the journal.  On startup it promotes the journaled records
only when the current output's canonical SHA-256 matches, otherwise it keeps
the prior authoritative output/records pair and discards the stale journal.
This prevents an interruption between output and records writes from making a
new candidate disappear on resume.  The committed fallback/notebook/test file
SHA-256 values are `1a63400c…31ab1`, `1cd12723…e910`, and
`12e0069d…dd10c`; the regenerated pulled-notebook source SHA-256 is
`34d81070e32ecc3423d7b79669c79956c2dd29f4dc3e3369f5eecda72bfebf0f`.
The OpenCode suite passed 173 tests with one skip, plus Ruff and compile checks.
The checkpoint-fixed fallback SHA-256 `1a63400c…31ab1` was synchronized and
`py_compile`-verified on both GH200 hosts.  Current rolling PIDs stayed alive
and every rolling job was already admitted, so the queued full30 runs inherit
the fix without altering live rolling behavior.  The stale version-10
automation was replaced with the exact-hash contract described above; after
v9 completed, v10 was pushed, completed, pulled, verified, and submitted once
under that contract.  Reference `55811080` subsequently returned complete at
25.69 public score with no private score.  This is now scored-rerun evidence;
it must not be resubmitted.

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
   additional matched pair.  Report broad expected performance from the two
   completed full-manifest long-stage runs: 45.56% c8 is the best observed
   score, while 44.44% c30 remains the faster matched reference.  Do not
   average intentionally selected tiny cohorts.  Keep the 39.44%
   low-concurrency shard aggregate as a separate efficiency/protocol
   comparison.
6. Do not schedule 30 simultaneous long-context requests on one endpoint.
   The two tool-first c30 arms produced no solver write in 17.45--20.97 minutes
   and accumulated heavy vLLM preemption.  For Kaggle, retain one admitted
   fallback worker per L4 endpoint (four total) unless a bounded matched test
   demonstrates that a higher per-endpoint setting improves completed,
   non-copy candidates per wall-clock minute.  Keep tool-first disabled by
   default; single-code-only did not rescue the c30 arm.

## Terminal xhigh-code-only versus medium first-15 comparison (2026-08-28)

The exact matched first-15 comparison is now terminal and independently
rescored.  Host A's single-code-only `xhigh` arm completed 15 tasks / 25
queries in 15,694.589 wall-seconds at 9.0/15 official top-1=top-2 and 5.5/15
strict, with 13 query hits, seven fully solved tasks, and three error queries.
Host B's ordinary precommit+solver `medium` arm completed the same manifest in
16,913.991 seconds at 7.5/15 official and 6.5/15 strict, with ten query hits,
seven fully solved tasks, and four error queries.  The official advantage of
`xhigh` is therefore not a strict advantage: 3.5 of its points, versus 1.0 for
`medium`, came from tasks that inspected solver output on label-free test
inputs during the agent turn.

The first-candidate comparison has eight queries correct in both runs, five
correct only under `xhigh`, and two correct only under `medium`.  A fixed
`xhigh`-then-`medium` candidate ordering reaches 10.0/15 official and 8.5/15
strict top-2, but consumes 29.502 saved accelerator-hours versus 15.663 for
`xhigh` or 13.839 for `medium` alone.  Under the analyzer's intentionally
simple 48-accelerator-hour cap, two full passes cover only 24.4/120 tasks and
project 13.56% official top-2, below either single-lineage projection.  This
rejects a broad double pass while preserving the observed complementarity as
evidence for a future label-free selective escalation rule.

Both immutable archives passed their independent sandbox audits.  The auditor
checked 15 workspaces per arm, the exact hardened runtime-tool hash
`59e1a4d3...001a3`, and 802 / 710 unique tool calls.  It found two / three
attempted-but-blocked accesses and zero successful forbidden access.  Archive
paths and `SHA256SUMS` hashes are:

- `/media/jcole75/8T/arc2026-runs/opencode-holdout15-terminal-20260828/hostA-codeonly-xhigh-pre32k-first15`,
  `b9c6bc4346c3139e06e201edeb4d585fb335740b1dc156971b9710076e5fc15b`;
- `/media/jcole75/8T/arc2026-runs/opencode-holdout15-terminal-20260828/hostB-medium-pre32k-first15`,
  `92394ee885a805764c615783ef3d0df3eeeb0ee46bde24cdfb7a26db1d6d0841`.

The initially queued 16K crossover produced no model-quality evidence.  Both
arms terminated in about eight seconds because a root-owned transition guard
launched the orchestrator as root; bubblewrap's user namespace then could not
traverse `/home/ubuntu` (mode 0750) to bind the scratch source.  All 25 query
rows in each root contain that same infrastructure error.  The two transition
launchers now explicitly use `runuser -u ubuntu` when invoked by a root-owned
service; Bash syntax, ShellCheck, and `/usr/sbin/runuser` availability pass on
both hosts.  The failed roots must remain excluded from score comparisons.

At 2026-08-28T11:05Z, the two hosts were automatically continuing on disjoint
second-15 pre32K arms: A runs code-only `xhigh` and B runs ordinary `medium`,
each at eight active / seven pending tasks with 96% / 94% GPU utilization.
Their terminal union will provide the full holdout30 comparison before either
lineage is considered for the Kaggle default.
