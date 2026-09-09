# All 9B autonomous artifact-contract random15 final audit

As of 2026-09-09 00:01:36 CDT, this is a metadata-only audit of the completed
Qwen3.5-9B public random15 run
`opencode_rlm_all9b_autonomous_random15_20260908`. The run markers report
15/15 task groups and 23/23 query rows. The root API snapshot reports
top1/top2 = 0/0; that score is recorded for context only and was not used for
selection or model feedback.

## Binding and lifecycle evidence

The frozen plan binds model `qwen35-9b`, random15, 15 tasks, 23 queries,
seed `20260910`, concurrency 15, root context 65,536, root output limit
32,768, server context limit 131,072, and the Qwen3.5-9B source container.
The actual command includes `--autonomous-artifact-contract` exactly once.
The preparation validator reports `status=passed`, `inference_executed=false`
for preparation, `query_solutions_read=false`, and
`normalized_actual_commands_equal=true` against the frozen baseline command
after the treatment flag is removed. This arm therefore tests the named
artifact contract; it does not establish that native compaction or native
continuation is remedied.

The remote lifecycle markers are `STARTED=1788918736.898095`,
`READY=1788918911.666714`, and `TERMINAL=1788929315.917161`, with exit code
0. `CLOCK.json` reports startup-inclusive elapsed time of
10,578.2773 seconds and no run or root-task deadline. The records metadata
reports generation elapsed time of 10,396.66 seconds; the difference is
startup/readiness and controller-clock coverage, so those values must not be
added together. The final archive receipt still says `status=running` at this
audit time even though `TERMINAL` and `COMPLETED` markers exist. The synced
records and submission are usable for this audit, but archival closure itself
remains a provenance caveat.

Root subsequently verified that archival work is still live: rsync PID
1267208 and receiver PID 1267234 are children of observer PID 1213848, copying
this exact remote run into its local archive. Both rsync processes already have
idle I/O priority. The `running` archive receipt describes that separate copy
lifecycle; it does not contradict inference completion. Do not mark the full
archive closed until its own completion receipt exists. Root also normalized
the final submission JSON and obtained SHA256
`f24aba4405a1243ba53e78f5a67c14fa602476995567cb697d44f8c8be1e0bf9`,
matching the host-scored checkpoint's canonical submission digest; the raw
file digest below differs because it includes serialization formatting.

## Code delivery and training verification

The 23 rows were deduplicated by task ID before counting. Of 15 unique tasks:

| task-level result | count |
|---|---:|
| source file written | 8 |
| training verified | 1 |
| final training result passed | 1 |
| submission candidate available / committed | 1 |
| runtime recovery ran | 0 |
| no-write rescue ran | 0 |

The one validated task was `16b78196`; its final source was 2,009 bytes and
its initial and final source hashes matched. The other seven source writes did
not pass the training verifier. All 15 records had the autonomous contract
receipt. The dedicated `code_delivery` stage was disabled and unattempted in
all 15 tasks, so `source_written` describes ordinary workspace activity rather
than a separate rescue stage. Fourteen task records contain an error field;
their model stages nevertheless report return code 0 and `timed_out=false`.
The remaining task stopped after its validated artifact (`stop_reason=
validated_watch`, return code -15). This is a delivery/verification outcome,
not evidence that the entire run was killed by a scheduler timeout.

Every task reports zero recursive helper calls and maximum helper depth 1.
That is an observed usage fact for this run, not a conclusion about whether
the helper path would work under another configuration.

## Tail and token accounting

The table uses one stage record per task. Repeated rows are query rows and are
not counted again in the task totals.

| task | stage seconds | completed-step tokens | steps | source written | training passed |
|---|---:|---:|---:|---:|---:|
| `aa4ec2a5` | 10,394.09 | 29,763,030 | 1,191 | no | no |
| `2d0172a1` | 5,222.84 | 13,384,816 | 530 | no | no |
| `db695cfb` | 4,662.56 | 14,102,514 | 562 | yes | no |
| `8e5c0c38` | 4,128.85 | 10,409,914 | 415 | yes | no |
| `dd6b8c4b` | 2,976.54 | 6,991,976 | 282 | yes | no |

Across all 15 unique tasks, the nested stage usage sums to 104,370,925
input tokens, 3,516,637 output tokens, 107,887,562 total tokens, and 4,334
steps. The usage receipt explicitly labels this `completed_steps_only`, says
interrupted-generation tokens are excluded, and does not separately report
reasoning tokens. The total therefore agrees with the API's reported
`>=107,887,562` lower bound. Input-token values do not provide an uncached
cost or wall-time estimate because no cache-read breakdown is present.

The sum of per-task stage seconds is 44,266.22 seconds; it is a concurrency
sum, not elapsed wall time. The long tail is dominated by `aa4ec2a5`, which
accounts for 10,394.09 stage seconds and 29.76M completed-step tokens while
still lacking a validated source. It should not be interpreted as evidence
that a particular prompt or native continuation caused the tail without a
within-run causal trace.

## Comparison with the earlier 9B public text arm

The earlier run `opencode_rlm_all9b_random15_20260908` uses the same recorded
random15 panel, seed `20260910`, model ID, c15, root context/output limits,
and no-task-timeout command shape. Its command has no autonomous-contract
flag. Its synced records contain the same 15 task groups and 23 query rows,
with 7 source-written tasks and 0 training-verified tasks; nested completed
step usage sums to 36,382,521 tokens and its startup-inclusive clock is
2,832.2512 seconds. The earlier run's per-record settings also contain a
`no_task_timeout=null` value despite the command carrying
`--no-task-timeout`, so that receipt should not be treated as a perfectly
matched accounting baseline.

The two deployments used different server ports/run roots and different
server/controller timing, and the current run has a much longer tail. Thus
the delivery counts and token/wall differences are descriptive only. They do
not show that the autonomous artifact contract improved score, native
compaction, or runtime. A clean attribution would require a separately frozen
same-runtime baseline and treatment with the same lifecycle accounting.

## Evidence paths and hashes

| artifact | path | SHA-256 |
|---|---|---|
| frozen plan | `/home/jcole75/arc2026/eval_out/opencode_rlm_all9b_autonomous_random15_20260908/PLAN.json` | `36b29abba53c01f44484d5117e353808c9f87371c92234a783ba999c412e0d43` |
| dispatch receipt | `/media/jcole75/8T/arc2026-runs/opencode_rlm_all9b_autonomous_random15_20260908/DISPATCH_RECEIPT.json` | `102a1806e1fcfaac7c6e7aa51c1e95f5fd26168d6e2e230c493ffc3d320ea720` |
| command | `/media/jcole75/8T/arc2026-runs/opencode_rlm_all9b_autonomous_random15_20260908/text/command.json` | `f2023943141f0d597c68e15f973e056378a71e2e493f3bedaffd42822daabd4d` |
| final records | `/media/jcole75/8T/arc2026-runs/opencode_rlm_all9b_autonomous_random15_20260908/text/pilot/records.json` | `7d1a5df088d7f402652872f462195f8a8f43550728cc328c2e9b2cdca2e1b1d4` |
| submission shape | `/media/jcole75/8T/arc2026-runs/opencode_rlm_all9b_autonomous_random15_20260908/text/pilot/submission.json` | `1174623b101968b4ebe1653f785058b7a0226d5f362c888bbe9ef0b208bc77ec` |
| final clock | `/media/jcole75/8T/arc2026-runs/opencode_rlm_all9b_autonomous_random15_20260908/text/CLOCK.json` | `e45475e58394c651b2b6f81f97715c907b64c63756b648f856687db149788963` |
| preparation validation | `/media/jcole75/8T/arc2026-runs/opencode_rlm_all9b_autonomous_random15_20260908/PREPARATION_VALIDATION.json` | `be2bf027a01213d7b58358f0c27657f5c267e3882c711c5a2acba590c4ae3a11` |
| dispatch bundle manifest | `/media/jcole75/8T/arc2026-runs/opencode_rlm_all9b_autonomous_random15_20260908/bundle_dispatch/SHA256SUMS` | `558a9ce5be3173bf1ffad063931e4106e5ba71c719d8dcde1c1f3f1ad30f89a0` |
| final archive receipt | `/media/jcole75/8T/arc2026-runs/opencode_rlm_all9b_autonomous_random15_20260908/FINAL_ARCHIVE_RECEIPT.json` | `c504a74271adb7444d3bdcddba2200344e5d29732f06a583149c5c03f3083eb66` |

For comparison, the earlier text-arm hashes are:

- records: `8d7d6e130f683123592b109514d831697ce69093806cc7aeb6132e2524dec2be`
- clock: `f48470f972f2a4787b883a2db81eec5aad28b8706af18ffb98c7cc23ede3547d`
- plan: `0a91d914f6183f7f6c5994cf53fbee797d8876f84a00eb71355464b50fee26c0`

The audit read only metadata, lengths, hashes, and aggregate fields. It did
not inspect query solution files or use query labels/correctness as feedback.
