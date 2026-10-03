# Why the RL evaluation stopped representing the tested inference policy

The central process failure was treating a newly assembled base-model control
as if it reproduced the established inference baseline. The model weights were
the control, but the surrounding policy had changed. Component acceptance and
fresh base/trained pairing did not establish equivalence to the earlier policy.

This review does not interrupt R49 checkpoint74, change its prompts, or infer a
new configuration request from the user's criticism. It documents the actual
differences before another training/model-selection decision.

## Verified policy differences

### Primary historical references, corrected after user review

The last pre-RL run is not the historical best. The user correctly called out
that distinction while this review was in progress. Actual saved task lists
and scores distinguish the following:

| Reference | Exact outputs | Charged time | Actual panel |
| --- | ---: | ---: | --- |
| September 15 record, challenge seed17 | 18/43 | 3,604.20 seconds | 18 single-test tasks, 11 two-test tasks, one three-test task |
| September 15 all-multi, seed18 | 15/63 | 3,604.14 seconds | 27 two-test tasks, three three-test tasks |
| September 15 all-multi, seed19 | 15/63 | About 62 minutes | Same all-multi panel |

Nine of the record's 18 correct outputs came from single-test tasks and nine
from multi-test tasks. These are verified row counts, not inferred run labels.
The all-multi runs demonstrate roughly 15 correct outputs/hour and must remain
central to the baseline-recovery discussion; the later 11-output run must not
replace them just because it was the last run before RL.

The 18-output and all-multi 15-output commands both use `--no-task-timeout`,
no explicit `--task-budget-seconds`, and a one-hour external cutoff. They
also use nonthinking rescue, default compaction and no quick-conclusion
addendum. Therefore **the later 1,200-second cap does not explain departure
from those stronger runs** and must not be automatically restored on that
premise. R49 adds the later quick-conclusion prompt, explicit nonthinking
compaction and thinking-enabled rescue, as well as a different panel/seed and
clock implementation. These are distinct hypotheses, not proven causes.

Record run: `opencode_rlm27_ctx65k_n30_c15_allocation_challenge_seed20260917_20260915_v1`.
All-multi seed18 run:
`opencode_rlm27_ctx65k_n30_c15_allocation_multi_only_preserve12_seed20260918_20260915_v1`.
Evidence: [three-run record](opencode_c15_task_allocation_three_run_interpretation_20260915.json),
[all-multi results](opencode_c15_multi_only_preserve_current_result_20260915.json),
[two-seed all-multi summary](opencode_c15_multi_only_two_seed_result_20260915.md).

### Separate comparison with the later pre-RL run

Later reference: `opencode_rlm27_quickconclusion_full120_taskcap1200_rep2_c15_3600_seed18_20260919_v1`,
the last sealed pre-RL inference run, not the historical best. Compare its recorded command, task
settings and actual workspace configuration with R49; do not rely solely on
top-level source-plan fields.

| Setting | Last sealed inference run | R49 |
| --- | --- | --- |
| Task allowance | 1,200 seconds | 3,600 seconds, clipped by shared remaining time |
| Whole-run accounting | External startup-through-cleanup cutoff | One-hour runner maximum; startup charged, cleanup omitted |
| Rescue thinking | Explicitly disabled | Enabled following the later user instruction |
| Compaction | Default in actual task configuration | Explicit nonthinking compaction agent |
| Panel | Full public120 queue, 172 outputs | Requested holdout30, 50 outputs |
| Sampling seed | 20260918 | 2026092301 |
| Server | No LoRA module | LoRA enabled for base/trained comparison |

The task allowance changes which tasks can occupy a worker for most of the
hour. The earlier untimed diagnostic and later whole-hour evaluator were not
clearly separated from the production policy with its 1,200-second cap.
Calling both a baseline concealed this difference. No causal claim is made
that the cap alone explains the present score.

Compaction exposes a second provenance trap: the historical top-level plan
names `qwen27_nonthinking_matched`, but its actual arm declares `default`, the
generated command omits the compaction override, and its workspace configuration
has no compaction agent. The RL `episode_command` explicitly supplies the
nonthinking override. Copying plan-level labels did not preserve actual behavior.

The rescue-thinking change was requested later by the user. Its authorization
does not establish that it improves throughput, and it must remain an explicit
policy difference. Do not silently disable it to restore an old score.

The subsequent [actual-prompt audit](arc2_historical_prompt_audit_20260923.md)
found a hidden coupling: enabling rescue thinking also disables capture and
stopping at the first nonstub candidate, which prevents entry into the separate
thinking-repair stage. Tasks using that historical repair stage accounted for
11 of the record's 18 correct outputs and 9 of the all-multi run's 15. This is
an observed association, not a causal ablation. The SWE system differs only by
date; rescue, summarization and continuation wording are unchanged. A follow-up
must name the changed stage transitions explicitly rather than call it only a
thinking-setting change. R49 remains unchanged.

Several suspected changes are **not** new regressions: the old command and
recorded settings also used the six-unmodified-turn guard, 65,536-token client
context, 32,768-token output limit, original SWE prompt family and external
training context. The old and current servers use the same NVFP4 base and
vLLM image digest, 262,144-token server context, 40-GiB KV cache, MTP2 and c15.
The old runner module hash also matches R49. Thus a broad claim that the entire
harness was rewritten or that SWE was removed would be incorrect.

## Why earlier checks did not catch the damage

1. The paired evaluator imports the RL rollout `episode_command`, then adapts
   its deadline/concurrency. It did not validate an effective inference-policy
   contract against the sealed control. Restoring a working command was treated
   as restoring the experimental baseline.
2. Frozen source copies isolated experiments but also kept old defects after
   local repairs. The finite-deadline plus infinite-stage interaction silently
   eliminated rescue in R31/R32; its initial repair then capped rescue at the
   reserved fraction. R49 repairs the latter and runtime receipts verify it.
3. Serving acceptance initially checked availability, offered tools and token
   capture more strongly than actual parsed tool execution. vLLM 0.19 swallowed
   calls in R41/R43. Those artifacts are quarantined/invalid, not poor model scores.
4. The mixed training/evaluation dev32 was useful for sanity but too easy and
   poorly aligned with competition selection. Its rates were used too strongly.
   The user's existing holdout30 is now the efficacy panel.
5. Reporting conflated returned receipts, written programs, training passes and
   exact query solves. Those counts now remain separate. A running GPU and
   passing component tests are necessary but do not validate the experiment.

## Consequence and next gate

R49 is a valid candidate for a **within-R49 base/checkpoint74 comparison** if
both arms pass its capture and scoring checks. It is not a reproduction of
the pre-RL inference policy or a clean explanation of historical score changes.
The historical 18/43 panel, public120 queue and present 50-output holdout also
cannot be compared as if they were the same panel.

Finish checkpoint74 unchanged. Before using its result to start long training,
abandon a model, or claim recovery of the former baseline, establish one explicit
effective policy reference: actual command, task configuration, server image,
prompt hashes, sampling, cap, rescue, compaction, panel and clock semantics.
List requested deviations separately and require actual solver-write,
training-verification and rescue receipts in addition to server/tool acceptance.
Do not automatically restore a 1,200-second cap based on the later reference;
the record and all-multi references did not use it. Preserve thinking-enabled
rescue unless an explicitly identified ablation changes it. Do not combine that with inline
training-prompt changes or treat the user's earlier question as approval.

Evidence: [command/config comparison](arc2_rlvr_evaluation_process_review_20260923.json),
[pre-RL handoff](pre_rl_inference_results_handoff_20260919.md),
[implementation audit](arc2_rlvr_direction_and_implementation_audit_20260923.md),
[R48 result and R49 repair](arc2_rlvr_holdout30_r48_result_20260923.md).
