# ARC2 harness RL: implementation and direction audit — 2026-09-23

## Decision

Continue a bounded harness-adaptation experiment, but do not yet abandon the
27B model or declare 9B the winner. Two implementation defects undermined the
recent decision: a serving-version change swallowed executable tool calls, and
the frozen evaluation scheduler disabled rescue. Corrected measurement comes
before additional long training.

The objective is exact correct outputs per charged hour, with accuracy,
coverage, task/source breakdown and warm serving throughput reported separately.
Dev32 is a development set, not independent final confirmation. None of the
results below is a Kaggle score or proof of competition throughput.

## Findings and repairs

| Priority | Finding | Evidence and disposition |
|---|---|---|
| Critical | Serving silently changed from vLLM 0.27.1 to 0.19.0. The older reasoning parser swallowed model-emitted tool calls. | R40: 54 requests, zero swallowed. R41 training: 23/65 requests swallowed. R43 base evaluation: 32/81 swallowed. R43 stopped and invalidated; R41 adapter/optimizer preserved but quarantined. New serving uses a pinned 0.27.1 image independent of the training venv. Actual multi-turn tool execution and token/logprob capture passed in R44/R45. |
| Critical | Frozen scheduler assigned the main stage all available time and rescue zero when stage/rescue limits were infinite under a finite run deadline. | R31 and R32 executed zero rescues across 132 returned output rows; R40/R44 also lacked rescue. The six-unchanged-step guard then stopped some models before they wrote an already-planned solver. The repaired scheduler reserves rescue time within the same clock. A behavioral preflight rejects the old frozen function before launch. R45 has executed rescues and written solvers. |
| High | Dense reward inferred successful training pairs from missing lines in free-text failure reports. | Truncation and solver-controlled exception text make those reports unsuitable for reward. New training reexecutes the frozen source in an isolated Bubblewrap process, collects every training-pair prediction, and computes exact/pixel counts in the host. Source identity and complete receipts are required. Legacy parsing remains only for historical paths; the new updater rejects legacy reward groups. |
| High | Reward could prefer partial training fit to a correct output on a multi-query task, and charged unbounded token penalties even to uniformly failed programs. | New version `host_verified_outputs_v2` makes exact output count dominate bounded shaping, bounds the token cost and applies it only to successful outputs. Groups with only different lengths of equally unsuccessful solutions cannot update. This is an experimental reward change, not a measured improvement. |
| High | Token-count requests omitted chat-template parameters. | `/tokenize` now receives thinking/template-affecting fields from the forwarded generation request. This prevents counting a different prompt during context budgeting. |
| High | Returned-output counts included submission placeholders. | Coverage now comes from distinct host task/test receipts, with separate pending, solver-written and training-verified counts. Invalidated runs have no displayed score and are ineligible for comparisons. |
| Medium | Tool schemas offered were being used as if they proved tool execution. | Capture now records parsed tool calls and rejects executable tool markup stranded in reasoning/content. Normal unsuccessful reasoning is not itself a parser error. |
| Medium | Label isolation was recorded but not mandatory at training admission. | New training requires the host protocol audit, filesystem/network isolation and label-free query projection receipts before updating. |
| Medium | Killing the Docker client could leave its GPU server alive. | New serving wrapper labels a uniquely named container, checks ownership, stops that exact container and then waits for the client. It does not stop unrelated GPU work. |

The parser diagnosis is consistent with the upstream Qwen parser behavior:
newer versions treat a tool-call marker as an implicit end to reasoning when
the model omits the normal closing marker. Our conclusion rests on captured
requests and executed tools, not version numbers alone.
[vLLM Qwen parser source](https://docs.vllm.ai/en/v0.20.1/api/vllm/reasoning/qwen3_reasoning_parser/).

Scope matters: all 445 captured requests in R29's latest 27B training segment
were checked and none showed swallowed tool calls. This does not certify every
earlier 27B segment. R29 checkpoint74 and its optimizer remain preserved.
R28's incomplete update68 remains excluded.

## What the prior comparisons can and cannot tell us

| Run | Recorded result | Interpretation after audit |
|---|---|---|
| R31, 27B base / step74 | 13/33 / 16/33; 48.36 / 48.89 correct outputs per charged hour | Real scores under a restricted no-rescue policy. Insufficient for choosing the intended rescue-enabled policy. |
| R32, second seed | 12/33 / 13/33; 41.57 / 42.58 per charged hour | Same limitation. The earlier decision to stop 27B RL is provisional. |
| R33, 35B dev8 | 3/9 in 647.01 warm seconds | Tiny panel, client alias and 24-GiB CPU offload. Not a clean model ranking. |
| R40, native 9B dev8 | 3/9 in 151.26 warm seconds | Useful feasibility evidence, but tiny panel and missing rescue. |
| R41, 9B update1 | One numerical optimizer update | Adapter changed, but rollout rewards were contaminated by the parser failure. Do not continue or promote this adapter. |
| R43, 9B dev32 | Stopped | Infrastructure-invalid. No model-quality conclusion. |
| R44, serving acceptance | 2/9 in 92.99 warm seconds; 49 requests and 68 parsed tool calls | Parser/execution acceptance only. It exposed the separate rescue-budget defect. |

Dev32 consists of 24 official training tasks and 8 official evaluation tasks,
33 query outputs in total. It is excluded from RL training, as is holdout30.
Dataset manifests and whole-task content fingerprints were checked for train/dev
separation. Report the two dev32 source slices separately: a pooled development
score does not establish ARC2 evaluation-set progress.

## Settings and efficiency

Several comparisons were more weakly controlled than their labels suggested:

- R45 9B uses BF16 and unrestricted sampling: temperature 1, top-p 1 and no
  top-k cutoff. This was verified from the actual pinned container defaults;
  main OpenCode requests omit these fields. R46 27B uses NVFP4 and inherits
  temperature 1, top-p 0.95 and top-k 20 from its model configuration. Within
  each base/trained pair the settings match. Across models, both sampling and
  precision differ. Per-run `SAMPLING_AUDIT.json` files record this.
- RL capture deliberately forces full-support temperature-1 sampling for exact
  logprob replay. Changing to top-p/top-k sampling requires changing and testing
  the replay distribution, not just copying inference recommendations.
- The server's advertised context and the client limit are distinct. The 27B
  server can advertise 262,144 tokens while this matched RL harness is capped
  at 65,536. Neither number means 65K/256K tokens are generated for every item.
- c15 means 15 rolling task workers, one current trajectory per worker. It
  does not mean 15 samples per task. Training currently uses four siblings of
  one task, with one bounded extra wave only when no valid sibling wrote code.
- A one-hour deadline is a maximum; a fixed panel can finish earlier. Report
  its observed time and denominator. Warm-only candidate times must not be
  compared directly to startup-charged paired-evaluation rates. The current
  paired receipt includes server startup but does not yet attribute final
  container cleanup per arm; retain this timing limitation until standardized.
- The largest remaining training overhead is repeated serving/training reload
  around one task group. A small batch of groups generated under the same
  frozen policy should amortize this and reduce task-level gradient noise.
  Keep policy identity exact, include all admitted groups in diagnostics and
  verify memory before increasing the batch. Do not accumulate stale-policy
  rollouts and pretend they are on-policy.
- Balanced source/size sampling does not guarantee balanced **updates** when
  difficult groups are skipped for no solver or no reward contrast. Report
  admissions, invalid groups, skips and updates by source/size. Do not return
  to the previous easy-task cell-count filter.

For now, retain thinking-enabled solver rescue and the accepted connected
Torch segmented recurrence. Do not reintroduce fused kernels that failed
gradient parity or the silent 20K gradient truncation. The prior 9B and 35B
full-context capacity tests remain valuable capacity evidence; they are not
RL efficacy evidence and need not be repeated for unchanged code merely to
keep the GPU occupied.

## Reward and optimization assessment

The old reward mixed a normalized query fraction with training-fit shaping up
to 1.8 and an unbounded token cost. On a three-query task, one correct output
contributed only 2/3; a wrong-query program with strong training fit could rank
above it. Shortening equally failed programs could also drive an update.

The new experimental reward is:

```
quality = 2 * correct_query_outputs
        + 0.50 * all_training_pairs_exact
        + 0.25 * fraction_training_pairs_exact
        + 0.10 * minimum_training_pair_pixel_accuracy
        + 0.10 * mean_training_pair_pixel_accuracy

cost = 0.05 * correct_query_outputs * min(generated_tokens / 32768, 1)
reward = quality - cost
```

One additional correct output dominates all shaping on the observed task
sizes. There is no bonus just for writing a file. Failed-query solutions pay
no length cost; a group needs verified quality contrast or successful-efficiency
contrast to update. Training metrics use complete host-computed predictions.
Reward query labels belong to the eligible **RL training corpus** and remain
host-side. They are never tool feedback, rescue feedback or retry criteria.

Pixel accuracy still favors background/copy behavior and should remain weak
shaping. It is not a generalization metric. Host-side scoring closes the
free-text parsing flaw; it is not a claim that arbitrary hostile Python is
provably incapable of reward hacking. Existing protocol/isolation checks and
trace audits remain necessary. Token count is also only a surrogate for time:
tools, prefill, batching and offload affect actual solves/hour.

The optimizer is a custom single-step group-relative policy-gradient update
with rollout/backend importance correction and reference KL. It is not a full
asynchronous LEGO-RL pipeline. It centers rewards without group-standard-deviation
normalization. With only one optimizer step per fresh group, PPO clipping has
little opportunity to constrain repeated policy updates. Per-trajectory token
normalization can still introduce length bias. Test token-level or fixed-length
normalization as a separate ablation after the implementation is trustworthy;
do not silently combine it with the new reward and claim attribution.
This is motivated by the analyses in
[Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) and
[DAPO](https://arxiv.org/abs/2503.14476), not evidence that those changes will
improve this ARC harness.

## Work now running and the next decision

1. **R45:** fresh pristine-9B baseline on the entire frozen dev32, c15, one-hour
   maximum, corrected parser and rescue. Native multi-turn tool calls and exact
   telemetry passed. Real model requests and 100% GPU utilization were observed.
   At the audit snapshot it had 11 correct outputs with 18/33 returned; this is
   live partial evidence, not a final rate or RL gain.
2. **R46:** automatically queued after verified R45 completion and GPU cleanup.
   It runs a fresh corrected 27B base-versus-preserved-step74 comparison on the
   same dev32, c15, one hour per arm. The controller requires actual rescue
   execution and positive effective rescue allowances before proceeding.
3. Use corrected evidence to choose the next bounded experiment. If 9B remains
   justified, restart from R38's **pristine initial adapter**, collect fresh
   corrected rollouts, and pass one real update with exact sampling/backend
   replay, host reward receipts, full gradients and identity checks. Neither
   R41 nor the synthetic capacity-updated adapter is eligible.
4. Treat one update as mechanism acceptance. Then use a bounded eight-update
   pilot with checkpoints and a fresh matched base/trained dev32 evaluation.
   If there is no useful score-throughput signal, investigate a specific failure
   or the other model instead of extending training indefinitely. Preserve the
   35B option until its offload/sampling confounds are addressed.

The 30-minute supervisor should maintain this gated sequence and repair real
failures promptly, avoiding duplicate jobs. No new GPU rental, Kaggle usage,
ARC3 joint RL or protected holdout consumption is authorized by this plan.

## Validation and evidence locations

69 focused tests passed across capture, scheduler contracts, reward, serving
integrity, coverage, continuation, update gates and dev32 scoring. Python
compilation and scoped diff checks also passed. A real GH200 Bubblewrap recheck
verified ordinary predictions, rejected forged exception metrics and rejected
input mutation. This is stronger than a mocked verifier test, but the complete
new-reward RL pilot has not yet been run.

All remote roots below are under
`/lambda/nfs/east-3/arc2026-drm/runs/`:

- `arc2_rlvr_qwen35_9b_pilot_r41_20260923/AUDIT_QUARANTINE.json`
- `arc2_rlvr_qwen35_9b_matched_dev32_r43_20260923/AUDIT_INVALIDATED.json`
- R31/R32/R40/R44 `AUDIT_POLICY_CAVEAT.json`
- `arc2_rlvr_serving_repair_r44_20260923/work/RESULT.json`
- `arc2_rlvr_rescue_repair_dev32_r45_20260923/work/TOOL_PROBE.json`
- R45 `work/host_verifier_acceptance/RESULT.json`, `work/dev32/records.json`,
  `work/dev32/TOOL_INTEGRITY.json` and `SAMPLING_AUDIT.json`
- `arc2_rlvr_corrected_27b_dev32_r46_20260923/work/ORCHESTRATOR_STATUS.json`,
  `BUNDLE_SHA256.json` and `SAMPLING_AUDIT.json`

The dashboard marks R43 invalid, attaches policy caveats to affected history,
shows R45's actual returned outputs and records R46 as its queued successor.
The amended goal is
[arc2_harness_adaptation_rl_goal_20260919.md](arc2_harness_adaptation_rl_goal_20260919.md).
Its prior contents are archived in
[goals/archive/arc2_rlvr_goal_before_audit_20260923.md](goals/archive/arc2_rlvr_goal_before_audit_20260923.md).

## Evaluation-panel correction after user review

Official-training tasks are sanity checks only for evaluation. The user chose
**the existing public holdout30**, not an additional evaluation reservation.
R48 compares 27B base/checkpoint74 on its 30 tasks and 50 outputs with the
corrected rescue policy. All 1,090 other official tasks remain eligible for RL.
R47's extra panel was abandoned before generation; R45/R46 mixed scores are
sanity diagnostics only. See [the current policy](arc2_rlvr_holdout30_policy_20260923.md).
