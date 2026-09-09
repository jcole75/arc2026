# Bounded RLM trial — 7 September 2026

The earlier persistent Python REPL experiment was not a full RLM test: training
grids remained in the model prompt and there were no model subcalls. It scored
12/15 on public training in 982.86 seconds; the original native OpenCode canary
scored 13/15 in 982.25 seconds. These are training-panel results, not public-eval
evidence, and do not establish that RLM is ineffective.

The new policy externalizes training examples in the persistent REPL and permits
bounded depth-one helper calls. This follows the external-context and subcall
ideas in [Recursive Language Models](https://arxiv.org/abs/2512.24601); it is an
ARC-specific implementation, not a reproduction of that paper's benchmark scores.

## Frozen policy

- Same salted-hash 15-task public-training panel, Qwen3.8-27B NVFP4 service,
  seed 20260909 and concurrency 15 as the corrected native-delivery canary.
- Training grids are absent from the initial root prompt and README. They remain
  available as `train` in the persistent Python namespace. The model can inspect
  selected raw examples or computed summaries as needed.
- `llm_query(question, context)` sends only the selected training context to a
  tool-free helper using the same model. Reasoning stays enabled. Depth is one;
  helpers cannot spawn further calls.
- At most two helper calls per task, each at most 8192 output tokens and 90
  seconds. A host-owned counter outside the sandbox enforces the call limit and
  task deadline across session continuations. Calls are sequential per task.
- The root and helpers share the original 1200-second task envelope, including
  reserved native code delivery. The run cap is 1380 seconds including startup.
- Query inputs remain in the root prompt only. Query labels remain local to the
  scorer. The unchanged training verifier and protected-fixture audit apply.
- Helper prompts, reasoning, content, errors, reported tokens and incomplete
  usage flags are retained as stages in each task record and in the HTTP archive.

The current user target is at least 40% official-equivalent top-2 on fixed
15-item public-eval samples in at most half the original comparable completion
time. Training results can select a candidate but cannot satisfy that target.
This trial's predeclared promotion screen requires at least 13/15 training
points, complete clean records, and no more than 982.25 seconds including startup.

## Implementation validation and dispatch

Validation passed 134 tests with one skip, covering the evaluator, native relay,
externalized prompt, SSE usage/partial failures, deadline and persistent host
call cap. The final malformed-counter guard passed the 13 targeted RLM tests.
An actual GH200 bubblewrap smoke test exercised the REPL through the model relay
against a fake local endpoint and recorded 16 expected tokens without GPU calls.
This establishes wiring, not model performance.

Run `opencode_rlm_training15_20260907` was dispatched at 23:11:14 UTC with runner
PID 3318226, waiting for `opencode_tool_delivery_training15_20260907` to terminate
and release the GPU. Frozen bundle manifest SHA-256:
`e52fe98de865618a8b5f995b492f08ae5b92b2910d21cd0e35806de3e5965465`.

Receipts and the frozen plan are under
`eval_out/opencode_rlm_training15_20260907/`. Full run artifacts are archived on
the 8 TB volume under `arc2026-runs/opencode_rlm_training15_20260907/`.
There is no RLM score at dispatch. Actual REPL/helper use must be audited before
calling a completed run evidence about RLM.

The predecessor finished 12/15 training points in 1273.48 seconds and did not
meet its public-eval promotion gate. RLM startup began at 23:12:14 UTC; this is
a dispatched running experiment, with model-quality results still pending.

## Interim observations at 23:29 UTC

The live host scorer has recorded 12 completed tasks and 12 training top-1/top-2
points. Three tasks remain. At 23:28:59 UTC the run was still active after
1004.87 startup-inclusive seconds, so it has exceeded the predeclared 982.25-second
promotion limit. The staged public-eval RLM arm will not be dispatched under that
gate. The final training score remains pending; a runtime-gate failure is not an
execution failure or evidence that recursive helpers cannot help.

One actual helper call is visible in the `d4c90558` training task. Its selected
context and question occupy 2428 characters and ask about an ambiguity between
two ordering rules consistent with the examples. It timed out after 90.012
seconds with 25,378 characters of partial reasoning and no final answer. No
provider usage receipt arrived, so its token cost is unknown, not zero. This was
a narrow hypothesis question; the evidence does not support blaming an overly
broad prompt. The partial reasoning was preserved and returned to the parent.

The active policy remains frozen. A separate six-request diagnostic has been
queued after this run releases the GPU. It replays that same training-only
question with three paired seeds, comparing default reasoning against medium
effort with a 2048-token thinking budget. Both arms retain reasoning, an
8192-token total output allowance, and a 90-second request deadline. This tests
answer delivery and reported token cost, not ARC solve accuracy. The deployed
vLLM 0.27.1 request schema contains `thinking_token_budget`; an actual model probe
is still required to establish its behavior on this checkpoint.

Diagnostic: `opencode_rlm_helper_budget_probe_20260907`, queued runner PID
3329400. Bundle manifest SHA-256:
`c137f193fd705845abe169734acdb2e85286aea4069bdc051c3070cdaf5ae554`.
Its local fake-endpoint SSE smoke passed for both request policies without GPU
calls. It cannot make requests until the current run is terminal.

## Final training result and exploratory public validation

The training run completed cleanly at 23:30:39 UTC: **15/15 top-1 and top-2 in
1104.30 startup-inclusive seconds (18.41 minutes)**. All 15 records passed the
protocol audit. Independent workstation scoring of the canonical submission
confirmed both scores. The original native run scored 13/15 in 982.25 seconds
(16.37 minutes). RLM added two training solves while taking 12.4% more time.
This is a training result and does not meet the competition goal.

The original runtime promotion screen remains failed. The final 15/15 result
does, however, justify a separately identified exploratory public-eval test of
the accuracy/runtime tradeoff. This decision uses only the training result and
was frozen before any RLM public-eval outputs. It is not a retrospective claim
that the old gate passed.

`opencode_rlm_exploratory_random_eval15_20260907` is queued with PID 3332015 on
the fixed random public-eval 15-task/23-query panel. It retains the complete RLM
policy, seed 20260909, concurrency 15, and 1380-second startup-inclusive cap.
The helper diagnostic had already started at 23:30:40 UTC when its deferral was
considered; the ownership check prevented interruption. The public run waits
for that small diagnostic to finish and release the GPU. Its results will not
change the already-frozen public policy.

Public bundle manifest SHA-256:
`8c90da3fdfbe501d3774bab0311fa51f43a9bf0e9e9d8be7e92f6f1801bf8c00`.
The challenge hash is
`d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0`;
all 23 query outputs are absent from the remote bundle. Scores are computed on
the workstation. The public result is pending.

## Helper diagnostic result

The paired delivery diagnostic completed before public-eval startup:

| Helper settings | Final answers | Mean request time | Mean output tokens |
|---|---:|---:|---:|
| Default reasoning | 0/3 | 68.09 seconds | 8192 |
| Medium effort, 2048-token thinking budget | 3/3 | 17.60 seconds | 2012 |

All default requests ended at the output-token limit without final content;
all bounded requests ended with a clean stop and final content. Both policies
had the same 8192-token total allowance and 90-second request deadline. Effort
and thinking budget changed together, so their individual effects are not
identified. The shared six-request batch also differs from the original
15-task workload; its timings are not an ARC throughput benchmark.

The delivered answers still disagree about an untested tie-break, make some
unsupported claims about ARC conventions, and include an ordering error in one
counterexample explanation. This establishes a delivery improvement, not a
general reasoning-quality or solve-rate improvement. The raw prompts, SSE,
reasoning, answers and receipts are preserved under
`/media/jcole75/8T/arc2026-runs/opencode_rlm_helper_budget_probe_20260907/`.
The host analysis is in
`eval_out/opencode_rlm_helper_budget_probe_20260907/HOST_ANALYSIS.json`.

Public-eval startup began at **23:33:13 UTC**, with all 15 tasks dispatched and
96% GPU utilization confirmed. The unchanged policy still uses the original
helper settings. Its startup-inclusive cap falls at 23:56:13 UTC, before the
7 p.m. Central deadline, excluding the final cleanup allowance.

The local harness now exposes the demonstrated helper settings as opt-in flags:
`--rlm-helper-thinking-budget 2048 --rlm-helper-reasoning-effort medium`.
Omitting them preserves the original behavior. The values are copied into the
protected helper configuration and retained in helper receipts and the audit.
Eighteen focused helper/relay/integration tests passed; the two integration
tests also passed after adding protected-config assertions. This code has not
been copied into the frozen, running public-eval bundle.
