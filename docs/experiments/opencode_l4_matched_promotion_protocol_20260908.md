# Matched L4 promotion protocol

## V3 control outcome and replacement decision

The native v3 run produced 23 records covering all 15 tasks, but this is terminal
harness coverage, not natural model completion. The bound audit
`opencode_l4_original_v3_stage_censoring_20260908.json` finds **all 15 initial
solver stages timed out at approximately 1,200 seconds**. Fourteen then timed
out in the approximately 600-second no-write rescue and one-second runtime
recovery. Only one task wrote a nonstub solver and passed training; 14 retained
the exact seeded stub. The saved submission scores 1/15 official task points.

This run remains a useful original-budget diagnostic on L4, but it cannot serve
as the strong original-code baseline for promotion. Do not freeze a success
threshold from its 1/15 result. The next control removes root/run wall-clock
cutoffs, preserves the original code-solving semantics and full output allowance,
and uses a fresh run ID with its changed timing policy explicit. Match the
subsequent RLM comparison on panel, seed, hardware, concurrency, startup regime,
and uncapped root/run timing. Record all remaining stage/step guardrails. The
original budgeted control remains separately available for deployment-budget
analysis; its records and scores are not overwritten.

The final threshold still requires an actual completed baseline. Greater runtime
under the uncapped control does not itself demonstrate a useful practical solver;
report absolute L4 points/hour and startup-inclusive latency alongside ratios.

### Scoped scheduling handoff

After v3 ended, the L4 owner explicitly acknowledged a split so preparation can
proceed concurrently. Root coordinates schedules and conclusions. `l4_original`
owns only the two-L4 9B repair/replacement; `results_audit` owns only the four-L4
uncapped original admission and launch. `dashboard_matrix` owns local registration
and observation after actual dispatch proof. Neither GPU worker may mutate the
other host. This supersedes the earlier single-worker ownership of both L4 hosts.

The reviewed replacement plan is
`eval_out/opencode_original_random15_l4_uncapped_codeonly_20260908/PLAN.json`.
The existing early-answer controller is reusable: the consumer publishes an
initial empty checkpoint before discovering queue work, so its readiness barrier
does not require generation to have started. The synthetic empty-queue lifecycle
receipt and 14 pipeline tests verify this; an earlier draft deadlock warning was
incorrect and has been removed. Runtime clock binding and actual dispatch remain
separate gates from this plan review.

### Successful uncapped dispatch and preflight correction

The replacement dispatched as
`opencode_original_random15_l4_uncapped_codeonly_20260908_retry3`, not the base
draft directory. Root independently verified controller 52594, proxy 52597,
consumer 52598, generation 52599 and model server 49880, with 12 model requests
running and three waiting at the observation. Dispatch is
1788856277.9269488 Unix seconds; model launch is 1788855640.2797163 and readiness
1788855752.4158251. Preserve the 112.14-second startup and 525.51-second setup gap.
The same conservative timing interpretation applies to this gap: it must not
manufacture a twofold benefit for a more tightly automated treatment.

### Provider interruption and additional launch checks

At 2026-09-08 08:40:52 UTC, the authenticated Vast API reported both owned
instances stopped, account credit zero and balance -0.0422799118 USD. The
read-only receipt is `eval_out/vast_l4_joint_stop_20260908/API_STATUS.json`.
Neither uncapped L4 run reached natural completion. The four-L4 control had
no available prediction checkpoint; this is missing performance evidence, not
a final zero score. The two-L4 training pilot preserved three terminal tasks
and two official-equivalent points. No matched half-time threshold can be
derived from either interruption. Preserve the disks and use an explicit new
run identity and measured clock for any clean timing rerun after funding.

The remaining pre-dispatch failures were a pre-created capture directory and
a doubled retry suffix in the panel-manifest path. The workspace controller
now checks the proxy's capture-directory ownership and the actual panel path's
existence and frozen-manifest binding before writing STARTED or accessing the
model server. Existing captures are preserved. These checks supplement the
explicit-seed validation; they do not change any frozen bundle or live policy.
Controller and streaming-proxy regression tests pass: 22 tests, including
preservation of existing capture evidence and rejection of the malformed retry
path before dispatch.

An earlier base-directory setup failed with `KeyError: seed` before generation.
Its records remain separate. Parser validation of generator arguments did not
cover the controller's top-level plan fields. The future workspace controller
now validates its full required plan shape before creating a run directory,
writing STARTED, or contacting the server. `--validate-only` checks the frozen
manifest and plan without accessing remote runtime paths. Seventeen focused
controller tests pass, including missing-seed ordering and a no-runtime-access
check; the actual frozen 9B bundle also passes this validation mode. This change
is future-only and was not copied into either active run.

## Original dispatch protocol (historical v3)

The next four-L4 original OpenCode control and subsequent RLM arm use the same
fixed public random15 panel (15 tasks, 23 queries; challenges SHA256
`d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0`),
generation seed 20260909, Qwen3.8-27B NVFP4, configured concurrency 15,
and matching server settings. Exact commands and runtime dependency hashes belong
in each dispatch receipt. The previous shell-read and bash-denied diagnostics are
excluded from the usual-control comparison.

The original policy retains its documented stage, rescue and global budgets;
report their exhaustion separately from natural finalization. A fresh measured
model startup is required for the next control because the attempted prefix-cache
reset returned 404. Prepare files and verify native tools before starting the
clock. Measure from that actual model launch through durable final submission,
including model readiness and launch overhead. Repeat the same cache/startup
regime for the paired RLM arm. Never carry a residual deadline from an older run.

Use the original control's final durable submission time to define the RLM
half-time threshold before launching the RLM arm. Preserve every immutable RLM
prediction checkpoint. Evaluate the latest checkpoint at or before that threshold;
do not choose the historically highest-scoring checkpoint. Missing answers count
as zero under official task-macro scoring, and multiple query records must not
be counted as separate tasks. Save top-1 and top-2, but the acceptance target is
at least 6.0 of 15 official top-2 points by the threshold. A later checkpoint
cannot repair a missed runtime target. Continued uncapped generation can still
provide a separately labeled diagnostic curve.

Only training verification and other predefined label-safe signals may select
candidates or allocate computation. Query scoring remains on the workstation;
no score, correctness flag or query solution is sent back to the solver host.
The run's final result is not selected by reading its query score curve.

PRoot for the original control versus Landlock for the new RLM arm is a runtime
difference that must be reported. That is an end-to-end solver-package comparison,
not an isolated estimate of recursive prompting's effect. Native glob, read,
write and shell execution must work in both packages; a broken dependency cannot
serve as the comparison baseline. Keep a separate accounting of configured task
concurrency, actual model requests, startup wall time, and incomplete token usage.

A success on the exploratory random15 panel is not final promotion. Freeze the
winning method and repeat original-versus-candidate measurement on the separate
reserved confirmation15, without learning on those tasks. The two-L4 9B
training-panel pilot does not establish either public-evaluation acceptance gate.

The confirmation manifest explicitly records prior evaluation of all 15 IDs;
it does not claim an historically untouched panel. Its selection excludes known
learning/collection exposure and was fixed without full120 scores. Treat it as a
prospectively reserved confirmation set. The exploratory random15 has six tasks
with known learning/collection/validation history; preserve the existing cohort
breakdown and do not describe the entire panel as clean weight-training holdout.
Unknown pretraining overlap remains unknown for both panels.

## Actual v3 control dispatch

The native control dispatched at 2026-09-08 07:24:55 UTC, with controller PID
37639 and server PID 35507. Root independently checked both live and all four
GPUs at 100 percent utilization. The exact command is retained in
`eval_out/opencode_original_random15_l4_native_tools_verified_20260908/DISPATCH_RECEIPT.json`
(argv SHA256 `ba5f2fa8829624508558107abed89e501e88c8e245f74745c621d2b2f8f686cb`).
It passes 3,153 remaining seconds from a 3,600-second startup-inclusive budget.

The clock receipt measures 240.06 seconds from model launch to readiness, then
30.67 seconds for non-ARC decode admission checks, then another 176.13 seconds
before dispatch. Keep that orchestration gap visible. The startup also compiled
a first-use FlashInfer kernel; a subsequent process may reuse that compilation.
Consequently, this control's full startup cannot alone justify a speedup claim
against a treatment with warmed compilation or tighter orchestration.

Before launching the treatment, freeze both the normal half-time threshold and
a conservative threshold equal to half the control's **generation-only** wall
time. A treatment satisfying the latter with its own full startup included
cannot obtain its claimed twofold advantage merely from this control's startup
and orchestration overhead. Otherwise, repeat a clean automated matched-startup
control before claiming the runtime target. Preserve policy-budget exhaustion
and any task truncations in either interpretation.

The repaired Vast image now supplies ripgrep for native glob and ninja for
FlashInfer JIT. Installing these during preparation is not proof that the Kaggle
offline package contains them. Before deployment, verify those runtime artifacts
and model/compiler dependencies from the packaged image with downloads disabled;
keep that offline admission check distinct from this live Vast score comparison.
