# OpenCode research direction review — 2026-09-07

Latest measured update (17:52 UTC): the matched seed20260907 pair finished at
4/15 original versus 1.5/15 pseudocode, both in approximately 21–22 minutes.
Seed20260908 is now running with unchanged policies and live host-side scoring.
The L4 regression run delivered no solver implementations; its full archive was
saved and the rental released. See the
[paired results and training-signal audit](opencode_paired_seed_results_20260907.md)
for exact clocks, provenance, and the workstation outage that interrupted local
monitoring. Entries further below describing those jobs as live are historical.

The underlying idea remains worthwhile: infer a rule, compile it into a general
program, verify against visible demonstrations, and allocate additional samples
where they improve the two submitted answers. The current allocation of research
effort is not well matched to competition performance. We have both a candidate
delivery problem on L4 and a generalization problem on harder ARC tasks. More
training or more concurrent samples alone has not resolved either.

This review proposes a revised research program; it does not claim a new solver
result or completion of the active goal.

## What the evidence supports

| Evidence | Observation | Interpretation |
| --- | --- | --- |
| Standalone Kaggle submissions, API refreshed September 7 | v20 **5.00**, v24 **2.50**, both COMPLETE | These are actual leaderboard scores. The reported 2.20 is not matched by the API receipt. |
| Four-task actual-L4 v23 smoke | All four attempts reached the 1,200-second ceiling; 12–16 tool calls each, zero writes, unchanged solver stubs | The agents kept reading/analyzing instead of implementing. Bash worked; a broken write operation was not demonstrated because none was attempted. |
| v24 visible execution | Servers ready at 257.8 seconds; a 3,600-second retry reserve squeezed the short visible first pass to one second; zero completed records | A scheduling defect, not 24 minutes of model startup. Passing a submission-format gate was insufficient evidence to promote the solver. |
| Pseudocode-seeded v3, reused public-training panel | **14/16** in **856.6 seconds**, versus original **14/16** in **2,356.0 seconds** | A real improvement on that panel, with concurrency changed from 4 to 16. It did not establish competition transfer. |
| Frozen v3 public-evaluation sweep, 90 tasks | Seeds **13/90** and **10.67/90**; historical two-seed union **18/90** | Generalization remains weak; a historical union is not a measured fixed-budget ensemble run. |
| Frozen v3.1 holdout30 | **1/30** | Strong evidence against extrapolating the easy-panel 87.5% result. This panel has already been evaluated and is not pristine. |
| Later executed digits/punctuation candidate, iteration eval15 | **4/15** in **1,329.8 seconds** against the usual control's **6/15** in **2,776.9 seconds** | Passed the half-time gate but missed the 40% score gate. One encouraging small-panel run, not broad transfer evidence. |
| 9B concurrency diagnostic, 462-second useful cutoff | At 120 concurrent samples, base completed zero and SFT checkpoints completed three each; at 32, base completed nine | Admission capacity is not useful throughput. This does not establish the best L4 concurrency. |
| Old 27B hard-support GRPO comparison | Base **2/15**, adapter **1/15**, but different serving limits/cache/LoRA configuration | Held-out demonstration folds, not original ARC evaluation queries. No clean estimate of an adapter effect; both attempted all 15 tasks. |
| Stage-aligned 27B GRPO and matched controls, all frozen September 7 | Base, full adapter, and pseudocode-only adapter each **1/15**, about **629 seconds**; respectively 28, 23, and 22 completed attempts | Actual recorded routing and serving settings were checked. One matched seed shows no score improvement; these are held-out demonstration folds, not original evaluation queries. |
| Fixed-failure replay on 14 unresolved support-fold tasks | Fresh induction, no-thinking repair, and 4K-thinking repair each recovered **0/14** training-verified programs; **42/42** jobs completed, **547,446** total tokens | Seven thinking repairs were malformed, mostly at the 8,192-token total ceiling. This constrains the tested budgeted policies, not the potential of repair with adequate output space. Shared-server latency is not isolated throughput. |
| Matched repair output-budget comparison on the same 14 failures | Both 8,192- and 12,288-token ceilings recovered **0/14**; respectively **4/14** and **7/14** malformed; **151,042** and **190,692** total tokens | Raising the ceiling alone did not improve code delivery and cost 26.3% more tokens. This is training-recovery evidence, not public-evaluation accuracy; shared-server latency is descriptive. |
| Separate code handoff using the completed 8K repair analyses | **14/14** extractable programs, including all four previously malformed outputs; **0/14** training recoveries; **180,377** added tokens (**331,419** including the inherited first pass) | The handoff repaired output delivery but did not repair the inferred rules. Do not promote it as a solve-quality improvement. |

Scores above are official-equivalent task-macro points where locally evaluated;
they are not Kaggle leaderboard scores. The public-evaluation sweep summaries
were reread from the frozen 8T archives during this review. The L4 smoke and
v24 visible run are distinct executions with different startup behavior.
The fixed-failure replay reports training recovery only, with no query score.
See its [output-delivery audit](/home/jcole75/arc2026/docs/experiments/opencode_failure_replay14_malformed_audit_20260907.md).
The subsequent [matched budget comparison](/home/jcole75/arc2026/docs/experiments/opencode_failure_replay_budget_compare14_20260907.md)
does not support a larger output ceiling on its own.

Sources: [Kaggle API receipt](/home/jcole75/arc2026/eval_out/opencode_kaggle_score_audit_20260907.json),
[actual-L4 gate](/home/jcole75/arc2026/eval_out/qwen38_kaggle_v23_visible_l4_smoke_20260831/ACTUAL_L4_GATE.json),
[L4 execution and scheduling audit](/home/jcole75/arc2026/docs/experiments/opencode_kaggle_execution_audit_20260907.md),
[submission record](/home/jcole75/arc2026/docs/experiments/opencode_v23_kaggle_submission_20260906.md),
[experiment history](/home/jcole75/arc2026/docs/experiments/arc_relaxed_pseudocode_optimization_20260906.md),
[archived v3 eval batch 1](/media/jcole75/8T/arc2026-runs/arc-pseudocode-optimization-20260906/seededeval/summary.json),
[archived holdout half 1](/media/jcole75/8T/arc2026-runs/arc-pseudocode-optimization-20260906/seededholdout1/summary.json),
[archived holdout half 2](/media/jcole75/8T/arc2026-runs/arc-pseudocode-optimization-20260906/seededholdout2/summary.json).

## Change the research method

1. **Use fixed-budget official top-2 as the primary metric.** Report points per
   startup-inclusive elapsed hour, actual GPU count/type, and points per charged
   GPU-hour alongside it. Four L4 GPU-hours are not interchangeable with four
   GH200 GPU-hours. Include every scheduled task in the score denominator. Record
   candidate-publication time and final teardown time separately.
2. **Track the entire attempt funnel.** For each task and sample: queued,
   admitted, first response, first executable program, demonstration-verified,
   published, timed out, and cancelled. Log time/tokens spent in each stage,
   including abandoned work where available. Distinguish placeholders from model
   predictions and selected records from all attempted tasks. Freeze snapshots so
   the host can measure score at successive deadlines without backdating a final
   score or feeding correctness back to the scheduler.
3. **Compare one factor at a time against a matched control.** Fix model weights,
   quantization, server limits, cache state, panel, seed, prompt, wall budget, and
   cancellation behavior except for the factor being tested. A concurrency
   comparison intentionally changes concurrency; a GRPO comparison should not.
   The deployed combined policy must run within the budget; adding historical
   solve sets does not demonstrate a feasible ensemble.
4. **Keep 15-task iterations, but change what counts as evidence.** Start with one
   size-stratified panel, then test promising candidates on two disjoint panels
   with paired seeds. Report all panels, pooled points, and paired per-task changes.
   One task changes a 15-task score by 6.7 percentage points; a single such swing
   should trigger replication, not a large automatic sweep or a broad rejection
   of an entire method.
5. **Make split history explicit.** Training examples and validation tasks must
   be disjoint by task and content. Support folds from one ARC task stay in the
   same partition. Development on public evaluation is legitimate if declared,
   but previously inspected evaluation panels cannot be called untouched.
   Public-evaluation query outputs remain unavailable to inference and training.
   Final confirmation needs a policy frozen before scoring; hidden Kaggle scoring
   provides a separate external test.
6. **Require an executable end-to-end smoke before a large queue.** Verify the
   staged runtime, prompt template, adapter routing, full output, verifier,
   cancellation, and scoring path. Do not promote a notebook based solely on
   valid JSON with all required task IDs. Preserve setup failures separately
   rather than silently counting them as model-quality experiments.

## Priorities, in order

**First: produce useful candidates promptly on the actual deployment stack.**
Fix the visible/hidden budget split first: a retry reserve must fit the actual
remaining run budget and preserve time for a useful first pass. The demonstrated
visible-mode defect does not establish the behavior of the 12-hour scored rerun.
Keep 27B as the current quality control. Compare original OpenCode with a simple
pseudocode-to-code candidate path under identical L4 conditions. Retain useful
reasoning, but move candidate creation into an observable process boundary and
checkpoint the best executable program before optional repair. Additional time
should buy a measured improvement, not an unchanged draft or an abandoned HTTP
generation. Profile cold startup separately. Keep each visible Kaggle experiment
within the user's 30-minute limit and reserve time for real completed attempts.

Then measure concurrency on useful completed candidates per second, rather than
number of requests in flight. GH200 runs can develop and debug policies; actual
L4 measurements must decide serving topology, quantization, and deployment time
limits. Short tests should span task sizes, including a known solvable regression
case; they do not substitute for a full-set score claim.

The first architecture comparison should stay small: original OpenCode, one
reasoning-to-code response, and pseudocode followed by a code response. Score
their executable programs using the same verifier and budget. A direct code
response avoids an agent's repeated file-navigation tool calls; whether it
retains sufficient induction quality is the experiment. Do not impose another
arbitrary one-step handoff: the prior four-task experiment lost two task-macro
points while saving only about 16% elapsed time.

**Second: allocate the remaining budget by incremental solve yield.**
Measure the value of one repair versus a fresh independent hypothesis versus an
AIRV view. The current residual AIRV variant previously added no verified
candidate in 47 attempts, so keeping every slot busy with it is not established
progress. Route using visible features, demonstration fit, disagreements,
program changes, and elapsed time. No task IDs or query correctness enter the
router. Preserve at most two distinct, evidence-ranked answers. A separate
model difficulty-screening call must repay its own cost before becoming part of
the default pipeline. Continue encoding experiments only after the candidate
path is efficient enough for their extra diversity to matter.

**Third: resume training as a controlled experiment once its interface is sound.**
Do not reject GRPO as a method from these small runs. The current recipe has
specific limitations: frozen rather than refreshed rollouts, NVFP4 generation
versus NF4 training log probabilities, sparse or background-dominated rewards,
truncated training sequences, and credit concentrated in reasoning rather than
the final rule. Small reported KL does not measure the rollout/training mismatch.
Standard GRPO explicitly samples from the evolving policy; TRL also documents
importance-sampling correction for vLLM/training mismatches. These are design
issues to audit before interpreting more optimizer steps as more useful RL.
See the [official GRPO documentation](https://huggingface.co/docs/trl/v0.27.2/grpo_trainer).

The matched base and pseudocode-only adapter controls are now complete, and all
three configurations scored 1/15. The full adapter completed 23 attempts versus
28 for base; the stage-only arm completed 22. No configuration earns promotion
from this one seed. The larger balanced-reward sweep remains held while the
reward and candidate-generation interfaces are reviewed. Prefer task-disjoint support-fold
exact reward; dense reward is auxiliary and must show correlation with exact
generalization. Mix difficult tasks with tasks on which the teacher produces
both correct and incorrect candidates: selecting only the hardest tasks can
remove the comparative reward signal. Refresh rollouts as the policy changes
and measure held-out exact yield, rather than treating optimizer step count as
evidence of useful learning. Use only justified metamorphic checks, not assumed universal
rotation/color equivariance of a fixed program.

For 27B-to-9B distillation, curate a compact inferred rule, executable program,
and useful verifier correction from difficult, task-disjoint examples. Remove
prompt echoes and obsolete instructions from targets, retain reasoning that
actually supports induction, and match training/inference templates. Measure
exact solve transfer and latency. More samples, shorter responses, or lower
training loss are not sufficient. Keep 9B as a bounded cost-reduction hypothesis;
it has not earned promotion as the default solver.

## Proposed goals

The recorded active goal remains 87.5% on public evaluation at half runtime.
That threshold came from the easy training panel and has not transferred.
Keep it as the longer-term objective; use the user's later 40% iteration target
as the next measurable milestone:

> Build a label-safe OpenCode solver that reaches at least 40% official-equivalent
> top-2 on representative 15-task ARC-AGI-2 public-evaluation panels, in at most
> half the startup-inclusive time of a matched original OpenCode control. Require
> paired confirmation across panels, then validate the frozen implementation on
> four L4s and improve the standalone Kaggle score beyond 5.00. Optimize additional
> unique solves per unit of actual deployment time while preserving complete
> evidence of attempts, predictions, scoring, cost, and failures.

The sequence should be: reliable candidate delivery and measured L4 throughput;
then a reproducible improvement over the matched baseline; then 6/15 within half
time on the iteration panel and independent-panel confirmation; then a scored
Kaggle improvement. Do not expand to all 120 tasks during routine iteration.
Do not claim 40% whole-evaluation performance from one successful 15-task panel.

## Work state at this review

Current update at 16:04 UTC: the GH200 and Vast L4s are doing independent work.
The GH200 is running original structured OpenCode on the frozen public-eval15
panel at concurrency 15, followed by an already prepared single v3 arm. Both use
digits, seed 20260907, Qwen3.8-27B NVFP4, runtime v50, and separate 1,380-second
startup-inclusive budgets. The exact historical server has a 262,144-token
maximum model length while the harness uses a 65,536-token context setting;
this differs from the recent 65K-server repair diagnostics and is recorded.
Both policies were frozen before scoring. The user requires incremental scores,
so completed task records may be scored on the local host for the dashboard;
generation and the queued policy receive no labels or scoring feedback. The
second arm's internal key remains `v3_punctuation` but its actual encoding is
digits; display and interpretation must follow the recorded setting.

The live GH200 root is
`/lambda/nfs/east-3/arc2026-drm/runs/opencode_eval15_original_v3_single_replication_20260907_run2`.
Original inference was confirmed at 16:01:45 UTC. The
[comparison provenance note](/home/jcole75/arc2026/docs/experiments/opencode_eval15_comparison_ready_20260907.md)
documents why the historical c4 6/15 reference and c30 dual-policy 4/15 result
are not a one-factor comparison. The next arm runs sequentially, not as another
joint ensemble under a shared deadline.

Vast retry4 began at 15:49:38 UTC on the same rental. Its actual OpenCode task
queue started at 15:52:32 UTC, and all four GPUs were at 99% utilization at
15:54:25 UTC. The preceding retry3 exposed a deployment-only path error:
the sandbox drops root to `nobody`, which could not traverse `/root` to execute
the copied OpenCode binary. The corrected launcher binds the identical binary
from the accessible bundle and now checks execution through the actual PRoot
harness before GPU startup. Earlier retries also exposed unsupported flags and
an incompatible panel manifest protocol. The current gate exercises the real
fallback's task selection/checkpoint path with the original allowed-task IDs.
All failed setup records remain archived and do not count as solver results.
The absolute rental shutdown is 16:51:33 UTC; the observer preserves the instance
between debug attempts and keeps the hard deadline active.

The scheduling correction is operational as well as methodological: one worker
owns the GH200 experiment queue, another prepares the following comparison,
and the L4 observer/dashboard runs independently. Prepare the next experiment
while a current experiment runs, rather than leaving the GH200 idle throughout
L4 environment debugging.

Current update at 15:25 UTC: all three stage-aligned controls, the 42-job failure
replay, and the 28-job matched repair-budget comparison are complete and archived.
The larger balanced GRPO sweep remains held. The user authorized actual L4
rentals on Vast; instance 50170304 has four L4s at $1.33185185/hour and a bounded
lifetime. Its model and frozen llama.cpp/OpenCode/PRoot runtime are ready.
The first rental failed a launcher checksum gate and was archived and released
without inference. The replacement rental loaded four replicas, but its first
attempt failed before inference because the historical fallback parser rejected
two modern flags. Neither setup failure is a model-quality result.

The corrected attempt now has an exact-argument CPU preflight and a declared,
surgical prompt-only query-input backport. Its real CPU verifier test confirms
training-only workspace data, query inputs in the prompt, and explicit host-side
query execution after the agent. This is a change to the portable Vast bundle,
not a claim that the generated Kaggle notebook has identical query handling.
The next run uses the same rental and a separate archive. It remains a reused
four-task execution regression panel, not representative public-eval validation.
No new Kaggle submission has been made. Earlier work-state entries below are
historical and retain the sequence of the audit.

At 13:21 UTC, the current stage-aligned 27B optimizer had completed 27/32 groups
and remained active on GH200. Its frozen validation waits for training, followed
by the newly queued serving-matched unadapted control. The full balanced sweep
is explicitly held, not running. The dashboard reflects that queue and hold.
No new Kaggle submission was made during this review.

Update at 13:55 UTC: the optimizer completed 32/32 updates over 128 frozen
rollouts in 8,758.8 seconds. The adapter validation has been archived and scored
host-side: 1/15 in 629.2 seconds. The matched-base control follows it; the
stage-only adapter ablation is queued after that control. All three policies
were frozen before the current adapter result was scored. The balanced sweep
remains held. Neither support-fold results nor optimizer step counts satisfy
the official-evaluation goal.

The short-visible-run budget calculation has been fixed locally and tested
against the emitted notebook code. A separate CPU reproduction with the frozen
Kaggle OpenCode/PRoot binaries found native file-tool incompatibilities. The
corrected policy passed an actual existing-file read/write probe and is now
embedded surgically in the local v24 notebook. The probe uses a fake local model
endpoint; it proves tool compatibility, not real-model ARC solving.
Neither change has been pushed to Kaggle or measured for score yet.

Dashboard checks now read the actual GRPO arm directory names and the completed
optimizer receipt correctly. A separate publication observer failed because
`900>` was parsed as shell file-descriptor redirection, leaving `--max-seconds`
without its argument. This does not invalidate the final frozen score, but the
missing score-versus-time snapshots cannot be reconstructed or claimed. Future
observation must record its actual start and any missing early interval.
An independent observer is now recording the matched-base run, with its actual
late launch preserved; another helper waits to observe the stage-only run.
The frozen generation scripts were preserved. Verification passed 77 runtime,
probe, dashboard and comparison tests (one skipped), plus 14 notebook-builder
tests; dashboard JavaScript syntax and its live API also passed. Browser visual
inspection was unavailable, so these are API and source checks.

Details: [GRPO control audit](/home/jcole75/arc2026/docs/experiments/opencode_grpo_control_audit_20260907.md),
[matched-control plan](/home/jcole75/arc2026/eval_out/arc2_eval_support_fold_hard15_stagealigned_matched_base27_v1_20260907/PLAN.json),
[research hold](/home/jcole75/arc2026/eval_out/qwen38_27b_stage_aligned_balanced_grpo_train_v1_20260907/RESEARCH_HOLD.json),
[solve-time audit](/home/jcole75/arc2026/docs/experiments/opencode_solve_time_audit_20260907.md).
