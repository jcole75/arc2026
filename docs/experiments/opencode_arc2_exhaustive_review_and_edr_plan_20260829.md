# OpenCode for ARC-AGI-2: architecture review and revised evaluation

Date: 2026-08-29

## Executive conclusion

**Evidence update:** the original combined Explorer-Definer-Refiner Lite arm
tied its matched control at 3.0/8, and the prompt-off ablation regressed to
2.0/8. Neither produced a causally successful no-write rescue. These mechanisms
remain useful diagnostics, but they are **not** the current promotion candidate.
The revised candidate is a bounded adaptive two-pass policy: 900 seconds of
medium/tool-first executable work, followed only on a training-verifier failure
or structural candidate hole by at most 900 seconds of xhigh code-only work.
It preserves every usable first candidate and uses the escalation to fill or
upgrade the second slot. Total per-task generation remains no greater than the
best 1,800-second xhigh control.

The current system is compute-inefficient because its dominant failure is candidate
generation, not candidate selection. It already has a strong safety and execution contract:
one task-grouped `transform(grid)`, immutable train-only verification, prompt-only test inputs,
host-side test execution, and an isolated Bubblewrap sandbox. The weak point is the agent loop:
the prompt provides little ARC-specific search structure, `tests.py` returns only `MISMATCH`,
and an xhigh agent can consume 30K-32K output tokens or 3,000 seconds without ever replacing
the seeded solver stub. The post-run second-candidate path cannot recover this because it receives
one second and the code-only submission normally leaves attempt 2 empty.

The recommended next protocol is **Explorer-Definer-Refiner Lite**:

1. Ground the task in changed cells, shapes, colors, objects, symmetries, and relative geometry.
2. Consider at least two rule families and reject those that fail any demonstration.
3. Commit a provisional shared solver by tool call six.
4. Refine it using bounded, training-only shape/cell-accuracy/mismatch diagnostics.
5. If the solver remains untouched after ten turns, resume the same session with a short
   commit-now rescue rather than letting the original chain consume the full task budget.
6. Stop immediately on an immutable training pass; execute test inputs only after the agent ends.

This is deliberately smaller than a full multi-agent architecture. The prompt
and verifier experiments test its constituent mechanisms, while the adaptive
policy applies the compute-allocation lesson: cheap verified success stops;
failed or structurally incomplete work receives the expensive second pass.
Both retain a single task-grouped `transform(grid)` contract and strict
test-label isolation.

## Revised online policy after the first ablations

1. Admit whole tasks using the existing label-free visible-size SJF order.
2. Run a medium, tool-first pass for at most 900 seconds and 12 agent turns.
3. Check only protocol evidence, visible-grid candidate validity, and the
   demonstration-only training verifier. Hidden test correctness is never used
   for routing.
4. If the task is training-verified and all requested slots are usable, stop.
5. If training fails or a requested candidate is missing, invalid, a placeholder,
   a copy of the input, or a duplicate, preserve the usable medium primary and
   run one xhigh code-only pass for at most 900 seconds.
6. Publish the xhigh candidate into the unresolved or second slot without
   erasing a valid primary if the fallback fails.
7. Keep the combined ceiling at 1,800 seconds per task, checkpoint after every
   completed task group, and rank protocols by official solves/hour first and
   terminal official coverage second.

This policy is implemented and covered by task-atomic tests, but remains
experimental until the fixed eight-task GH200 canary completes. Production and
Kaggle defaults remain unchanged meanwhile.

## What the current implementation actually does

The production path spans:

- `scripts/run_nvarc_opencode_fallback.py`: task selection, concurrency, checkpointing, merge.
- `scripts/eval_opencode_precommit_reconcile_arc2.py`: prompts, agent stages, immutable fixtures,
  task-grouped host execution, candidate finalization, audit records.
- `src/modules/opencode_arc_runner.py`: workspace construction, OpenCode provider config,
  Bubblewrap/PRoot execution, event capture, step caps, stable-solver watcher.

Current Phase-2 experiments use one shared Python function per task. All demonstrations and test
inputs appear in the initial model context, but in strict mode only demonstration pairs are written
to `arc_data.json`. `tests.py` executes the solver on demonstrations only. Protected workspace files
are snapshotted outside the agent mount, restored before host execution, and hash-checked. The host
then applies the final solver to every test input. This is a sound evaluation contract and should be
retained.

The active high-compute configuration is xhigh reasoning, 65K context, 30K-32K output, concurrency
8, a 1,800-3,000 second task stage, training-pass early stop, and a one-second runtime-recovery path.
It makes only one code candidate. Therefore official top-2 normally equals top-1.

## Empirical failure analysis

Two independently archived 15-task controls expose the key behavior:

| Run | Official | Exact tasks | Wall | Error queries |
| --- | ---: | ---: | ---: | ---: |
| 32K output / 3,000 s | 3.5/15 | 3 | 6,006.71 s | 12 |
| 30K output / 3,000 s | 4.0/15 | 3 | 3,709.29 s | 5 |
| 32K output / 1,800 s | 5.0/15 | 5 | 3,606.74 s | 15 |

The 32K run left the original `NotImplementedError` stub on six tasks:
`2d0172a1`, `332f06d7`, `88bcf3b4`, `b6f77b65`, `dd6b8c4b`, and `e12f9a14`.
Those six tasks alone consumed roughly five concurrent task-hours without producing executable
candidate code. The 30K replicate wrote solvers for four of those six and earned 2.5 task-macro
points among them, demonstrating that the tasks were not uniformly beyond the model; generation
trajectory and time allocation mattered.

The two runs were complementary. On the frozen eight-task diagnostic panel, the 32K run scored
2.0 points while the 30K run scored 3.5. Both solved `8f215267`; 32K alone solved `53fb4810`, while
30K solved `332f06d7`, `dd6b8c4b`, and half of `2d0172a1`. This argues for controlled diversity or
adaptive re-exploration eventually, but it does not justify paying for two full xhigh rollouts while
the notebook cannot cover the task set once.

The later 1,800-second control improved the full arm to 5.0/15 and about 4.99 points/hour. On the
same eight-task panel it scored 3.0/8, with three full solves and five untouched stubs. This is the
strongest full-arm throughput result and confirms that extending every task from 1,800 to 3,000
seconds is counterproductive. The revised run therefore keeps the 1,800-second primary ceiling and
spends extra time only on the conditional no-write rescue.

Trace inspection also shows that successful solvers appear anywhere from the first few tool calls
to late in a run. A hard universal low step cap would discard real successes. The correct intervention
is conditional: cap only the still-untouched stub, preserve any concrete solver, and apply a focused
rescue to the no-write state.

## Related published approaches and applicable lessons

### ARC Prize 2025

The official 2025 technical report identifies the **refinement loop**—iterative per-task optimization
using feedback—as the defining theme of the year. It reports the 24% private winner and distinguishes
program-space, application-layer, and weight-space refinement. This strongly supports improving our
verified edit-test-refine loop rather than only increasing raw token budgets.

Source: <https://arxiv.org/abs/2601.10904>

The official results describe NVARC as a synthetic-data-driven ensemble of an improved ARChitects-style
TTT model and TRM components; ARChitects used recursive masked-diffusion refinement and
perspective-based scoring; MindsAI combined TTT and augmentation engineering. These are valuable
ensemble complements, but most mechanisms do not directly improve the OpenCode branch's immediate
candidate-per-hour bottleneck.

The same official analysis reports Poetiq's Gemini 3 Pro refinement at 54% on ARC-AGI-2 at
$30/task. That is a useful accuracy/refinement reference point, but its cost and hosted-model
setting do not make it an immediate low-cost OpenCode/L4 recipe.

Source: <https://arcprize.org/blog/arc-prize-2025-results-analysis>

### NVARC and ARChitects

NVARC combines a multi-stage synthetic data pipeline, an improved ARChitects component, and TRM.
Its public repository lists 103K synthetic puzzles and 3.2M augmented puzzles. The lesson for this
branch is that reusable ARC priors matter, but weight training and augmentation belong in the OPSD/SFT
track, not inside a supposedly pure OpenCode harness comparison.

Source: <https://github.com/ylamidon/kaggle-2025-arc-agi-2-nvarc>

The ARChitects lineage uses candidate search, augmentation/perspective agreement, and refinement.
Its 2025 result reinforces the value of transformation-equivariant evidence for neural grid models.
For Python program synthesis, AIRV-style rotations can later create independent rule proposals, but
only after one rollout becomes cheap enough to cover the workload.

Source: <https://github.com/LambdaLabsML/ARC2025_Solution_by_the_ARChitects>

### Explorer-Definer and reflective orchestration

The recent Explorer-Definer paper separates pattern discovery from executable transformation
synthesis and adds adaptive re-exploration when hypotheses fail. On ARC-AGI-1 it reports that
training-pair selection captures about 95% of the generated candidate ceiling and that increasing
upstream diversity helps more than increasing downstream definers. Its results are not directly
transferable to our model or ARC-AGI-2, but its generation-bound diagnosis matches our traces.

Source: <https://arxiv.org/abs/2607.06764>

We adopt the separation cognitively within one prompt and use a conditional rescue. We do not adopt
five explorers plus multiple definers because that would reduce task coverage under the Kaggle wall
clock.

### Evolutionary Python program synthesis

The efficient evolutionary program-synthesis implementation ranks programs first by exact
demonstrations and then by mean cell accuracy, while retaining useful programs in a growing library.
The most immediately transferable mechanism is its graded feedback: exact-only `MISMATCH` throws
away information already available from demonstration labels. Our revised verifier therefore reports
shape and bounded cell-level differences without revealing or executing test labels.

Source: <https://github.com/epang080516/arc_agi>

SOAR likewise samples and refines candidate programs, then learns from successes and hindsight-
relabelled failures. This supports the separate OPSD/SFT priority and later training on our own
audited traces, but SOAR's thousands-of-programs search is too expensive for the current notebook.

Source: <https://github.com/flowersteam/SOAR>

CodeIt alternates program sampling/hindsight relabeling with prioritized replay, addressing sparse
program-synthesis rewards. Again, it motivates OPSD/SFT on trace outcomes rather than a larger online
search tree in this immediate evaluation.

Source: <https://github.com/Qualcomm-AI-research/codeit>

### Frontier multi-agent harnesses

ARCgentica runs two independent attempts and allows each root agent to spawn subagents. Its README
self-reports 85.28% on the ARC-AGI-2 public evaluation with Opus 4.6, about 1,512 mean seconds and
2.6 agents per task; the repository notes that only the first two successful attempts are used. The
same quick-start uses `sandbox-mode='no_sandbox'` and describes agents evaluating programs on test
inputs, so that score is not protocol-comparable to our prompt-only, host-only test execution. That
quality/cost regime is informative but incompatible with our need to traverse far more tasks on four
L4s. We borrow its object/hypothesis/generalization discipline, not its full branching factor.

Source: <https://github.com/symbolica-ai/arcgentica>

ARCANA proposes perception, hypothesis, symbolic execution, and reflection agents for ARC-AGI-2.
It is a very recent preprint and its claims should be treated as provisional. Its decomposition is
directionally consistent with the lower-cost mechanisms selected here.

Source: <https://arxiv.org/abs/2607.09059>

## Revised protocol implemented

The following experimental flags are now implemented with defaults off:

- `--structured-synthesis-prompt`
- `--detailed-training-feedback`
- `--no-write-rescue-timeout`
- `--no-write-rescue-variant`
- `--no-write-rescue-max-steps`

The detailed verifier reports expected and actual shape, cell match count, accuracy, and at most 12
`[row, column, expected, actual]` differences per failed demonstration. It never loads test inputs.

The no-write rescue resumes the same OpenCode session only when `solver.py` is still the seeded stub.
It explicitly requires a concrete edit on the first edit-capable tool call and is independently
bounded in time and turns. Solvers already written by the primary stage are never discarded or
restarted by this feature.

Focused tests cover CLI defaults, prompt behavior, bounded training-only feedback, session resumption,
variant/step overrides, candidate preservation, task-atomic routing, and the notebook command contract.
The three core adaptive runner/notebook test files passed 93 tests; the broader
focused harness suite is also run before staging a remote bundle.

## Preregistered first evaluation

Plan: `docs/experiments/qwen38_opencode_edr_richfeedback_rescue_holdout8_plan_20260829.json`

The frozen panel contains the six recent no-write failures plus two positive controls:

`2d0172a1,332f06d7,53fb4810,88bcf3b4,8f215267,b6f77b65,dd6b8c4b,e12f9a14`

Configuration:

- Qwen3.8-27B NVFP4, xhigh, 65K context, 32K output, concurrency 8.
- 1,800-second primary stage; untouched-stub cap at ten completed turns.
- Structured synthesis and rich train-only feedback enabled.
- 600-second xhigh no-write rescue, maximum eight completed turns.
- One-second ordinary runtime recovery and final direct fallback, so this test isolates the new
  generation path rather than paying for unrelated fallback machinery.
- Prompt-only test inputs, immutable protected fixtures, isolated Bubblewrap, host-only execution.

Promotion requires at least 3.5/8 official task-macro points, at least three fully solved tasks,
no more than one untouched solver, at least one successful rescue, zero forbidden executions, and
at least a 10% solves-per-hour improvement over the best matched control. Passing earns a 15-task
confirmation. Failing triggers prompt/feedback/rescue ablations; it does not justify a broader run.

## First evaluation result and immediate handoff

The eight-task rich-feedback/rescue arm completed at **3.0/8 official top-1 =
top-2 = strict**, with three exact tasks (`332f06d7`, `8f215267`, and
`dd6b8c4b`) in 1,833.26 seconds of orchestrator wall time. The matched
1,800-second Phase-2 control also scored 3.0/8, solving `332f06d7`,
`53fb4810`, and `dd6b8c4b`. The new protocol therefore exchanged one exact
task for another, did not improve aggregate coverage, and was slightly slower.
No no-write rescue was causally successful. The run failed the preregistered
3.5/8 score, rescue, and solves-per-hour gates, so it was not promoted to a
15-task confirmation.

The completed archive passed the hardened label-safety audit: all eight
workspaces and preflights were present, all tasks used prompt-only test inputs,
the runtime tool hashes were clean, there were zero successful forbidden
accesses, and all recorded tool calls were independently scanned. This makes
the tied result usable as negative evidence rather than an ambiguous harness
failure.

Following the preregistered ablation path, GH200A ran a matched eight-task arm
with `structured_synthesis_prompt=false` while retaining detailed training-only
feedback and the conditional no-write rescue. It regressed to **2.0/8 official
= strict**, exactly solving only `8f215267` and `dd6b8c4b`, with ten error
queries in 2,009.27 seconds. Removing the structured prompt therefore did not
improve code commitment or throughput on this panel.

GH200A then switched to the paired rescue-off arm: structured synthesis and
rich feedback are restored, and only `no_write_rescue_timeout` changes from 600
seconds to zero. This measures whether the rescue added useful coverage or only
wall time. GH200B separately switched from the terminal 30K/3,000-second arm to
the preregistered 40-step-cap 15-task arm. Both GPUs remain occupied while the
adaptive medium-to-xhigh policy is reviewed and tested.

Separately, the one-step OPSD merged-adapter evaluation completed before this
handoff. It preserved the reference dev8 quality (two exact tasks and three
exact query rows), ran in 1,003.56 evaluation seconds / 1,053.92 end-to-end
seconds, and generated at 21.50 tokens/s, a measured 1.9622x speedup over the
unmerged path. This is a runtime/integration pass, not yet evidence that OPSD
adds ARC coverage; the next notebook decision must keep those two claims
separate.

The complete cumulative OPSD screen establishes an early gain, but it does not
resolve the training-step question. The unadapted model fully solved 1/8 tasks
(two exact query rows). One and three updates each fully solved 2/8 tasks (three
exact query rows), while ten updates returned to 1/8 fully solved despite
retaining three exact rows on different partial tasks. The ten-update model also
changed which query rows it solved, so this is not simple monotonic forgetting.
Evaluation is deterministic greedy decoding, but the on-policy training
trajectory is stochastic and this is only one seed on eight tasks. Consequently
the apparent dip at ten may be trajectory noise or a temporary point on a
non-monotonic curve; neither one update nor ten updates is a justified optimum.

The follow-up freezes checkpoints at 5, 15, and 50 updates and repeats the
training trajectory with two independent preregistered seeds while retaining
the identical task-disjoint dev8 and deterministic scorer. The step count will
be selected by paired aggregate full-task coverage first, exact query rows
second, and training-plus-merged-evaluation time third. If the two seeds rank
the checkpoints differently, no winner will be declared: a third seed (and a
25-update checkpoint only if the observed curve brackets a peak) becomes the
predeclared tie-breaker. The existing one-update merged result remains valid
evidence of a nearly 2x inference speedup, but it is not a quality-selection
result. Direct-grid dev evidence also does not yet prove that an adapter
improves the OpenCode program-synthesis branch or hidden Kaggle score.

## Deferred ideas

- Two independent AIRV/code rollouts and a verified attempt-2 candidate, after single-pass coverage
  fits the notebook wall clock.
- A true two-call Explorer/Definer split, if the one-call structured prompt helps but remains
  generation-bound.
- A protected generic ARC probe module, only after measuring whether the model's throwaway analysis
  scripts materially dominate early tool time.
- Training on audited OpenCode traces via OPSD/SFT, with failure-aware or hindsight objectives.
- A cell-accuracy-guided program library or cross-task retrieval system, evaluated on a disjoint
  panel to avoid contaminating comparison tasks.
