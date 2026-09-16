# ARC procedural skill audit and next comparison — September 14, 2026

This is a development protocol, not a scored result. The active Swift/vLLM run
and the two frozen repetition-guard runs remain unchanged.

## What the existing skill actually supplies

The installed `arc2-executable-induction` entrypoint (SHA-256
`89ec5776278e10185b36a8dc9950f379c0b82a0889575fdb84cf4fcba40c03e8`)
is 4,811 bytes, and its optional operator reference (SHA-256
`a3ddda63228c459d4082821f66c5951a9d10684a7e419c6b371c744eec0c45f1`)
is 2,790 bytes. The OpenCode evaluator does **not** load those files as a native
skill: `--arc2-agent-skill` injects a separate, embedded 2,530-character
`STRUCTURED_SYNTHESIS_REQUIREMENT` into the executable task prompt. It combines
output-constructor and object-relation guidance, a mandatory two-hypothesis
portfolio, a sixth-tool-call solver-write deadline, training-verifier repair,
and a post-fit ambiguity/metamorphic audit. Thus earlier A/B results estimate
the effect of that whole bundle under their old harness, not of skill retrieval
or any one technique.

The operator reference contains general representations and questions but also
specific motifs (rigid-footprint placement, cross-sectional rays, frames with
count slots, obstacle-aware paths). The [development report](luna_max_arc2_executable_induction_holdout8_20260829.md)
says it incorporated tactics from eight scored development tasks, including
`53fb4810`, which appears in the current exposed public30 diagnostic panel.
That makes this version useful for development, but it cannot be presented as
new-task confirmation without a content/task overlap audit. Do not copy a
task-specific solution, example board, or learned operator keyed to that task
into a confirmation solver's library.

## Prior matched evidence and limits

| Experiment | Control | Skill/process treatment | Interpretation |
| --- | ---: | ---: | --- |
| [Qwen3.8-27B/OpenCode disjoint8](qwen38_arc2_skill_v2_disjoint8_ab_20260829.md) | 0.5/8 official points; 1/13 exact queries | 2.5/8; 5/13 | One matched eight-task result; two treatment-only wins. Both arms used the six-step unchanged-stub harness gate and c4 concurrency, so it does not estimate current c15 score-time or isolate individual skill components. |
| [Luna-Max disjoint8](luna_max_arc2_skill_v1_disjoint8_ab_20260829.md) | 5.5/8; 10/13 | 4.5/8; 9/13 | One control-only win; the treatment's unsupported partial-object completion caused the observed regression. This is not an OpenCode inference comparison. |
| [WikiSkill validation8](qwen38_wikiskill_public_validation8_postmortem_20260830.md) | 7/8 | 7/8 | No additive score; worker time improved only 7.5%, below its 20% gate. The panel was too saturated to assess coverage gain. |

The full-budget c15/stripped trace audits show repeated diagnostic loops and
some useful late solver writes. In particular, the stripped `38007db0` rescue
had a late host-training-verified write after many repeated observations.
A mandatory six-tool-call cutoff and an unconditional instruction to force a
candidate are therefore separate interventions requiring their own score-time
evidence; neither should be smuggled into a compact-skill test.

## Proposed isolated treatment after the current queue

Use the same frozen 30-task/43-query continuous-admission baseline chosen from
the completed prompt/guard comparisons, with identical model, seed, serving,
concurrency, task order, budget, and verifier. Change only the following short
procedural addendum; retain ordinary Python and the baseline's stopping policy:

> Compare training input/output shapes and changed regions, then describe one
> shared transformation using color roles and object relations rather than
> fixed coordinates. Check an alternative rule against every training pair.
> Save and training-test a provisional `transform(grid)` when you have a
> coherent hypothesis. If it passes, remove branches unsupported by the
> demonstrations and check visible test-input structure conceptually for an
> unobserved regime. Let the host execute test inputs.

This wording has no task examples, no hard tool-call limit, and no hidden-test
feedback. The prepared `--compact-arc-skill` path appends exactly this
488-character/67-word addendum only in single-code mode; its SHA-256 is
`c540c9b23ccb0ce7238cf875015ebfbb1a0879d536441e0fd1734dcf527b1571`.
The frozen-plan launcher adds only that flag, and both evaluator and fallback
record the enabled state, version, and hash. The focused evaluator/launcher
suite passed 114 tests. This is **prepared, not dispatched or scored**. Inspect
the exact forwarded addendum and total request token count before interpreting
results. Compare first candidate/write time, agent
verifier calls, useful late writes, tokens, startup-inclusive top-2 curve,
completed/censored tasks, and regressions on previously solved tasks. Do not
promote on a single seed. A credible first signal is at least three additional
correct outputs at 3,600 charged seconds over the c15 repeat's 9/43, or nine
outputs by 2,879 seconds, followed by paired replication and trace audit.

Only after that isolated guidance comparison, test on-demand retrieval as a
separate factor. Freeze a library of concise generic procedures with source
provenance and exact hashes; retrieve at most a prespecified small subset from
training-only visible features, never task IDs or previous query outcomes.
Charge retrieval time and tokens to the run. Compare retrieved guidance with
the same compact-guidance arm, record whether the model actually read and used
it correctly, and audit negative transfer. A score effect is required; more
reads or persuasive prose alone is not success.
