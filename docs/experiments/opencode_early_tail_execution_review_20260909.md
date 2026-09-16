# Early-hypothesis tail execution review (2026-09-09)

This review covers only the archived OpenCode event traces for the three named
censored tasks in the early-hypothesis random15 run:

- `2d0172a1`
- `7b3084d4`
- `faa9f03d`

The traces were inspected for tool interactions, workspace state, and the
model's training-only reasoning. Query outputs, hidden labels, host scores, and
submission feedback were not used.

## Run-level evidence

The run was intentionally launched with `--no-task-timeout`,
`--deadline-seconds 0`, `--output-limit 32768`, and `--concurrency 15`. The
external supervisor later applied a 6000-second global budget. Its terminal
receipt records `actual_elapsed_seconds=6005.07`, `status=externally_budget_censored`,
and `unfinished_tasks_are_not_proven_unsolvable=true`:

- `/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1/EXTERNAL_BUDGET_RESULT.json`
- `/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1/EXTERNAL_BUDGET_POLICY.json`

| task | trace | event lines | trace span | model step finishes | `length` finishes | model output tokens | direct solver writes | training test run |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `2d0172a1` | `text/pilot/scratch/scratch_2d0172a1/.sandbox/solver.events.jsonl` | 260 | 5577.6 s | 70 | 4 | 420,498 | 0 | 0 |
| `7b3084d4` | `text/pilot/scratch/scratch_7b3084d4/.sandbox/solver.events.jsonl` | 314 | 5667.0 s | 85 | 7 | 463,921 | 0 | 0 |
| `faa9f03d` | `text/pilot/scratch/scratch_faa9f03d/.sandbox/solver.events.jsonl` | 233 | 5463.0 s | 64 | 12 | 448,796 | 0 | 0 |

The spans are from each trace's first to last event and are below the
6000-second external cutoff because the final period was spent with no new
model event before the supervisor stopped the run. All three traces repeatedly
read the unchanged six-line `solver.py` stub near the end. No `solver_done.json`
or training-verification event was produced.

## Task findings

### `2d0172a1`: semantic uncertainty amplified by an unbounded analysis loop

The task has four training pairs and a nontrivial input/output geometry. The
model began with a 2x decode hypothesis, rejected simple downsampling, then
moved through several increasingly elaborate 2.5D/3D extrusion models. The
trace shows:

- an early indexing error (`TypeError: cannot unpack non-iterable int object`);
- two helper calls, both returning empty/truncated content;
- an attempted geometric search that ended in `IndexError`;
- a scratch-file write to `/tmp/fit1.py` rejected by the sandbox policy;
- repeated full-grid dumps and re-derivation after each compaction.

At about 4650 seconds the model explicitly reported that its proposed 3D object
rule had no exact match. It never reached a stable executable hypothesis. This
is the only named tail task where the trace supports substantial genuine rule
uncertainty. Even so, the prompt's “implement as soon as there is a concrete
hypothesis” instruction was not backed by a controller checkpoint, so every
failed geometric search could consume another long reasoning segment without
leaving a runnable artifact.

### `7b3084d4`: implementation/control failure after useful induction

This task has three training pairs. The model found the central invariants and,
by roughly 3150 seconds, stated that each pair had a unique valid solution. It
then continued reverse-engineering placement and overlap details rather than
writing `solver.py`. The trace records:

- two failed `glob`/ripgrep calls;
- an analysis variable-shadowing bug and several corrected probes;
- a temporary `/tmp` restriction, followed by successful writes of analysis
  scripts under `/workspace`;
- nine analysis-script writes/edits, none targeting `solver.py`;
- seven 32,000-token `length` terminations;
- repeated reads confirming that `solver.py` was still the stub, including after
  the “unique solutions confirmed” state.

The evidence does not show that this task was unsolvable. It shows that a
correct or nearly correct training rule was not converted into the required
artifact before the run was censored.

### `faa9f03d`: clear control failure despite an early complete rule sketch

This task has three training pairs. The first task summary already contained a
specific line-reconstruction rule, six training crossing checks, and an
explicit implementation checklist. Later model text again said it was
“implementing the full algorithm.” Nevertheless:

- the only successful write was `/workspace/.scratch_analyze.py`;
- a `/tmp/opencode/analyze.py` write was rejected by the sandbox policy;
- there were twelve 32,000-token `length` terminations;
- the model repeatedly re-read the unchanged `solver.py` stub and training
  verifier;
- no `solver.py` write, `tests.py` execution, or completion marker occurred.

This trace is strong evidence of a harness/agent-loop defect rather than a
semantic blocker. The model had enough structure to attempt a training
implementation, but compaction repeatedly returned it to re-analysis before
any artifact was committed.

## Diagnosis

The main failure was lack of an enforced intermediate artifact boundary. The
prompt requested early implementation, but the runtime allowed each task to
keep issuing long `tool-calls` steps indefinitely. A 32,000-token `length`
termination then triggered another context/summary cycle. Across the three
traces there were 23 such terminations and 39 repeated objective/continuation
summary blocks. Scratch analysis was easy to produce and reread; `solver.py`
was never made a required milestone.

The sandbox's `/tmp` restriction caused several avoidable probe failures, but it
was not the decisive blocker: `7b3084d4` successfully moved scratch work to
`/workspace`, and none of the three tasks attempted a direct `solver.py` write.
The external 6000-second budget was therefore a censoring intervention, not a
measure of semantic impossibility. The existing native-control analysis also
shows that a no-write-at-600-second cohort of 14 tasks later earned 6.5 points.
That counterevidence rules out promoting a hard 600-second no-write cutoff as a
known improvement: it would discard many eventual solves.

## One next experiment

After the already queued single-call teacher comparison, run one fresh,
prompt-only random15 panel with the same model and label-safe training verifier,
but add a predeclared **write-first checkpoint**:

1. After the initial workspace read, require a provisional `solver.py` write
   within the first two model/tool cycles, followed by a training-only checker
   run. The provisional program may fail; the checkpoint only proves that the
   model has entered the executable induction loop.
2. Allow subsequent analysis and repairs, while preserving the existing full
   output budget and query-label isolation.
3. Keep the time budget and any stopping rule fixed before the run. A forced
   drafting or no-write stop may be tested only as a preregistered paired
   experiment; the native-control counterexample means it must not be presented
   as an established cutoff. If a task is stopped, mark it `budget_censored`
   and retain its full-denominator zero. Do not treat it as an incorrect
   semantic answer.
4. Record first-write time, first training-pass time, every later 32k length
   finish, and final training status per task.

This single controlled run distinguishes “the model cannot derive the rule”
from “the agent spent its budget without producing an executable checkpoint.”
The already queued teacher handoff is the first causal test of that distinction.
Any later forced-drafting or stopping policy should be compared in a fresh
fixed-budget paired panel, without selecting items using query correctness or
changing the model source.
