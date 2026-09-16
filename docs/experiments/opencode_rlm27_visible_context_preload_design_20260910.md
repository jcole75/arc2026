# Bounded visible-context preload pilot design

This is a design receipt only. It does not change the evaluator, a frozen
bundle, a plan, a server, or a running experiment.

The seed10 initial-six-turn audit found a fixed discovery phase followed by
real transformation analysis. Turns 1–2 contained 55 of 58 read calls across
15 tasks. The repeated outputs were the 333-byte solver stub (15 reads), the
2,878-byte verifier (15), the 5,552-byte `arc_training_repl.py` helper (8),
the 1,544-byte README (6), and a 269-byte workspace state listing (3), plus
13 directory listings. The 5,552-byte file is helper source, not task data.
Turns 3–6 used Python over visible training data and object, hole, symmetry,
and background analyses. The preload should remove only the fixed discovery
tax; it must not supply a transformation hypothesis or remove the REPL/tools.

## Smallest source change

Use a new opt-in flag, `--preload-visible-context`, defaulting to false. The
false default keeps the frozen baseline and every existing RLM run byte-for-
byte compatible. The future seed10 arm would add this one flag while keeping
the existing fixed random15 panel, concurrency 15, context and output limits,
and 990-second global budget unchanged.

The implementation surface is four small edits and one focused existing test:

1. In `scripts/eval_opencode_precommit_reconcile_arc2.py`, add a small
   `build_rlm_visible_context(...)` formatter near `solver_prompt()` (around
   lines 879–914). It should emit a short manifest for the already seeded
   `/workspace/solver.py`, `/workspace/tests.py`, and
   `/workspace/arc_training_repl.py` (path, byte count/hash, and interface)
   followed by
   `harness.build_training_user_prompt({'train': task.get('train', [])},
   board_encoding=...)` from
   `src/modules/opencode_arc_runner.py:451–466`. The manifest should state:
   `solver.py` owns `transform(grid)`; `tests.py` is unchanged and runs only
   visible training pairs; `arc_training_repl.py` provides persistent
   `train` and `llm_query(question, context)` over selected training context.
   Do not include helper/verifier source bodies or any `task['test']` value.

2. In the RLM prompt assembly at
   `scripts/eval_opencode_precommit_reconcile_arc2.py:4288–4292`, append the
   formatter output immediately after `RLM_PROMPT` and before the existing
   vision/test-input append. Guard it with `preload_visible_context` and
   require the existing RLM plus prompt-only-query preconditions. Keep the
   existing `RLM_PROMPT` and all tools available; the preload is an advisory
   initial snapshot. Record a small `workspace_preflight` receipt containing
   `enabled`, `source: 'task.train_only'`, and the artifact hashes.

3. Add the opt-in parser field in the direct evaluator at
   `scripts/eval_opencode_precommit_reconcile_arc2.py:5961–5964` and in the
   fallback runner at `scripts/run_nvarc_opencode_fallback.py:1381–1384`.
   Include the boolean in the fallback run identity/metadata near
   `scripts/run_nvarc_opencode_fallback.py:723–737` and `1821–1844`, so an
   arm cannot be confused with an ordinary RLM run.

4. For a future preregistered arm, add one plan-to-argv branch in
   `scripts/run_rlm_vision_pair.py:_append_prompt_treatment_flags()`
   (lines 139–158), preserving the existing insertion anchor and leaving
   legacy plans unchanged. The plan validator should require the existing
   RLM/prompt-only treatment. This is wiring for a later bundle, not a request
   to edit or dispatch one now.

5. Extend `tests/test_arc_rlm_integration.py` beside the existing externalized
   context test. Leave the default (`false`) assertion that training grids are
   external to the prompt. Add one `true` case that checks the prompt contains
   the training example shape/grid and the three compact interface lines,
   keeps `Test input 0` only in the existing prompt-only section, and records
   the train-only preflight receipt. Also assert that `arc_data.json` remains
   train-only and that no test output/label enters the preload block.

No change is needed in `src/modules/opencode_arc_runner.py`; its existing
training-only formatter is the source of truth. Do not rely on the README:
RLM setup rewrites it at `eval_opencode_precommit_reconcile_arc2.py:4226`
and again for the native tool at `4229–4233`. Prompt injection is the stable
session-start seam.

## Provenance and label boundary

The context is constructed per task from the in-memory `task['train']` split
and the seeded scratch files. It may include visible input/output grids,
their formatter-provided shapes, and optional deterministic file hashes. It
must exclude test/query labels and outputs, query grids from the preload
block, HOST_SCORE, prior candidate/score feedback, and any prior run artifact.
The existing prompt-only section may continue to show test inputs exactly as
it does today; that section remains separate from the preload. The RLM helper
continues to receive only the selected training context.

## Token and behavior risks

The audit's repeated fixed read output totals about 102,652 characters before
the 13 listing outputs. A compact manifest can replace that discovery, but
full source injection would recreate the same cost, so source bodies are
deliberately excluded. The raw visible training pairs are task-specific and
are the main new input cost: they remain in the initial conversation context
on later turns. Use the existing compact digit formatter once, do not append
the same pairs to every helper query, and do not duplicate `RLM_PROMPT`.

This trades repeated tool-output tokens for one persistent task-context block.
The net saving must be measured from prompt-token usage and time-to-first
write; this design does not assume a score gain. A large-grid task can lose
some budget to the persistent block, while a small-grid task should recover
more of the early read/list phase. The unchanged REPL and verifier remain the
source of truth after compaction, so a summarized initial prompt cannot make
the task dependent on preload alone.

## Fixed pilot contract

If root later arms this treatment, use the existing seed10, fixed random15,
c15, 990-second global budget, model serving, context size, output limit,
startup, and host scoring settings. Change only the opt-in prompt treatment
and record its effective prompt/manifest hashes. This receipt does not create
that arm or authorize GPU/service actions.
