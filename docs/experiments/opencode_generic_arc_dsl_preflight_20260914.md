# Optional generic ARC-DSL preflight and terminal finding — September 14, 2026

**Terminal development result:** the later sealed one-seed GH200 treatment
scored 11/43 official-equivalent top-2 outputs in 3,603.7 charged seconds,
with 11/30 tasks returned. Its historical no-library comparison scored 9/43
in 3,722.6 charged seconds, with 12/30 returned. In the treatment's 11
completed task groups, the model read the quickstart twice but made **zero**
`dsl` imports and zero `dsl.py` source reads; no completed solver imported the
library. This is not evidence that the primitives improved solving. The two
arms also had different actual occupation and only one stochastic seed. See
the [terminal comparison](opencode_generic_dsl_terminal_comparison_20260914.json)
and [actual-use receipt](opencode_generic_dsl_live_use_20260914.json). Do not
queue another generic-availability run solely on the 11/43 observation;
advance a library treatment only with a distinct, measured mechanism and a
frozen comparison.

The sections below preserve the original preflight and preparation record.
Their future-tense statements describe the state before this terminal run.

`src/modules/arc_generic_dsl_bridge.py` pins Michael Hodel's generic ARC-DSL
source commit `635de4902a5fb4e376f27333feaa396d3f5dfdcb` and exact SHA-256
values for `arc_types.py`, `constants.py`, `dsl.py`, and its license. It rejects
a mismatched source receipt and requires explicit exclusions for `solvers.py`
and `tests.py`. Task workspaces receive only the generic files, a grid-conversion
bridge, and `arc_dsl_quickstart.md`; they receive no task-indexed programs.
The optional treatment is activated only by `--generic-arc-dsl-source` in
single-code mode. The control retains the same harness without that flag.
The frozen-plan launcher also requires the exact bundle subdirectory and
checks the four source files against pinned content hashes, byte counts,
revision, and task-solver exclusions before starting inference. This catches a
corrupted or accidentally expanded bundle before GPU startup; staging repeats
the checks per workspace.

The guide is on-demand rather than an API dump in the model request. The task
prompt only identifies the guide and preserves ordinary Python. Its synthetic
examples specify tuple/list conversion, `(row, column)` coordinates, crop
dimension order, and clockwise `rot90`. It warns that `objects(...,
without_bg=True)` removes the *most frequent* color, which is not necessarily
color 0, and that object/index collections are unordered. These are observed
contracts in the pinned source, not ARC-task answers.

Preflight evidence:

- `PYTHONPATH=.:scripts pytest -q tests/test_arc_generic_dsl_bridge.py
  tests/test_opencode_generic_dsl_treatment.py`: 6 passed. This includes
  source gating, opt-in staging, preexisting-file rejection before copying,
  protected-fixture mutation detection, and a synthetic rotation.
- In a Bubblewrap namespace with the same `/usr`, `/etc`, `/workspace`,
  isolated network, clear environment, and Python path pattern as the solver
  sandbox, the staged library imported and
  `to_rows(dsl.rot90(as_grid([[1,2,3],[4,5,6]])))` returned
  `[[4,1],[5,2],[6,3]]`. The command exited 0.
- This preflight read no query labels or held-out solutions and charged no GPU
  inference. It does not establish that the model will discover, use, or benefit
  from the primitives.
- The plan-to-command opt-in check and tampered-`dsl.py` rejection passed with
  the bridge and treatment tests: `PYTHONPATH=.:scripts pytest -q
  tests/test_run_rlm_vision_pair.py tests/test_arc_generic_dsl_bridge.py
  tests/test_opencode_generic_dsl_treatment.py` (33 passed). The treatment
  command differs from control only by the source flag and bundle path.

Before inference, freeze matched control/treatment bundles from the eventual
prompt/control winner; copy the pinned generic source to the GH200 under a
verified receipt; compare exact frozen source and generation commands. The only
intended treatment differences are staging the generic library/guide and adding
the short optional-use sentence to the task prompt. Measure actual imports,
correct use, errors, generated-code size, verifier progress, tokens, and
startup-inclusive official top-2 score-time. Do not combine this arm with a
skill retriever or a new guard setting.
