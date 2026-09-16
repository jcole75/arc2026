# Optional generic ARC-DSL interface candidate

September 14 terminal update: this candidate was run on the exposed public30
panel. The treatment reached 11/43 top-2 outputs, but the completed-task audit
found no `dsl` imports or `dsl.py` source reads (two quickstart reads). The
one-seed score contrast therefore does not establish a primitive-use benefit;
see [terminal findings](opencode_generic_arc_dsl_preflight_20260914.md).
The preparation narrative below is retained as provenance, not as the current
run status.

This is a prepared solver-interface treatment, not an evaluated result. The pinned generic source is Michael Hodel's `arc-dsl` commit `635de4902a5fb4e376f27333feaa396d3f5dfdcb`, staged from `/media/jcole75/8T/arc2026-cache/arc-dsl-generic-635de490/`. Only `arc_types.py`, `constants.py`, `dsl.py`, and `LICENSE` are eligible; `solvers.py`, the upstream tests and all task examples are excluded. `src/modules/arc_generic_dsl_bridge.py` checks the exact commit and file hashes before copying the generic files into one task workspace. The model-facing bridge provides validated `as_grid(rows)` and `to_rows(grid)` conversions. Three synthetic source/conversion tests pass; an isolated-network Bubblewrap smoke successfully imported `dsl` and the bridge and rotated a grid. This proves import viability in a local sandbox, not in the still-unmodified GH200 inference bundle.

Suggested **treatment-only** model-facing sentence after staging the files:

> Optional generic grid helpers are available in `dsl.py`. They use tuple-of-tuples grids; `import dsl` and `from arc_dsl_bridge import as_grid, to_rows` to convert to and from the solver's list grids. For example, `to_rows(dsl.rot90(as_grid(grid)))` rotates clockwise. Use ordinary Python when clearer, and inspect only primitives relevant to your hypothesis.

The example is synthetic and contains no ARC task demonstration. This short hint is deliberately not a dump of the 160-function API.

The evaluator now accepts an opt-in `--generic-arc-dsl-source` for its single-code-only path. It stages the hash-pinned generic files after the label-safe fresh-workspace audit, records the staging receipt, includes the concise hint in the actual solver message, and snapshots the staged files in the host fixture so agent edits cannot change the library used by the verifier. The default path stages nothing and leaves the prompt unchanged. Local staging/fixture and related sandbox tests pass (19 targeted checks on September 13/14).

September 14 preparation update: `scripts/prepare_opencode_c15_generic_dsl_20260914.py` produced the immutable candidate bundle at `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1_prepared/bundle` (manifest SHA-256 `e3da8b4fcc5298536979a8b699eb13b7ffecb0ec0f2c1e1adb5ec8e366d52ff3`). It clones the unguarded c15 control, adds only the pinned generic source, bridge/guide and narrow opt-in evaluator, outer-runner and dispatcher branches, and changes its generated command only by `--generic-arc-dsl-source` plus run paths. The prepared plan retains all 30 public-eval tasks, 43 outputs, c15 and the 3,600-second startup-inclusive budget. Its source receipt excludes `solvers.py` and upstream tests. An isolated Python smoke using the **frozen bundle** passed staging, `rot90` list/tuple conversion, guide presence and host-fixture tamper detection. The frozen outer runner's `--help` confirms it accepts the new flag; an initial packaging check caught and repaired that missing pass-through before dispatch. Bundle manifest and public-input validation passed. This is prepared only; no GH200 inference, scores, speed gain or library-use evidence exists yet. A further model-facing request capture is required when dispatched.

Compare the frozen no-library baseline with the same model, prompt contract, seed schedule, panel, admission, serving and clock, changing only generic-file availability plus this disclosed hint. Check actual forwarded request and sandbox import. Measure use, correct use, generated code size, API errors, time to first training verification, total tokens and official top-2 outputs per startup-inclusive hour. Do not promote on primitive invocation alone; a genuine gain must survive paired replication and independent confirmation.
