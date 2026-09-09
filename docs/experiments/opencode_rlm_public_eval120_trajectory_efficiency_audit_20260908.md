# Full-120 RLM trajectory efficiency audit

**Correction snapshot:** 2026-09-08T09:05:44Z. The original interpretation is preserved in [the pre-correction Markdown note](./opencode_rlm_public_eval120_trajectory_efficiency_audit_20260908_pre_correction.md) and [JSON note](./opencode_rlm_public_eval120_trajectory_efficiency_audit_20260908_pre_correction.json). This correction narrows the interpretation and fixes the read-repeat definition; it does not add new trajectory data.

The audit snapshot reported `94/120` completed tasks and `130/172` completed queries; `94` task trajectories were available in the immutable distillation archive. The run was still marked `running`, so this note does not claim full 120-task completion.

The audit used tool metadata, content hashes, training-verification journal fields, and exception marker classes. It did not use official scores, host labels, submission grids, or query solutions.

## Findings

1. **The terminal pass timing is censored by the run policy.** All 94 audited tasks recorded a passing training snapshot at a median of 0.999900 of solver-stage elapsed time (range 0.998866–0.999986). However, `stop_on_training_pass` was configured for all 94 tasks, so the passing snapshot is observed at the validated-watch stop boundary. These ratios do not prove that a usable candidate was absent or withheld for the preceding wall-clock interval. Twenty tasks produced 31 additional non-stub failed snapshots; their median timestamp was 0.951 of the stage, which is evidence of repair attempts but not a source-creation timestamp.

   The first explicit Python `write`/`edit` occurred after three quarters of observed tool events in 75 tasks. This is sequence evidence only: it excludes code written through bash redirection and does not measure wall-clock source creation. The next experiment should record source-write, verifier-start, verifier-pass, candidate-publication, and stage-stop events separately, then compare an early-checkpoint policy with the current stop-on-training-pass policy. A source should be published only after a label-safe training verification pass, with continued refinement recorded as a separate stage.

2. **Unchanged workspace reads are repeated heavily.** There were 953 read events, of which 948 were completed reads with nonempty returned output. Those yielded 461 unique task/path/content observations and 487 exact content repeats across 87 tasks. Five failed or empty reads were excluded; one repeated failed pair (`/tmp/opencode/verify.py`) was excluded from the repeat count. Repeats included `solver.py` (194), `tests.py` (170), `README.md` (54), and `arc_data.json` (39).

   The repeat metric is defined as the same task, path, and SHA-256 of nonempty returned content from a completed read. It does not claim that every read was a whole-file read. Add a per-task inventory/ledger containing path, size, hash, the `train` list-of-dicts schema, and a compact training census. A read-if-changed operation should invalidate only files edited by the model.

3. **Training-tool debugging and protocol churn recur.** Twenty-one tasks emitted at least one Python exception marker in captured bash output. Task counts by marker were: IndexError=8, KeyError=4, NameError=3, SyntaxError=5, TimeoutError=5, TypeError=8. The tool layer also recorded failed calls: bash=7, edit=2, glob=32, read=5, skill=1, write=12. These are overhead signals, not score evidence.

   A schema-aware training inspection primitive should return dimensions, palettes, and structured verifier diagnostics, while the file/glob layer should validate the workspace root before issuing a failed call. Persist the error class and source hash so the same inspection failure is not repeated.

The longest archived solver stage was task `21897d95` at about 6.14 hours, with 138 tool events and 48 reads. It is a concrete long-tail example of repeated inspection and repair activity, but this audit does not attribute all of that task's time to one cause.

## Reproduction and provenance

The bounded computation is available in [the metrics script](../../scripts/audit_rlm_trajectory_efficiency.py), which reads only archived `tool_trace.json` and `settings.json` files plus live status metadata; it does not load records, submissions, labels, or prediction grids. The machine-readable corrected metrics and source hashes are in [the corrected JSON audit](./opencode_rlm_public_eval120_trajectory_efficiency_audit_20260908.json).

Key inputs:

- `LIVE_STATUS.json`: `bdf1659c0cfef1e6f3536d3690a2b5e8fb2cc4c6e651f30d5e31680f06ecbf92`
- `distillation_archive/RUN_INDEX.json`: `018d907817120faf185b92b907ce09adfa0a331f2450cd21028fcc4909dfbe11`
- `distillation_archive/RETENTION_POLICY.json`: `43dd626b75a762acd29afab02d903140d180dfaf00b4b393010cb2dcbe13fd65`
- task `21897d95` tool trace: `81ae75a107899d0aca578dd248a7e3b4f0f92c9469330c57a7c13f005998f00a`
- task `20a9e565` tool trace: `72d5c93a28ffe32dfab5ab2fd1657a9952964c207b86b6554a0f3ba7f3e546e4`
- task `13e47133` tool trace: `347575e0d84b61805ae0e7d36eb24f1f2ea3630e5ec99b88d2039c8bb8fa9002`
- metrics script: `28062170128cb6d3dd085d76fc3b9edbb82246f5031db391b51b18df0998d7ec`
