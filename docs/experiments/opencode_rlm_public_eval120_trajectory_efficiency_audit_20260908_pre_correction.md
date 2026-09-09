# Full-120 RLM trajectory efficiency audit

Audit snapshot: `2026-09-08T09:00:58.354729+00:00`. The live run reported `94/120` completed tasks and `130/172` completed queries; `94` task trajectories were available in the immutable distillation archive. The run remained marked `running` at the snapshot, so this note does not claim full 120-task completion.

The audit used only tool metadata, content hashes, training verification journal fields, and exception marker classes. It did not use official scores, host labels, submission grids, or query solutions.

## Findings

1. **Verified source arrival was terminal.** All 94 audited tasks recorded a passing training snapshot, with the passing snapshot at a median of 0.999900 of solver-stage elapsed time (range 0.998866–0.999986). Twenty tasks produced 31 additional non-stub failed snapshots; their median timestamp was 0.951 of the stage. The first explicit Python write/edit occurred after three quarters of observed tool events in 75 tasks. This is a publication and repair-loop problem: a candidate that could have been consumed early was held until the terminal watch.

   The next experiment should publish the first stable non-stub source hash immediately after a label-safe training verification pass. Continue refinement as a separate stage, and rerun a failed verifier only after the source hash changes. This is a principled checkpoint trigger rather than an arbitrary short ceiling.

2. **Unchanged workspace reads are repeated heavily.** There were 953 read calls, but only 465 unique path/content observations; 488 were exact content repeats across 87 tasks. Repeats included `solver.py` (194), `tests.py` (170), `README.md` (54), and `arc_data.json` (39).

   Add a per-task inventory/ledger containing path, size, hash, the `train` list-of-dicts schema, and a compact training census. A read-if-changed operation should invalidate only files edited by the model.

3. **Training-tool debugging and protocol churn recur.** 21 tasks emitted at least one Python exception marker in captured bash output. Task counts by marker were: IndexError=8, KeyError=4, NameError=3, SyntaxError=5, TimeoutError=5, TypeError=8. The tool layer also recorded failed calls: bash=7, edit=2, glob=32, read=5, skill=1, write=12. These are overhead signals, not score evidence.

   A schema-aware training inspection primitive should return dimensions, palettes, and structured verifier diagnostics, while the file/glob layer should validate the workspace root before issuing a failed call. Persist the error class and source hash so the same inspection failure is not repeated.

The longest archived solver stage was task `21897d95` at about 6.14 hours, with 138 tool events and 48 reads; its trace is a concrete long-tail example of the first two findings. This audit does not attribute all of that task's time to any single cause.

## Provenance

The machine-readable metrics and source hashes are in [the JSON audit](./opencode_rlm_public_eval120_trajectory_efficiency_audit_20260908.json). Key inputs include:

- `LIVE_STATUS.json`: `bdf1659c0cfef1e6f3536d3690a2b5e8fb2cc4c6e651f30d5e31680f06ecbf92`
- `distillation_archive/RUN_INDEX.json`: `018d907817120faf185b92b907ce09adfa0a331f2450cd21028fcc4909dfbe11`
- `distillation_archive/RETENTION_POLICY.json`: `43dd626b75a762acd29afab02d903140d180dfaf00b4b393010cb2dcbe13fd65`
- task `21897d95` tool trace: `81ae75a107899d0aca578dd248a7e3b4f0f92c9469330c57a7c13f005998f00a`
- task `20a9e565` tool trace: `72d5c93a28ffe32dfab5ab2fd1657a9952964c207b86b6554a0f3ba7f3e546e4`
- task `13e47133` tool trace: `347575e0d84b61805ae0e7d36eb24f1f2ea3630e5ec99b88d2039c8bb8fa9002`
