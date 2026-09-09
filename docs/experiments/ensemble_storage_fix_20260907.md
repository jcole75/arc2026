# NVARC, DRM, and Giotto ensemble storage review

The user requested a storage review and repair of the NVARC/DRM and
NVARC/DRM/Giotto ensembles, explicitly including NVARC LoRA adapters.
This work does not submit another competition entry or change the already
submitted standalone DRM version 4.

## Published source reviewed

Fresh authenticated Kaggle pullbacks are preserved under
`eval_out/drm_fix_20260907/ensemble_audit/`:

- `jcole75/arc-2026-qwen93k-drm-g3-giotto-cascade`
- `jcole75/qwen93k-drm-w1280-safe-ensemble-6-2-grp3`

Both use `jcole75/arc2026-drm-w1280-code-20260817` and group size 3.
The mounted package's runner was downloaded individually and has SHA-256
`b14158e1a5d84daecb568c1cd93b963d212b64f2f60908cc29c4042e80ebfbdf`.
Its source accepts the previously tested retention patch without changing
its training or inference recipe.

The earlier standalone 4.44 submission is consistent with disk exhaustion;
that does not establish whether either ensemble actually exhausted storage.
The number of fallback groups, inference recipe, available downstream time,
and other artifacts differ between notebooks.

## DRM repair

`scripts/kaggle_ensemble_storage.py` embeds a narrow retention patch and its
helper directly in the notebook. It verifies the published runner hash,
patches only the copied runtime before workers start, and writes an overlay
receipt. Unknown source versions are rejected before mutation. The original
mounted dataset remains unchanged.

Every priority-phase child receives
`DRM_CLEANUP_COMPLETED_COHORTS=true`, even after the parent's authoritative
environment reset. Completed cohorts release generated arrays, checkpoints,
optimizer state, and cohort caches only after their predictions and terminal
reports have been atomically committed. Evaluator outputs, logs, reports,
and metadata remain available for progressive merging and resume checks.
Local research retention defaults remain unchanged.

The actual published runner was patched and compiled in an isolated directory.
The repair also reclaims previously completed cohorts found during resume,
after the initial merged submission and report are committed. Patched SHA-256:
`18dc4e40dcb563b1afd4b902ae770784bdac804e72bc16b7f6fc60e3710c26d3`.
The installation receipt is
`eval_out/drm_fix_20260907/ensemble_audit/drm_overlay_install_receipt.json`.

## NVARC review

Neither published ensemble primary saves LoRA checkpoints. Their embedded
`arc_solver.py` uses `save_strategy="no"`, `eval_strategy="no"`, and
`logging_strategy="no"`, resets adapters from an in-memory copy between
groups, and has no explicit model/state save calls. Their compressed decoded
candidate files are inputs to the ensemble merge and must remain available.

A build-time AST audit now checks the actual embedded training arguments and
rejects checkpoint-saving or explicit adapter/state-save regressions. Both
freshly pulled notebooks pass; their solver hashes and audit receipts are
saved beside the pullbacks as `nvarc_storage_audit.json`.

The separate generic NVARC vLLM integration does write a temporary adapter for
inference. `src/modules/nvarc_notebook_runner.py` now removes only the owned
`artifact_root/vllm_adapter` after successful output decoding. Global adapters,
unexpected paths, symlink escapes, and adapters needed to diagnose a decode
failure are preserved. Cleanup defaults off on workstations and on in Kaggle
reruns, with explicit configuration overrides. The generic trainer also checks
its no-save policy before training. Its 14 lifecycle tests and 86 integration
tests pass. This generic integration is distinct from the embedded solver used
by these two published ensembles.

## Giotto repair

Successful Giotto tasks already removed their returned model directory. The
gap was a failed training attempt that wrote a partial reload directory but
raised before returning its path, plus prepared-dataset spill directories
left by interrupted workers. The repaired Kaggle runtime opts into
`GIOTTO_CLEANUP_AFTER_PERSIST=true` and cleans these deterministic task paths
once the task has ended and the current submission is safely committed.
It also sweeps leftovers belonging to tasks confirmed to have ended. Files
from a worker that died before publishing completion remain intact because
the lifetime of any orphan child is uncertain. Local failure
artifacts remain preserved by default, and `PRESERVE_FINETUNED_MODEL` wins.

Giotto submission snapshots now use a fresh sibling file, validate the entire
JSON against the writer's returned payload, fsync it, and atomically replace
the previous submission. A swallowed disk-write error cannot authorize cleanup
or truncate the last valid submission. One-shot training launchers own a POSIX
process group; timeout/error handling terminates and waits for their child
processes before returning to task cleanup.

`scripts/kaggle_giotto_storage.py` embeds the two reviewed runtime files and
verifies both mounted originals before replacing either copied file. The
original pipeline and executor independently match repository HEAD; the
shared solution-code dataset is not changed. Exact original/patched hashes
are recorded in
`eval_out/drm_fix_20260907/ensemble_audit/giotto_overlay_install_receipt.json`.

## Validation and deployment

The combined runtime/lifecycle/packaging suites passed 211 tests, and the
four notebook builder/push suites passed 16 tests. A real CPU launcher-plus-
descendant smoke test confirmed that group shutdown leaves no live process.
The verified Giotto overlay installed and compiled against the actual
downloaded mounted sources. These checks do not constitute a Giotto GPU run.

The existing private two-model notebook was updated from version 3 to version
4 around 2026-09-08 02:14 UTC. Fresh remote source verification matches code
SHA-256 `bc877b872447527944ca4d172ae14b3c96c8d6a0866fe58b4b5d5188061c4041`.
Its original L4x4/offline metadata, Docker image, model/dataset attachments,
training settings, and four-task visible check are preserved. That visible
check is running. This is a notebook update, not a new competition entry.

The cascade was also updated to private version 4 at approximately 02:32 UTC,
preserving its original metadata and solver recipe. Its source SHA-256 is
`0c3e266185f2885716283e84b8be8fe98ea6b33bef32d2c95c89a858383c4370`.
Its visible branch is a structural check and does not execute GPU solvers.
Fresh source verification is recorded in
`eval_out/drm_fix_20260907/ensemble_audit/cascade_storage_v4_receipt.json`.
The run reached `KernelWorkerStatus.COMPLETE`; its downloaded receipt is
`VISIBLE_FAST_COMPLETE` with `gpu_solvers_started: []`.

After final process-lifetime review, the queue sweep was restricted to
published task completions, and one-shot launchers now also stop their child
group on `BaseException` before re-raising. The affected suites were rerun:
13 executor tests, 82 Giotto tests, and 18 packaging/builder tests passed.

At the last live check (approximately 02:39 UTC), the two-model GPU check
remained running, with three of four NVARC groups completed. DRM had not yet
started in that check. No new competition entry was created and no hidden
rerun score or improvement is claimed for either patched ensemble.

## Completed public GPU run

A later authenticated status check confirmed `KernelWorkerStatus.COMPLETE`,
and the terminal JSON artifacts were downloaded and inspected. The four
selected NVARC tasks contain five queries: four queries kept both candidates,
and `981571dc` kept only its first. The other 167 public queries were outside
the configured evaluation subset, explaining the full-file empty count.

DRM completed the one selected fallback task, all nine AIRV views, and 1,166
actual optimizer updates. Its 3,500 materialized epochs with four support
pairs and batch 12 yield `floor(3500 * 4 / 12) = 1166`; 1,750 remains a cap
in this preserved ensemble recipe, not an exact update guarantee. The last
1,150-step progress line was only a periodic report, not its actual final step.

The cohort report confirms 822,561,595 bytes reclaimed, 149,010 diagnostic
bytes retained, and cleanup status `cleaned`. DRM produced the correct
answer already present in Qwen's first slot. The merger correctly rejected
the duplicate, leaving the second slot empty and the submission unchanged
from the filtered Qwen backup. The selected four-task score stayed 2.5/4
(62.5 percent, task-normalized); this is not a leaderboard result.
