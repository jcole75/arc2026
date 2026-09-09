# OpenCode absolute temporary path audit — 2026-09-09

This is a bounded, read-only audit of the current autonomous 27B run. It does
not read ARC query labels or grids, start a model, dispatch a GPU, mutate a
remote run, or change the frozen bundle.

The observed failure was in task `88bcf3b4`. The host trace retained by the
parent observer shows three repeated denials for the model's attempts to use
`/tmp/opencode/analyze.py`: write, read, and bash. The effective remote rule
summary in that trace was:

1. a default allow matching `/tmp/opencode/*`;
2. a later `external_directory` deny matching the external path; and
3. the internal OpenCode tool-output exception under
   `/workspace/.local/share/opencode/tool-output/*`.

The later external-directory rule is why an apparently permissive path match
did not make the calls usable. This report records that ordering as observed
remote evidence; it was not reconstructed by replaying the remote task.

The frozen harness makes the model's path choice invalid by design:

* `src/modules/opencode_arc_runner.py:388-393` and `:452-457` seed
  `external_directory` as `deny`.
* Its bubblewrap command at `:1424-1435` puts a fresh tmpfs at `/tmp` and
  binds the task scratch directory at `/workspace`.
* Its PRoot environment at `:1842-1849` sets `TMPDIR`, `TMP`, and `TEMP` to
  `/workspace/.tmp`.
* `:1968-1981` reasserts the external-directory deny (and the web denies)
  before launch. `--auto` can approve an otherwise promptable operation; it
  does not override an explicit deny.
* The frozen solver guidance at
  `scripts/eval_opencode_precommit_reconcile_arc2.py:274-279` says to work
  from the current workspace with relative paths and not to probe absolute
  host paths. The RLM guidance at `scripts/arc_rlm_support.py:23-48` likewise
  directs work to the workspace and `solver.py`; neither prompt recommends
  `/tmp/opencode`.

Thus the cause is a model-generated absolute path that contradicts both the
prompt contract and the sandbox's task-owned workspace. Repeating the calls
cannot repair that mismatch and consumes turns. Relaxing the deny or binding
the host `/tmp` would weaken the isolation and is not a suitable repair.

The smallest future-only correction is a short prompt/README guard shared by
the main and recovery prompts: use workspace-relative paths; put temporary
analysis files under `/workspace/.tmp` or `./.tmp`; never use
`/tmp/opencode` or any absolute host path. A defense-in-depth future bwrap
change may also create `/workspace/.tmp` and set `TMPDIR`, `TMP`, and `TEMP`
there, matching the existing PRoot behavior. Keep `external_directory` denied,
and keep the native OpenCode tool-output directory as an implementation detail
rather than a scratch location for model-authored files.

The future-only recommendation does not edit this run's frozen source or plan.
It also applies to retry/rescue prompts so a recovery turn cannot reintroduce
the same path error.

The CPU-only static preflight is:

```text
python3 scripts/preflight_opencode_workspace_path_policy_20260909.py \
  --bundle /media/jcole75/8T/arc2026-runs/opencode_rlm_pseudocode_recovery_coders_random15_20260909/bundle
```

It checks the exact source files, records their SHA-256 values, verifies the
workspace mount and path environment markers, and fails if a prompt begins
recommending `/tmp/opencode`. It does not run OpenCode. The focused tests are:

```text
pytest -q tests/test_preflight_opencode_workspace_path_policy_20260909.py
```

The frozen source hashes captured during this audit are:

```text
src/modules/opencode_arc_runner.py
352ddd895541dac0da3de1e96fa8727dcdf563b33fd79bf7b7e9c7f4fb96bb06
scripts/eval_opencode_precommit_reconcile_arc2.py
1afc9ad032f30ce50e07b1dc68b5b356156b69d023ad3419a3018e3f65800847
scripts/arc_rlm_support.py
8a539efcfa3f5bdbfc1305888b58dad961da130eaa1c14c465f1392825a9b9d9
```

The audit is ready for root review. No GPU or remote action is required to
apply the recommendation; integration into a future run should be a new
matched preparation step, leaving the current frozen run unchanged.

## Root follow-up

Root also ran the static preflight on the actual autonomous run's
`bundle_dispatch`; it passed the same policy checks. The hashes above belong
to the separately inspected recovery bundle, not the autonomous run.
The active run's direct trace audit is saved as
`opencode_rlm_27b_autonomous_random15_20260908/ROOT_LIVE_TAIL_TOOL_AUDIT_20260909.json`
under the 8T run archive. It counts eight permission denials across the three
remaining tasks, alongside 290 step starts; these errors are not a sufficient
explanation for the total runtime.

The working-tree tool-first and RLM prompt guidance now tells future runs to
create `./.tmp` and use relative paths for temporary analysis files. No sandbox
permission was relaxed and no frozen active, queued, or prepared bundle was
changed. A future matched preparation must include this guidance in both arms
before making a timing comparison.

## Future-only bwrap hardening prepared

The working-tree runner now creates the task-owned `.tmp` directory before an
isolated bubblewrap launch and sets guest `TMPDIR`, `TMP`, and `TEMP` to
`/workspace/.tmp`. The guest still receives a fresh tmpfs at `/tmp`, and
`external_directory=deny` remains in force. This removes the accidental path
failure for ordinary temporary-file users without exposing host `/tmp` or
relaxing the sandbox. It does not make an explicitly requested
`/tmp/opencode/...` operation valid; the prompt/path contract remains the
primary fix.

Focused CPU checks:

```text
pytest -q src/tests/test_opencode_arc_runner.py -k 'sandbox_command_binds_workspace or proot_command_uses_minimal_root'
pytest -q tests/test_preflight_opencode_workspace_path_policy_20260909.py
```

This patch is future-only in the working tree. It was not copied into the
active remote task or any frozen bundle, and no GPU or remote action was taken.
