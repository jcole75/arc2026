# Early-hypothesis shared-control transition manifest

**Status:** read-only manifest; no queue, process, bundle, marker, dashboard, or GPU mutation was performed.

**Observed:** 2026-09-09 12:56 UTC.  The remote checks used
`ubuntu@192.222.56.189` with the existing `/home/jcole75/.ssh/tpu_key`.

## Decision boundary

The current native-control arm is suitable as an **exploratory shared reference** for the early-hypothesis treatment.  The comparison is model-facing equivalent after normalizing only run paths and ports:

- native control bundle: `/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_native_continue_control_random15_20260909_importfix1/bundle`
- early-hypothesis control bundle: `/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_early_hypothesis_control_random15_20260909_importfix1/bundle`
- normalized generator argument lists: equal (51 arguments)
- challenge SHA-256: `d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0`
- empty baseline SHA-256: `d79691ee29b4553c62fb626257f03fd46939df717d6bb08b88d236c91a6f9ef4`
- input receipt SHA-256: `728d53a1032fdbe4aa4129e4bf68a8e7176f062e7b218691ec3c5b46219428f5`
- panel manifest SHA-256: `9efad2b107f94130711761b14e9d606f28d881897ec823d3e5a3b229b2385e5e`
- native-control source snapshot: `f70c51f96f0f2fac3c8808f1f0817a1d22aeb0e55b13c996e0cbbeb30919d980`
- early-control source snapshot: `802923a2ae59ca6a764c9f7bb1317a1ac0068d5fda15a0f6e28c19b6bf22d566`

The source snapshots are not byte-identical.  Four executable files contain dormant early-hypothesis propagation differences, while the early-control plan has `early_runnable_hypothesis: false` and no early prompt addendum.  Therefore this is a documented exploratory reference, not a final independent matched-control claim.

## Live state and exact ownership

The following remote controller processes were present and alive (`PPID 1`, sleeping) at observation:

| arm | controller PID | remote run root | lifecycle evidence |
|---|---:|---|---|
| native control/reference | 687867 | `/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_27b_native_continue_control_random15_20260909_importfix1` | top-level `STARTED` and `text/STARTED`; no `TERMINAL`/`COMPLETED` |
| native treatment | 687870 | `/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_27b_native_continue_random15_20260909_importfix1` | only `DISPATCH_RECEIPT.json`; no lifecycle marker |
| early control (duplicate reference candidate) | 705011 | `/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_27b_early_hypothesis_control_random15_20260909_importfix1` | only `DISPATCH_RECEIPT.json`; no lifecycle marker |
| early treatment | 705018 | `/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1` | only `DISPATCH_RECEIPT.json`; no lifecycle marker |

Each of those four controller commands is the pinned remote venv invocation
`/lambda/nfs/east-3/arc2026-drm/venv/bin/python -u /lambda/nfs/east-3/arc2026-drm/bundles/<run_id>/scripts/run_rlm_vision_pair.py --bundle /lambda/nfs/east-3/arc2026-drm/bundles/<run_id>`.

Local observer/capture processes were also alive:

- native control observer `1566253`, capture config `.../opencode_native_compaction_host_candidates_20260909_importfix1/control/CONFIG.json`;
- native treatment observer `1566254`, capture config `/media/jcole75/8T/arc2026-runs/opencode_native_compaction_host_candidates_20260909_importfix1/treatment/CONFIG.json`;
- early control capture watcher `1596844` and observer `1597020`;
- early treatment capture watcher `1596845` and observer `1597028`.

The downstream single-call controller `710016` is alive and remains bound to the stable early-treatment run path.  The two development shadow controllers `801088` and `801270` are unrelated to this transition and remain untouched.  The local shadow queue controller is `1621875`.

The absence of a remote `STARTED` marker means the three waiting arms have not started generation.  It does not mean their controllers exited or that their work completed.

## Root-owned transition procedure

The following actions are required, but were deliberately **not** performed by this audit:

1. Write a new immutable transition receipt for the early-control run ID
   `opencode_rlm_27b_early_hypothesis_control_random15_20260909_importfix1` with status
   `SKIPPED_REFERENCE`, reason `shared_model_facing_reference`, reference run ID
   `opencode_rlm_27b_native_continue_control_random15_20260909_importfix1`, and
   `started_before_skip: false`.  Do not write `COMPLETED`, `TERMINAL`, or a score
   marker to the early-control remote run root.
2. Retire the early-control controller/observer/capture pair only after that
   receipt is durable and the exact PIDs are rechecked: remote PID `705011`, local
   observer `1597020`, and local capture watcher `1596844`.  Keep native-control
   observers `1566253`/`1566254` for the actual reference/treatment pair.
3. Rebind the **early-treatment** predecessor from early control to native
   treatment, while keeping its run ID, remote output path, treatment prompt, task
   panel, and downstream single-call predecessor unchanged.  The exact current
   fields are:

   - local plan: `/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1/bundle/PLAN.json`
   - local command contract: `/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1/bundle/COMMANDS.json`
   - current plan SHA: `5d74b51dc3a24e58e58c2f179fce0ea67972899412ad98156ddc985134402cbd`
   - current command SHA: `55d147f64e0b922d88a115292ee42797bd041faacfce9f1eaca4fd47c33ebf53`
   - current manifest: `/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1/bundle/SHA256SUMS`
   - new predecessor path: `/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_27b_native_continue_random15_20260909_importfix1`
   - new success marker: `${predecessor}/COMPLETED`
   - new terminal marker: `${predecessor}/TERMINAL`

   Update only the predecessor fields and their explanatory assignment text in
   `PLAN.json` and `COMMANDS.json`; preserve the early-treatment factor and all
   input/source hashes.  Recompute `SHA256SUMS`, then copy the resulting frozen
   bundle to the remote bundle path
   `/lambda/nfs/east-3/arc2026-drm/bundles/opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1`.
   The dispatch receipt/controller admission must bind the new plan SHA.  Do
   not overwrite the old receipt without retaining a transition receipt.

4. Retire the early-treatment capture watcher/observer pair bound to execution
   `v1` (`1596845` and `1597028`) only after the old run binding is preserved.
   Create a new treatment config with a unique `execution_id: "v2"` and the new
   plan SHA, using the same sidecar output root but a new
   `executions/v2/` subtree.  A suggested path is
   `/media/jcole75/8T/arc2026-runs/opencode_early_hypothesis_host_candidates_20260909_importfix1/treatment/CONFIG.executionv2.json`.
   Register a fresh `WATCH_LAUNCH.json` for the exact v2 command before starting
   the watcher.  The existing observer's terminal wait is exact-PID/config
   gated; reusing the v1 launch receipt would make final capture ambiguous.

5. Bind the dashboard as a shared-reference projection.  The current dashboard
   validator in `scripts/serve_opencode_encoding_dashboard.py` treats early
   control and treatment as a two-arm pair and copies `plan.predecessor` into
   each arm.  Add transition metadata (or an equivalent sidecar consumed by the
   dashboard) with:

   ```json
   {
     "status": "SKIPPED_REFERENCE",
     "reference_run_id": "opencode_rlm_27b_native_continue_control_random15_20260909_importfix1",
     "skipped_run_id": "opencode_rlm_27b_early_hypothesis_control_random15_20260909_importfix1",
     "treatment_run_id": "opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1",
     "reference_plan_sha256": "fc3419764eb14d0bb59dea73874c7facfa8371084df0daf7297a57e6f1b88341",
     "skipped_plan_sha256": "9da2c91467d06c304e3314d6dd2e3e67132eb33d13a090c9a47b033cb45809c6",
     "score_available": false,
     "started_before_skip": false
   }
   ```

   The dashboard should display the native control as the exploratory reference,
   the early control as skipped/reference-only with no score, and the early
   treatment as waiting for the native-treatment `TERMINAL+COMPLETED` gate.  It
   must not count the skipped control as a completed task or infer a zero score.

## Gate after the transition

The early treatment remains ineligible until native treatment has both
`TERMINAL` and `COMPLETED`.  After that gate, validate the new v2 plan/config
hashes and exact run IDs, confirm no early-control `STARTED` marker appeared,
then admit early treatment.  The stable early-treatment output path keeps the
existing single-call predecessor
`/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1`
unchanged.  No score or paired-control claim is valid until the treatment and
the native reference have independently reached their own terminal evidence.

## Guarded executor

The prepared executor is
`scripts/transition_early_hypothesis_shared_control_20260909.py`.  Its default
mode is read-only; `--dry-run` passed against the live frozen metadata with
`mutated: false`.  Synthetic validation is available with
`--self-test` and passed.  The live path requires both `--apply` and
`--confirm-live-transition`, backs up local and remote receipts, writes a
pre-stop intent receipt, verifies exact PIDs/argv/no-child ownership, stops
only the four local observers/watchers and two remote waiting controllers,
rechecks their absence and the no-start markers, then performs the rebind.
It relaunches the treatment controller with a new plan-bound dispatch receipt
before starting the v2 capture watcher and observer.  A partial state receipt
blocks implicit retry; the live path has not been executed.

## Root dashboard preparation (13:05 UTC)

The worktree dashboard now accepts an explicit `SKIPPED_REFERENCE.json` from
its configured early-control archive. It independently checks both the skipped
and reference plan hashes, all three run IDs, the pre-inference declaration,
and absence of STARTED/COMPLETED/TERMINAL markers on the skipped control.
The receipt therefore also requires `skipped_plan_sha256`.

A valid receipt leaves skipped scores unavailable, clears skipped task rows,
keeps reference identity separate, and uses the treatment's lifecycle and a
15-task progress denominator. It does not copy the native control score into
the unexecuted run. No receipt means the existing pair view remains unchanged.
This dashboard change does not perform the queue transition.

Root validation: 20 dashboard tests passed, including wrong-reference-hash and
contradictory-STARTED rejection. The inline JavaScript parsed successfully with
Node. Browser inspection confirmed the existing top current-run card, but the
new shared-reference view is not yet deployed or visually verified.

## Capture-version dashboard repair (root, 13:09 UTC)

The candidate reader previously hardcoded `CONFIG.json` and `executions/v1`.
It now supports the exact early-treatment `CONFIG.executionv2.json` path only
when `WATCH_LAUNCH.json` binds its argv and SHA-256. It requires matching v2
status/run identity before reading v2 predictions, and never substitutes v1
predictions or scores. Other arms retain their original paths.

Root ran 27 local-research/early-hypothesis dashboard tests successfully,
including stale-v1 rejection and v2 score lookup, then restarted the dashboard.
The live API still correctly shows both actual early arms queued, no scores,
and v1 captures; no shared-reference receipt or queue transition exists yet.

Executor review is pending. Root identified missing controller relaunch and
local skip-receipt installation in its draft, plus a cross-filesystem rename
risk. The draft must not be applied until these are resolved and verified.

## Applied and verified by root — 13:16 UTC

Root corrected generated remote-probe construction (undefined roots and NUL
argv splitting), added an execution test against actual `/proc`, and verified
all six waiting processes and absence of remote STARTED markers. Seven
transition tests passed. The first apply attempt refused a transient observer
child before making changes; retry after that child exited completed.

Duplicate early control is now `skipped_reference` with no score. Early
treatment controller PID 854396 is queued after native treatment. Capture v2
watcher 1707845 and observer 1707862 are alive, with `waiting_for_started` and
no capture error. The live dashboard validates the shared reference and new
dispatch receipt. Active native control 687867, native treatment waiter 687870,
and downstream single-call waiter 710016 retain their original identities.
Old early controllers 705011 and 705018 are gone. No model settings changed.

The authoritative post-transition receipt, including new plan/command/manifest
hashes, is [ROOT_POST_TRANSITION_VERIFICATION.json](/media/jcole75/8T/arc2026-runs/opencode_early_hypothesis_shared_control_transition_20260909/ROOT_POST_TRANSITION_VERIFICATION.json).
Earlier preparation/review sections above are historical, not current queue state.
