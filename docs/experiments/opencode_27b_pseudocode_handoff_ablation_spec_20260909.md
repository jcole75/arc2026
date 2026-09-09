# Matched 27B pseudocode-handoff ablation preparation

Prepared 2026-09-09 UTC as a CPU-only artifact. No model, proxy, solver,
Docker container, queue, remote bundle, or GPU was started. The generated
pair is intentionally not dispatchable for the current runtime target.

## Existing evidence and decision

The recovered teacher handoff contains 14 protocol-clean entries from the
original random15 panel. Task dd6b8c4b failed teacher delivery and is retained
as an explicit excluded task. The existing recovered-coder contract already
provides a useful same-handoff coder comparison, so a new pair would only
isolate the remaining contrast between the autonomous coder and the
pseudocode-fed coder.

That contrast is not a viable route to the current charged target. The
matched-original target is 1050.2663223743439 seconds. The full teacher
startup-inclusive charge is 3964.9109160900116 seconds before either coder
runs. Therefore even a coder taking zero seconds cannot satisfy the charged
target. The preparation receipt records
dispatch_recommendation=do_not_dispatch_for_runtime_target. The pair could
still answer a quality or attribution question after the runtime objective is
changed to amortize/reuse teacher work, but it should not consume another full
teacher run for the present score-per-hour goal.

A targeted search of the existing experiment records found the prior
cross-model teacher plan and native scripted teacher smoke, but no completed
single-call 27B public teacher result that would make this a duplicate cheap
comparison. The cross-model teacher is the same multi-stage RLM-style source
of the 3964.910916-second charge, so it does not provide a cheaper baseline.

## Factor and denominator

The control and treatment use byte-identical copied runtime files, model/server
settings, root context/output limits, seed, compaction routing, autonomous
artifact contract, full challenges.json, and full empty_baseline.json.

The only generation-policy difference is:

- control: no --pseudocode-handoff;
- treatment: the same coder command plus
  --pseudocode-handoff handoff_full15.json.

Both commands carry the same sorted 14-task --allowed-task-ids list. This
is a cohort-control argument, not the treatment. The full 15-task panel remains
in both bundles so a future host scorer keeps the original denominator:
21 eligible query rows are run, the excluded task contributes zero, and the
excluded task's two rows are not silently removed from the denominator.

The generated full-panel handoff has 14 real teacher entries and one
schema-required sentinel for dd6b8c4b. The sentinel is never scheduled by
the common allowlist. It contains no query output or label. The source cohort
handoff and generated full handoff are content-hash bound.

## First-write instrumentation

Each bundle includes the existing label-safe
scripts/analyze_opencode_source_delivery_timing.py. After a future terminal
stage, it can read <task>/.sandbox/solver.events.jsonl and record the first
completed native solver.py write/edit timestamp and event ordinal. Shell
path candidates are not counted as durable writes and event payloads are not
emitted. This distinguishes delayed artifact delivery from a solver that never
published code without changing the model prompt.

## Prepared artifacts

Generator:
scripts/prepare_opencode_pseudocode_handoff_ablation.py

Focused tests:
tests/test_prepare_opencode_pseudocode_handoff_ablation.py

Preparation receipt:
/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_pseudocode_handoff_ablation_random15_20260909/PAIR_PREPARATION.json

Pair specification:
/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_pseudocode_handoff_ablation_random15_20260909/PAIR_SPEC.json

Control bundle:
/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_pseudocode_handoff_ablation_random15_20260909_control/bundle

Treatment bundle:
/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_pseudocode_handoff_ablation_random15_20260909_handoff/bundle

The two bundles have the same patched driver hash
39415725a215892648cf7d10a497e2be1130ce3391a610b489d51bb70d71c23c.
The control manifest hash is
7b0f037f2df0e123271f0adb1d616ff3508b1411988718a1beaf83f0e4d6418d;
the treatment manifest hash is
1f9e1eaa60397fbafdc63c2b612acc3aeb90703c9cca3e857dbb48f8e17b37ea.
The common full handoff SHA-256 is
b47324dc4b5c89a2d3587d9db8e46a968ebc3293d90f8c685cb1d59ffedd8606.
The common normalized command SHA-256, after removing bundle/output/capture
identities and the treatment handoff flag, is
37e8e9d3ce1847c49fa1185724af4edf1138e30b22d366dab8d3e26660f9ed1c.

Both plans have status_at_freeze=prepared_not_dispatched, no predecessor
assignment, and no QUEUED, STARTED, dispatch, terminal, or completion marker.
Any future dispatch would need an explicit predecessor and a fresh port/ownership
check; this preparation receipt does not authorize one.
