# Post-selection missing-candidate repair contract

Status: frozen and launch-ready, but not launched. Run this only after the
selected precommit-cap full holdout30 c8 arm is naturally terminal, independently
scored, audited, and archived. The repair must not overlap that full30 evaluator.

## Frozen implementation

| Artifact | SHA-256 |
| --- | --- |
| `scripts/prepare_opencode_missing_candidate_repair.py` | `8fd98a0b46ae5ae90fcd14da18dcf906117350f11c5310b46016b0f53e6e4bba` |
| `docs/experiments/post_selection_missing_candidate_repair_policy_20260827.json` | `52255b1e2bfdf5f59558c15c374c37160f10386309e37a0bd68ee65366e9838c` |
| policy canonical JSON | `d487101000c62189f2dbe77be4217bfbb07db8477ef3a332c08c851b3afdf7c6` |
| `src/tests/test_prepare_opencode_missing_candidate_repair.py` | `b097c869251d81437a8a33b949773d79e1921321df74d3ee61789e20994ed796` |

The selection is deterministic and label-free. A whole task is eligible only
when the terminal primary record has an error or at least one query has a
missing, invalid, placeholder, or input-copy `attempt_1`. A task missing only
`attempt_2` is not eligible. Select at most six tasks, with task errors first
and then shortest visible task cost; task-manifest order is the final tie
breaker. Every selected task remains atomic across all of its test inputs.

The primary submission reconstructed from the selected full30 task artifacts
is the repair run's NVARC input. Valid primary slots are immutable. Finalization
may fill only empty slots and rejects placeholders, input copies, duplicate
candidates, any mutation of a kept primary slot, a nonterminal repair, a failed
workspace preflight, a successful forbidden tool access, or any recorded
solver-output inspection. Combined records are rewritten to match the
fail-closed merged submission exactly, so dashboard scoring cannot count a
candidate that the merger rejected.

The concrete repair plan cannot be hashed before the selected full30 arm is
terminal because its primary path, records hash, and selected task IDs are
terminal outputs. The policy and generator above are the frozen plan contract.
`prepare` writes the concrete plan, primary-slot fingerprints, selection
manifest, dashboard settings, and host-only scratch symlinks atomically;
`validate` then freezes and verifies their hashes before launch. An identical
rerun is accepted, while changed artifacts fail closed.

## Registered limits and expected value

- Global concurrency: 6 whole tasks.
- Precommit timeout/output-independent stage cap: 900 seconds.
- Solver stage timeout: 4,500 seconds.
- Recovery and final-direct stages: one second each, effectively disabled.
- Protocol inherited from the selected full30 plan: `airv-mode=single`, xhigh,
  65,536 context, selected 24K or 32K precommit output cap, 32K solver output,
  unrestricted precommit reasoning, no format repair, no tool-first/feed/
  reconcile flags, bubblewrap, isolated network, and loopback vLLM only.

Retrospectively applying this exact task-selection and time-cap policy to the
completed c8 primary (`13.6666667/30`) and independent c30 artifacts selected
six tasks and recovered `4c416de3` (+1), `7b0280bc` (+1), and `d35bdbdc`
(+1/3). The bounded union was `16.0/30`: +2.3333333 task points, +7.7778
percentage points, and three query hits. The six capped requests totalled
28,472.97 request-seconds; with c6 the prospective wall bound is about 90
minutes. This is post-hoc cross-concurrency/seed evidence, not a guaranteed
gain. Register +2.0 task points as the production target and +2.3333333 as the
stretch result; stop and report rather than broadening selection after seeing
labels.

## Terminal preparation and preflight

Use one new remote root on the host that ran the selected full30 arm:

```bash
PRIMARY_PLAN=/home/ubuntu/arc2026/eval_out/<selected-full30-plan>.json
PRIMARY_ROOT=/home/ubuntu/arc2026/eval_out/<selected-full30-root>
PRIMARY_ARM=full30_pre24k  # or full30_pre32k
REPAIR_ROOT=/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_postselect_missing_repair_c6_20260827
CHALLENGES=/home/ubuntu/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json
POLICY=/home/ubuntu/arc2026/docs/experiments/post_selection_missing_candidate_repair_policy_20260827.json

cd /home/ubuntu/arc2026
env PYTHONPATH=. /usr/bin/python3 scripts/prepare_opencode_missing_candidate_repair.py prepare \
  --policy "$POLICY" \
  --primary-plan "$PRIMARY_PLAN" \
  --primary-run-root "$PRIMARY_ROOT" \
  --primary-experiment "$PRIMARY_ARM" \
  --challenges "$CHALLENGES" \
  --output-root "$REPAIR_ROOT"
env PYTHONPATH=. /usr/bin/python3 scripts/prepare_opencode_missing_candidate_repair.py validate \
  --manifest "$REPAIR_ROOT/repair.selection.json"
```

Before `prepare`, require all of the following:

1. The selected full30 arm is terminal with exactly 30 task artifacts and 50
   query rows; its plan, task commands, score, strict score, timings, and sandbox
   audit have been independently verified and archived.
2. No queue orchestrator, fallback evaluator, or OpenCode child remains on the
   host. vLLM is healthy with zero running and zero waiting requests and must be
   preserved.
3. `REPAIR_ROOT` and the dashboard basename below do not exist. Never overwrite
   another run or resume a different command under these names.
4. The challenges file is the input-only 30-task/50-query projection with
   SHA-256 `5407b5acd23b80f303038a5c6094d33238203a527785c998af142cce346cda2c`.
   No solution, scored artifact, prior checkpoint, or external URL appears in
   the selected plan or repair argv.
5. Recompute the frozen implementation hashes above. Verify the inherited
   evaluator/runtime hashes against the selected full30 archive and run
   `py_compile` on the repair generator, fallback evaluator, queue orchestrator,
   OpenCode runner, runtime helper, and parser.
6. Inspect `repair.selection.json`: exactly one to six unique selected tasks,
   all reasons and visible costs present, task/query counts correct, primary
   fingerprints complete, c6 plan, 900/4,500/1/1 timeouts, isolated networking,
   loopback endpoint, and valid dashboard scratch symlinks. Preserve the emitted
   plan/settings/selection hashes in the launch log.

The completed c8 dry-run fixture selected
`446ef5d2,abc82100,f560132c,7b0280bc,4c416de3,d35bdbdc` (11 queries), generated
all six dashboard symlinks, and passed the concrete manifest validator. Those
IDs and its plan hashes are illustrative only; production selection and hashes
must come from the selected terminal full30 artifact.

## Scoped launch and live dashboard

After the preflight succeeds, preserve vLLM and launch only the repair queue:

```bash
cd /home/ubuntu/arc2026
nohup env PYTHONPATH=. /usr/bin/python3 -u scripts/orchestrate_opencode_experiment_queue.py \
  --plan "$REPAIR_ROOT/repair.plan.json" \
  --output-root "$REPAIR_ROOT" \
  --state "$REPAIR_ROOT/orchestrator.state.json" \
  --pid-file "$REPAIR_ROOT/orchestrator.pid" \
  >"$REPAIR_ROOT/orchestrator.run.log" 2>&1 &
```

Immediately verify the PID/command hash, six running jobs (or every selected
job if fewer than six), zero failed jobs, fresh state/records, expected selected
task IDs only, and healthy vLLM requests with no waiting/preemption regression.
Use the emitted task list in the dashboard command:

```bash
python3 scripts/watch_arc_taskgroup_dashboard.py \
  --host ubuntu@<selected-gh200> \
  --records "$REPAIR_ROOT/repair_missing_candidates/aggregate.records.json" \
  --final "$REPAIR_ROOT/repair_missing_candidates/aggregate.final.json" \
  --pid "$REPAIR_ROOT/orchestrator.pid" \
  --scratch-root "$REPAIR_ROOT/repair_missing_candidates/dashboard_scratch" \
  --settings-json "$REPAIR_ROOT/dashboard_settings.json" \
  --task-ids <comma-separated-selected-task-ids> \
  --output /media/jcole75/8T/arc2026-runs/arc-sandbox-c30-dashboard/grouped-gh200-postselect-missing-repair-c6-20260827.html \
  --refresh 5
```

Do not stop an active request inside its configured stage bound. Escalate a
dead orchestrator, stale state, failed-job growth, sustained vLLM errors, or
waiting/preemption runaway. Any stop must target only this orchestrator and its
descendants; never stop or restart vLLM.

## Strict terminal merge and dashboard

Natural terminal requires every selected whole task terminal and every selected
query present. Independently recompute task-macro scoring and run the normal
sandbox/tool-trace audit before finalization. Then run:

```bash
env PYTHONPATH=. /usr/bin/python3 scripts/prepare_opencode_missing_candidate_repair.py finalize \
  --manifest "$REPAIR_ROOT/repair.selection.json" \
  --repair-run-root "$REPAIR_ROOT" \
  --output-submission "$REPAIR_ROOT/combined.submission.json" \
  --output-records "$REPAIR_ROOT/combined.records.json" \
  --output-report "$REPAIR_ROOT/merge.report.json"
```

Finalization must report zero primary mutations, zero successful forbidden
accesses, zero failed workspace preflights, and zero solver-output inspection
attempts. Verify every kept primary candidate SHA-256 against the selection
manifest, rescore `combined.submission.json` independently, and archive the
plan, selection, task artifacts, raw traces, combined outputs, merge report,
scores, and hashes together. Produce a terminal combined dashboard from
`combined.records.json` and `combined.submission.json` at
`grouped-gh200-selected-full30-plus-repair-c6-20260827.html`; report both the
selected full30 score and the merged score so the repair lift remains explicit.
