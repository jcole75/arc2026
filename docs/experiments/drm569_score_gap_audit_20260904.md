# DRM 5.69 versus 13.61: configuration audit

## Finding

**Terminal update:** the unchanged published recipe completed locally at
6.0/30 official points, 4 exact tasks, and 10/50 query hits, with no both-empty
queries. The historical selected recipe was 5.5/30, also 4 exact and 10 hits.
Nine query hits overlap; each recipe uniquely hits one other query. None of
the ten task groups is identical between runs. Only one query prediction row
is identical, despite similar hit coverage. This is not a controlled ablation,
but it does not reproduce a severe failure of the submitted recipe.
`scripts/compare_drm569_terminal.py` reproduces the aggregate comparison after
terminal gates, without emitting solution grids.

The g3 notebook did not reproduce the locally selected g3/1750 adaptation
budget. It specified 1750 **epochs** and a 1750-update **maximum**, while the
local winner specified 3500 epochs and the same 1750 maximum. The archived
trainer computes its target as:

`min(max_steps, int(epochs * total_groups * mean_puzzle_examples / batch_size))`

For three tasks with three demonstrations each, this is 1312 updates, not
1750. For means of 3.333 and 3.667 it is 1458 and 1604. Four demonstrations
per task are required to reach the cap with the submitted g3 settings.
Increasing the materialized augmentation pool does not multiply total_groups:
transformed versions remain alternatives inside each parent group.

The CPU reproduction executes the estimator function extracted from the
downloaded code dataset, without importing training code or using a GPU.
On the ten frozen local cohorts it computes 13704 updates under the submitted
epoch setting versus 17500 under the local setting (21.7% fewer). Saved local
checkpoints independently confirm step_1750 in all ten cohorts. This is a
counterfactual on local metadata, NOT a measurement of hidden Kaggle updates.

The g30 notebook's 3200 epochs, batch32, and 3200-update cap do reach that cap
for a 30-task group averaging three demonstrations. Thus the same epoch/cap
confusion has a materially different effect at g3 than at g30.

## What was ruled out or remains uncertain

- Inherited defaults correctly specify Adam-Atan2, LR6e-5, cosine decay to
  6e-6, and EMA0.999. Absence of explicit LR overrides is NOT an established
  mismatch. The runner recalculates warmup as 1/7 of the shorter target, and
  cosine decay uses that target too, so under-updating changes the entire
  adaptation trajectory.
- AIRV8 versus128 alone changed the frozen local result from5.5 to6.0/30.
  The AIRV8 replay exactly matched the historical submission. This weakens
  an AIRV-only explanation but does not quantify its hidden-set effect.
- The local winner used identity-only materialized data (pool0) with online
  augmentation. The notebook used pool583 AND online augmentation. This is
  another real recipe difference; no causal score attribution established.
- Training/evaluation seeds, grouping/partition policy, runtime revision and
  determinism differ. Extensive existing group/horizon studies selected g3;
  a general claim that g30 is superior contradicts that development evidence.
- The hidden branch selects the competition test challenges and does not
  apply the public task limit. The notebook's deadline is12h (10min buffer),
  not3h. The reported3h runtime is not evidence of a configured3h cutoff.
- Development selection on the same30 tasks may not generalize. Neither a
  21.7% local update deficit nor these source differences prove the entire
  5.69-to13.61 leaderboard gap. Hidden logs are unavailable.

## Earlier proposed causal check (superseded by terminal reproduction)

The below update-only experiment was proposed before scoring. It is not the
automatic next launch: the recipe did not score worse locally. First resolve
whether remaining hardware/runtime and evaluation-population differences can
explain the gap; a pool/update ablation cannot by itself reproduce a regression
that is absent on this development panel.

### Live reproduction observation (first cohort; no test scoring)

The unchanged published runtime completed its first cohort at **1356 actual
updates**, below both the1604 estimated target and1750 configured cap. Its
`finetune_report.json` records1750 epochs,1356 consumed batches/optimizer steps,
and a final `step_1356` checkpoint. The runner proceeded through AIRV and into
cohort0001 normally. This is operational evidence of a further effective-budget
shortfall, not yet evidence of a low test score. Preserve the reproduction as-is;
do not fix epoch sizing or sampling mid-run.

`scripts/audit_drm569_sampler_count.py` independently reproduces exactly1356
full batches from the archived sampler and support-index arrays on CPU. The
sampler consumes a parent visit even when only part of its demonstrations fits
in the remaining batch space. The estimate counts all demonstrations per visit;
packing can discard some, so it overestimates realized updates. No grid values
or query solutions are needed for this count. This explains the early ending
mechanically; it does not establish its effect on test score or implicate pool583.

Use the same frozen tasks, grouping, weights, views, seed and runtime, and
vary only the effective update target: submitted epoch-derived targets
versus exactly1750 updates. Score only once both generation arms freeze.
Do not repeat a generic group-size sweep. Separately isolate pool0 versus583
if the update-budget comparison does not explain the local regression.
This audit does not authorize a new GPU training job or Kaggle submission.
The already authorized inference batch128 comparison is left unchanged.

For future packaging, resolve epochs automatically from cohort metadata and
assert actual completed updates equal the intended target; a max-step cap is
not a guarantee. Pin the remaining winning settings rather than just g3/1750.

## Evidence

### Multi-GPU source inspection after terminal reproduction

The published `kaggle_drm_runner.py` uses a shared work queue, serialized dataset
construction (because the converter seeds process-global NumPy), and a state
lock around task-row merges and atomic submission/report writes. Every worker
is joined before final serialization. Each subprocess receives a copied
environment with its own CUDA_VISIBLE_DEVICES token. This inspection found no
obvious last-worker-overwrites-all-results handoff bug. It is source evidence,
not a four-GPU execution test or proof of hidden-run completion.

An important observability limitation remains: unless fail_on_partial is set,
some cohort failures can yield process exit 0 provided at least one cohort
completed. The artifact retains fallback rows for failed groups, so a successful
Kaggle completion alone does not establish full DRM coverage. The local run
had all ten groups complete, but cannot rule out hidden-only failures. A CPU
concurrency/failure-injection test of the exact worker closure is the next safe
check; do not infer that such failures actually happened from this possibility.

The CPU test now passes: `tests/test_drm569_published_worker.py` extracts the
exact archived worker AST and runs four overlapping workers over 12 synthetic
groups, both normally and with one injected run failure. Each group is consumed
once, completed rows are retained monotonically in submission snapshots, and
only the injected failed group's row remains fallback. Seven tests pass with
the terminal audit suite. Model execution, disk atomicity, GPU allocation and
actual hidden-run resource failures are not covered by these mocked tests.

The notebook bootstrap prefers `drm.zip` over the expanded `drm/` directory.
A complete read-only listing of the currently published code dataset found
2274 files and no zip files, so no currently published zip shadows the 64
expanded runtime files used locally. Exact historical mounted-version identity
remains unverified. The bootstrap dependency checker uses lower-bound ranges
and does not pin Torch; local reproduction therefore verifies published source
and recipe, not binary environment equivalence to the scored rerun. Checkpoint
resolution validates declared manifest size/hash when present, but the historical
mounted model manifest must still be tied to the local checkpoint before claiming
full artifact equivalence.

Published model identity check completed: the currently published dataset
`jcole75/arc2026-drm-w1280-step1600k` contains a 493557903-byte step_1600000
and a 246-byte checkpoint_manifest.json, both dated August15. Its declared SHA
`d4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00`
matches a fresh SHA256 of the local reproduction's base checkpoint exactly.
Only the small manifest was downloaded; no model download or GPU use occurred.
This removes a current published-versus-local base-weight mismatch, without
claiming access to the hidden run's historical mounted files.

- `scripts/audit_drm569_update_budget.py` (CPU checks and reproducible estimator)
- `eval_out/drm569_update_budget_audit_20260904/audit.json`
- That directory retains downloaded code/config files and their SHA256 values.
- Dataset: `jcole75/arc2026-drm-w1280-code-20260814` (downloaded files report
  August15 publication; exact hidden mounted version not independently exposed).
- 5.69 source: `/tmp/drm569-review/drm-w1280-airv8-group-3-1-75k-bs12-paper-r.ipynb`
- 13.61 source: `/tmp/drm1361-review/drm-w1280-airv128-group-30-3-2k-paper-run.ipynb`
- Local winner: `/media/jcole75/8T/arc2026-runs/drm_w1280_step1600k_projected_group_best_20260822_v2/g3_s1750_total17500`
- Existing group-size/horizon/schedule evidence: `docs/RESULTS_2026_WRITEUP.md`, sections75–77.
