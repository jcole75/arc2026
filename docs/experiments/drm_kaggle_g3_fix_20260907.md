# DRM group-3 Kaggle regression: repair and evaluation

The user initially authorized fixing the standalone DRM notebook and running
12 public evaluation tasks on Kaggle. After reviewing the repair, the user
explicitly authorized submitting it. Existing local GPU workloads are not
used by this work.

## Competition submission

On 2026-09-07 at 22:57:52 UTC, verified version **4** of
`jcole75/drm-g3-1750-pool0-airv128-audited` was submitted to
`arc-prize-2026-arc-agi-2` as submission **56085712**. Kaggle accepted it and
initially reported **PENDING**. On 2026-09-08, an authenticated refresh
confirmed **COMPLETE** with public score **15.69**, no error description,
and no private score. The submission record points to script version ID
**348068493**. The user observed approximately **8h50m to 9h01m** elapsed;
that runtime is user-reported because the submission API does not expose it.
The refreshed record is saved in
`eval_out/drm_fix_20260907/competition_submission_v4_scored_20260908.json`.

Immediately before submission, authenticated remote metadata confirmed
current version 4, and its executable source matched the audited version's
SHA-256 `02f61ddde07e22a582c8b3c34678bf3d0bc72f08a1f4b54cf0985aceb8c200a4`.
The private, offline L4x4 settings and both visible-run audit passes were
verified. An independent static review confirmed that the hidden rerun uses
all hidden challenges, a 43,200-second deadline with a 600-second buffer,
and no visible task cap or solution-file access. The authenticated submission
record and preflight evidence are saved in
`eval_out/drm_fix_20260907/competition_submission_v4_receipt.json`.

The sections below describe the repair and evaluation completed before this
competition submission. The 15.69 result confirms recovery above the earlier
13.61 public score; hidden per-task coverage and the exact earlier failure
remain unavailable.

## Verified score history

Authenticated Kaggle submission history was read on 2026-09-07:

| Submission | Notebook version | Public score |
| --- | --- | ---: |
| 56036668 | DRM G3 1750 Pool0 AIRV128 Audited, v2 | 4.44 |
| 55928563 | DRM W1280 AIRV8 group3, v1 | 5.69 |
| 55634078 | DRM W1280 AIRV128 group30, v3 | 13.61 |

The freshly pulled group-3 notebook's code exactly matches the local audited
candidate: 3500 materialized epochs, maximum 1750 updates, batch12, pool0,
AIRV128/batch32, Adam-Atan2, EMA0.999, seed20260817. Its visible branch performs
only a structural smoke; it does not train or infer. Remote pullbacks and a
receipt are retained under `eval_out/drm_fix_20260907/`.

## Confirmed resource-retention defect

The published runner retains every completed cohort's final EMA checkpoint
and recovery state. Two independently inspected completed group-3 cohorts
each retain 164,526,676 bytes of inference weights plus 657,949,655 bytes of
training recovery state: approximately 0.766 GiB per cohort. Forty cohorts
therefore retain about 30.64 GiB before other output. The full 240-task Kaggle
rerun needs eighty group-3 cohorts (about 61.28 GiB), whereas eight group-30
cohorts retain about 6.13 GiB under the same dense-weight layout. The
[competition data description](https://www.kaggle.com/code/junaid512/arc-agi-enhanced-solution/input)
specifies 240 unseen rerun tasks, combining the two 120-task hidden sets.

[Kaggle's notebook documentation](https://www.kaggle.com/docs/notebooks)
specifies a 20 GB saved-output allowance. This is distinct from the live
filesystem's free space. Accumulation is a concrete deployment defect, but
without hidden-run logs it does not prove an ENOSPC failure caused 4.44.
The runner can also preserve fallback predictions and exit successfully after
some cohorts fail; a completed Kaggle status is not a full-coverage guarantee.

The September 7 eval12 telemetry now independently measures a live writable
filesystem of **20,957,446,144 bytes**. Four repaired cohorts reclaimed
3,303,016,908 bytes, reducing used space from a peak of 3,309,191,168 bytes to
6,578,176 bytes. Thus the live capacity problem is confirmed in the current
Kaggle environment; the exact point of failure in the earlier hidden run
remains unobserved.

The repair must release large cohort artifacts only after the group's
predictions and terminal report have been durably written. Predictions,
training reports, settings, logs, and cleanup receipts remain available.
Local research defaults must retain checkpoints for follow-up experiments.

## Selected-recipe mismatch

The selected local group-3 winner records deterministic CUDA training with
Flash SDPA and input-order grouping. The published 64-file runtime predates
that deterministic training support, and the candidate inherits cost-balanced
grouping. Environment flags alone cannot enable code absent from the runtime.
The repaired package therefore adds the existing deterministic implementation
as a surgical overlay and selects input-order groups. Hidden task membership
still differs from the original frozen development partition; matching these
settings is not proof of identical training trajectories or hidden accuracy.

The selected run has nonzero StableMax training losses and genuine 1750-step
EMA checkpoints. The unrelated persistent-memory no-learning failure does
not explain this submission. The audit found no EMA loading defect.

The historical 13.61 recipe also differs in training batch (32 versus 12),
materialized augmentation pool (300 versus 0), training/evaluation seeds
(0/20260803 versus 20260817/20260817), and AIRV inference batch (128 versus 32).
Group size alone was therefore never an isolated leaderboard comparison.
The model configuration, known checkpoint contents, AIRV count, augmentation
geometry, EMA, and Docker image match. The paired eval12 control below holds
the newer group-3 recipe constant apart from the stated repairs.

## Verification protocol

Use the first 12 lexicographic IDs from the mounted public evaluation challenge
file, selected without reading query solutions. These are 12 tasks, which can
contain more than 12 query outputs. Freeze their challenge-only JSON and run
the normal hidden runner branch against that file. Read public solutions only
after generation has ended. Actual competition reruns continue to use all
tasks in the real hidden challenge file.

Require complete task/query coverage, per-group training reports proving 1750
actual optimizer updates, matching final checkpoint metadata, no nonfinite
training losses, and resource-cleanup evidence. Record task-macro top-two
points and query hits separately. A 12-task visible score is a diagnostic
result, not a new leaderboard score or a guarantee of exceeding 13.61.

## Deployment

Private dataset `jcole75/arc2026-drm-verified-code-20260907` is ready. Its
manifest pins 65 runtime files: the original 64-file snapshot with surgical
runner and finetune edits plus the new retention helper. No unrelated working
tree code was packaged. The patch scripts are
`scripts/patch_drm_runtime_retention.py` and
`scripts/patch_drm_deterministic_runtime.py`; staging uses
`scripts/stage_drm_verified_runtime.py`.

Version **3** of `jcole75/drm-g3-1750-pool0-airv128-audited` was pushed and
started on 2026-09-07 around 20:33 UTC. Pullback confirms exact notebook source,
`NvidiaL4`/`nvidiaL4`, private/offline settings, and Docker image digest
`37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461`.
The visible solver deadline is two hours; the saved kernel and actual hidden
branch retain twelve hours with a ten-minute hidden buffer.

The materialized epoch count stays 3500, matching the selected recipe. The
old `auto` epoch estimator is not used: it ignores sampler packing loss and
could reintroduce the already documented update shortfall. Terminal reports
must prove 1750 actual updates rather than treating the cap as evidence.

A CPU simulation of the frozen sampler confirms that 3500 epochs reaches
1750 updates for full three-task cohorts with at least two support pairs per
task. It does not guarantee this for an incomplete final cohort: support
counts `[2, 2]`, `[2, 3]`, and `[2]` yield 1166, 1400, and 583 updates. This
pre-existing edge case does not affect the four full cohorts in this test.
Arbitrary task counts need a separate tail-cohort epoch adjustment; the
current audit detects the shortfall. Do not generalize the eval12 check to
every possible cohort partition. The official ARC-AGI-2 dataset description
lists 120 tasks in each hidden evaluation set, a count divisible by three
([dataset structure](https://arcprize.org/arc-agi/2)).

The retention runner tests passed (57 tests); the final combined deterministic
overlay, eval12 wrapper, independent auditor, and coverage checks passed
(46 tests). Ruff passed for the repair scripts and tests. The generated scorer
also passes a partial-task example: half of one two-query task plus all of a
one-query task yields 75%, not 50% whole-task accuracy.

Live log: `eval_out/drm_fix_20260907/kaggle_v3_live.log`. Version 3 completed
generation with all four cohorts at 1750 updates, but its notebook status is
**ERROR**: the new wrapper mistook intentionally unused structure-score
sentinels for numerical instability. No new competition entry was submitted.

The frozen evaluator writes negative infinity in `structure_score` when no
structure score is available. The vote-ranking recipe uses `support_aux=none`.
All 1759 reported nonfinite values were those sentinels; no training-log
nonfinites were found. The cohort audit passed. The corrected wrapper and
independent audit must recognize only this narrow, source-proven sentinel
case before any scoring labels are read. Original downloaded artifacts remain
unchanged under `eval_out/drm_fix_20260907/fixed_v3_output/`.

The measured 35.5-minute TTT stage for one four-GPU wave projects to roughly
11.8 hours of training across eighty cohorts, before AIRV inference. This is
an estimate, not a measured full hidden run. A compile-only throughput probe
was registered before reading evaluation labels in
`eval_out/drm_fix_20260907/compiled_probe_protocol.json`; solver settings other
than the existing compile switch remain fixed for that probe.

The independent, corrected audits of baseline v1 and repaired v3 both pass.
Each scored **2.8333333333/12 task-macro points (23.611111%)**, with **4/20 query
hits** and **two fully solved tasks**. Each cohort supplied 71 finite training
loss samples and exactly 1750 updates at batch12, with AIRV batch32 and no
input-copy fallback attempts. Baseline verified 64 runtime hashes; repaired
verified 65. Both original wrapper failures remain recorded and unmodified.
The explicit `--recheck-verification` path accepts only the exact sentinel
false-positive failure combination, rescans all raw JSON and logs, and still
requires all other independent generation gates before scoring. Evidence is
in each output directory's `independent_audit.json` and
`eval_out/drm_fix_20260907/paired_eval12_comparison.json`.

Version **4** of the production candidate was pushed around 21:35 UTC with
only `DRM_COMPILE=true` added to the solver configuration and the corrected
audit. It uses PyTorch's default compilation mode, preserving support for the
live recurrent carry. The exact remote source and metadata were pulled back
and verified in `eval_out/drm_fix_20260907/fixed_v4/`. The run is **COMPLETE**;
its live log is `eval_out/drm_fix_20260907/kaggle_v4_live.log`. The source is
`notebooks/arc-2026-drm-eval12-compiled-kaggle.ipynb`.

## Final verified result

Kaggle version 4 completed successfully. Both the on-Kaggle wrapper and the
independent downloaded-artifact audit pass without any audit override. All
65 runtime hashes match; all four persisted run specifications prove compile
enabled; all four groups completed exactly 1750 updates at batch12 with
AIRV128/batch32, finite nonzero losses, and no input-copy fallback attempts.
All 12 tasks and 20 query outputs are covered.

| Visible eval12 run | Task-macro score | Query hits | Solver elapsed | Disk used at completion |
| --- | ---: | ---: | ---: | ---: |
| Original 4.44 recipe control | 23.6111% | 4/20 | 45m37s | 3.310 GB |
| Retention + selected deterministic recipe, eager | 23.6111% | 4/20 | 49m23s | 0.0066 GB |
| Final compiled repair, Kaggle v4 | 20.8333% | 3/20 | 31m41s | 0.305 GB |

The compiled repair is 35.84% faster than the repaired eager run. It reclaimed
3,303,555,172 bytes and peaked at 3,605,716,992 bytes on the measured
20,957,446,144-byte filesystem. Four shared per-GPU Inductor caches remain
available for later cohorts; they are not duplicated once per cohort.

The compiled run scored one fewer query, equivalent to 1/3 of a task point,
than both eager runs. All three fully solved two tasks. The compile-only
change was registered before either eager score was read; no subsequent
settings were tuned to this evaluation panel. This is a throughput and
coverage repair, not evidence of an accuracy gain on these 12 tasks.

Twenty times the measured compiled solver duration is **10h33m40s** for
240 tasks, versus **16h27m40s** for the eager repair. This is an extrapolation
using the panel's query mix and repeatedly charging first-wave compile cost,
not a full hidden run. The production solver retains its 12-hour deadline
and 600-second finishing buffer. Exact recovery of the earlier leaderboard
score, or a result above 13.61, remains unverified until a scored competition
rerun. At the end of visible verification, no new competition submission had
been made; the subsequent authorized submission is recorded above.

Final evidence:

- `eval_out/drm_fix_20260907/fixed_v4_output/independent_audit.json`
- `eval_out/drm_fix_20260907/fixed_v4_output/verification.json`
- `eval_out/drm_fix_20260907/runtime_comparison.json`
- `eval_out/drm_fix_20260907/audit_receipt.json`

```bash
.venv/bin/python scripts/audit_drm_eval12_download.py \
  --download eval_out/drm_fix_20260907/fixed_v4_output \
  --manifest dist/drm-verified-runtime-20260907/runtime_manifest.json \
  --variant fixed --expect-compile
```

A separate private control, `jcole75/drm-g3-1750-eval12-baseline-20260907`
version 1, was launched around 20:44 UTC. It uses the unchanged 4.44 recipe
and original 64-file runtime against the same first-12 panel, with the same
Docker digest, checkpoint, batch12, AIRV128/batch32, and seeds. Both recipes
were frozen before either scored. Differences are deterministic TTT,
input-order versus cost-balanced grouping, and completed-cohort retention;
this is a combined deployment comparison, not an isolated factor ablation.
The control has a two-hour kernel limit and is a diagnostic notebook, not the
production submission candidate. Its live log is
`eval_out/drm_fix_20260907/kaggle_baseline_v1_live.log`.

Independent terminal verification after downloading the version's output:

```bash
.venv/bin/python -m kaggle kernels output \
  jcole75/drm-g3-1750-pool0-airv128-audited \
  -p eval_out/drm_fix_20260907/fixed_v3_output \
  --file-pattern '.*\.(json|log|py|yaml|yml|txt)$' --page-size 200
.venv/bin/python scripts/audit_drm_eval12_download.py \
  --download eval_out/drm_fix_20260907/fixed_v3_output \
  --manifest dist/drm-verified-runtime-20260907/runtime_manifest.json \
  --recheck-verification --expect-no-compile
```

The independent auditor validates downloaded runtime hashes, exact task
selection, deterministic Flash, actual update counts, EMA metadata, finite
nonzero logged training losses, storage reclamation, and equality of each
merged prediction with its cohort output before loading local scoring labels.
Its synthetic tests include unequal query counts and corruption cases. The
final focused auditor run passes 23 tests, including the original-runtime
control and rejection of an OOM batch backoff being mistaken for the selected
batch12/AIRV-batch32 recipe.

The generator now chooses the verified runtime and manifest by default for
`--variant fixed`, and the original runtime for `--variant baseline`. Eleven
generator tests pass. The exact deployed code hashes are recorded separately
in `eval_out/drm_fix_20260907/audit_receipt.json`; later generator additions
strengthen audit metadata without changing the running solver recipes.

The fixed CLI now defaults to compilation, and the baseline CLI defaults to
eager execution. The legacy `scripts/create_drm_audited_candidate.py` command
delegates to the corrected compiled builder. The canonical
`notebooks/arc-2026-drm-audited-candidate.ipynb` executable code and metadata
match the verified Kaggle v4 source; the old frozen `build()` API remains
available only as the base for reproducible historical comparisons.

```bash
.venv/bin/python scripts/create_drm_eval12_candidate.py \
  --variant fixed --compile \
  --output notebooks/arc-2026-drm-eval12-compiled-kaggle.ipynb
```
