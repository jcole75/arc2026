# ARC 2026 DRM build

This directory vendors the official DRM repository at the commit recorded in
`UPSTREAM_REVISION` and adds the ARC 2026 pretraining/deployment path.

## Pretraining mixture

`dataset/build_hf_arc_mixture.py` pins and converts the same three Hugging Face
sources used by the T5Gemma long-mix:

- 80% `mindware/nvarc-augmented-rebuilt-v2-balanced`
- 15% `mindware/arc-agi-mega`
- 5% `mindware/nvarc-arc-gen-v2-addon`

The percentages are exact task-family/group counts, because DRM samples a
family first and an example second. The default 50,000-family corpus therefore
contains 40,000 / 7,500 / 2,500 families. `mixture_manifest.json` records the
realized counts, source revisions, examples, skips, and seed.

Sampling is planned from the pinned source manifests instead of stopping a
bounded streaming shuffle early. NVARC v2 preserves its exact ten-component
proportions with deterministic windows spread across the full 3,989,387-row
range. ARC-Gen v2 allocates proportionally across both Parquet shards.
ARC-Mega (whose rows are already shuffled) allocates proportionally across all
190 gzip shards and takes the first valid unique rows for each file quota. The
manifest records component counts, per-file quotas, row groups/files touched,
and SHA-256 plan fingerprints.

Families are stored once. `PuzzleDataset` applies fresh, deterministic D4,
non-background color, and translation augmentation per training view while
sharing one puzzle embedding across all views.

## Checkpoint evaluation

`dataset/build_arc_eval_suite.py` combines ARC-AGI-2 holdout30 and ARC 1.5
hard100 while preserving parent-task boundaries and separate cohort metrics.
It defaults to the full DRM/TRM protocol's 1,000 offline augmentation variants.
The short checkpoint curve uses `--num-aug 0`, leaving support augmentation
online so all transformed supports update the same parent-task embedding.

Unseen ARC tasks must not index the pretraining embedding table directly.
`adapt_and_evaluate_checkpoint.py` instead builds an eval-sized table,
initializes each task from the mean pretrained task embedding, freezes the DRM
backbone, adapts only task embeddings on support pairs, and then scores only
the untouched query outputs. The default is 64 support epochs and a fixed eval
seed for comparable checkpoint curves.

```bash
python3 -m dataset.build_arc_eval_suite \
  --arc2-challenges /path/to/arc-agi-2_evaluation_holdout30_challenges.json \
  --arc2-solutions /path/to/arc-agi-2_evaluation_holdout30_solutions.json \
  --arc15-challenges /path/to/arc-agi-1-5_eval_set_100_hard_challenges.json \
  --arc15-solutions /path/to/arc-agi-1-5_eval_set_100_hard_solutions.json \
  --output-dir data/arc_checkpoint_eval_suite \
  --num-aug 0

python3 adapt_and_evaluate_checkpoint.py \
  --checkpoint /path/to/step_5000 \
  --data-path data/arc_checkpoint_eval_suite \
  --output-dir /path/to/eval-results \
  --adapt-epochs 64
```

## Full TTT and snapshot AIRV

The short checkpoint curve above is not the paper evaluation.  The full path
uses `cfg_full_ttt_airv_eval.yaml` and `finetune_checkpoint.py`: it starts a
fresh optimizer schedule at step zero, trains the trunk and the distinct
per-view puzzle embeddings, maintains EMA 0.999, and writes model-only EMA
snapshots at every completed 10,000-task-epoch boundary.  Run
`evaluate_checkpoint_ensemble.py` on those snapshots in chronological order;
the official ARC evaluator then retains one cumulative inverse-transform vote
pool across snapshots and ranks distinct grids by vote count followed by mean
predicted q.

The checked-in config contains the paper-scale schedule (300,000 task epochs,
30 snapshot boundaries, effective batch 768) while retaining the width-1024
architecture required by this project's checkpoint.  See
`docs/OFFICIAL_FULL_EVAL_PROTOCOL.md` for paper/released-code differences.

The local 24 GiB run is intentionally bounded: 2,000 fresh full-weight updates
at batch 32, followed by one complete original-plus-1,000-view AIRV snapshot.
Inference defaults independently to batch 256 (`DRM_EVAL_BATCH_SIZE=512` opts
into a more aggressive batch). It is one snapshot of the GitHub protocol, not a
claim to reproduce the paper's 30-snapshot number.

```bash
# Build the offline full-view suite (default --num-aug is 1000).
PYTHONPATH=. python3 -m dataset.build_arc_eval_suite \
  --arc2-challenges /path/to/arc-agi-2_evaluation_holdout30_challenges.json \
  --arc2-solutions /path/to/arc-agi-2_evaluation_holdout30_solutions.json \
  --arc15-challenges /path/to/arc-agi-1-5_eval_set_100_hard_challenges.json \
  --arc15-solutions /path/to/arc-agi-1-5_eval_set_100_hard_solutions.json \
  --output-dir data/arc_checkpoint_eval_suite_aug1000

# Safe local TTT -> full one-snapshot AIRV pipeline.
bash scripts/run_local_bounded_full_eval.sh /path/to/pretrained/step_15000
```

For a completed paper-scale adaptation, use the snapshot list recorded in
`finetune_report.json`:

```bash
python3 evaluate_checkpoint_ensemble.py \
  --config-name cfg_full_ttt_airv_eval \
  --checkpoint-list /path/to/adapted/step_a /path/to/adapted/step_b ... \
  --output-dir /path/to/full-airv-results \
  global_batch_size=64
```

Both evaluation entry points now write machine-readable metrics beneath the
requested output directory as well as the voted `submission.json`.

## Kaggle L4x4 submission runner

`kaggle_drm_runner.py` keeps DRM separate from the Hugging Face/Giotto model
pipeline and joins only finished ARC submission rows. This preserves DRM's
native dataset, full-weight EMA adaptation, support-state VICReg, and AIRV
voter without forcing them through an incompatible model-worker interface.

The DRM paper adapted one shared model over the complete target suite. It did
not reset per task. The runner exposes that distinction explicitly:

- `DRM_TASK_GROUP_SIZE=all` uses one whole-suite, single-process adaptation and
  therefore matches the paper's task grouping (but uses only one L4 with the
  current `finetune_checkpoint.py`);
- `DRM_TASK_GROUP_SIZE=auto` (the Kaggle default) targets one shared cohort per
  L4, so each worker adapts jointly over its complete task group and runs one
  combined AIRV pool over that group. It resets each cohort from the same
  pretrained checkpoint, balances whole parent tasks by support-pair and
  test-item cost, and feeds them through a dynamic four-GPU queue. Set
  `DRM_AUTO_COHORTS_PER_GPU=2` only when intentionally requesting two smaller
  recoverable cohort waves per L4; and
- `DRM_TASK_GROUP_SIZE=1` performs independent per-parent-task TTT. Numeric
  values create cohorts of that many parent tasks. Multi-query tasks are never
  split.

Set `DRM_BALANCE_COHORT_COSTS=false` only when challenge-file-order cohorts are
needed for a controlled comparison. The default cost-aware LPT packing is
especially useful because a parent task can contain up to three test items and
therefore require up to three complete AIRV vote pools.

Independent cohorts are a deployment approximation, not the paper's
synchronized data-parallel protocol. They merge predictions, never adapted
weights. The current submission default is the validated width-2048
elastic+edit Adam-atan2 control:
`cfg_full_ttt_airv_support_w2048_c4_elastic_edit_arc2_eval`. The width-1280
Combined-EMA treatment was strongest at 1,000 short-adaptation steps but
deteriorated by 4,000 steps, and its width-2048/3,500-step transfer collapsed
in the exact notebook replay. VICReg remains supported but is off for the
validated deployment recipe.

TTT is budgeted in parent-task epochs, not query items or suite-relative
optimizer steps. `DRM_TTT_TASK_EPOCHS_PER_PARENT=3500` means that every parent
task group is visited 3,500 times; each visit samples one transformed task view
and its support pairs. This keeps per-parent exposure stable when the visible
120-task suite is replaced by the 240-task scored rerun, and it also preserves
the requested exposure if OOM backoff reduces the optimizer batch. The
optimizer-step count is derived from the cohort's support-pair count and final
batch size. `DRM_TTT_MAX_STEPS=0` leaves this task-epoch budget authoritative;
a nonzero value is only an emergency per-cohort cap.

The two augmentation budgets are explicit:

- `DRM_TTT_AUGMENTATION_POOL_PER_PARENT=300` builds the offline transformed
  view reservoir from which each TTT task epoch samples; and
- `DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM=64` evaluates the original plus up to
  64 unique reversible views for every individual test item.

At the end of a visible or local run, the runner automatically scores the
final merged submission when the matching `*_solutions.json` is mounted. It
writes `score_report.json` with attempt-1 and top-2 exact match at both the
query level and whole-task level (all test items must be correct). Hidden
competition reruns never resolve or read a solutions file.

When both values match, TTT and AIRV share one on-disk dataset. When they
differ, the runner builds separate datasets so AIRV support context remains in
the same transformed frame as each query. Multi-query tasks remain one parent
TTT group but incur a complete AIRV vote pool for every query. LR, adversary,
and weight-noise schedules are fractions of each cohort's derived horizon, so
visible and hidden cohorts receive the same per-task treatment after OOM batch
backoff.

The Kaggle default evaluates one final EMA checkpoint to keep AIRV bounded.
Set `DRM_TTT_SNAPSHOT_EVERY=N` to save an EMA checkpoint every `N` optimizer
steps and use `evaluate_checkpoint_ensemble.py` to pool AIRV votes over those
snapshots automatically. The paper used 30 checkpoints at 10K-epoch
boundaries; the step-based knob lets a Kaggle run choose a smaller ensemble
that fits its deadline.

The runner writes a complete copy-input fallback submission before GPU work,
atomically replaces rows after each successful cohort, halves TTT/AIRV batch
sizes on CUDA OOM, and stops starting work before the Kaggle deadline guard.
Before checkpoint hashing or GPU work, it prints a workload plan with selected
tasks, support pairs, test items, cohort waves, derived TTT optimizer steps,
upper-bound AIRV views, and an estimated L4x4 critical path. That initial ETA
uses measured width-1280 planning rates and excludes startup and OOM retries.
Every `DRM_PROGRESS_INTERVAL_SECONDS` (120 seconds by default), each active
worker then reports completed/total TTT optimizer steps or AIRV views, measured
throughput, elapsed time, stage ETA, and deadline time remaining. The live rate
supersedes the planning estimate.

Hidden reruns always auto-select `arc-agi_test_challenges.json`. The
submission-safe `--public-max-tasks` limit is ignored there, while the legacy
`--max-tasks` option is rejected. Resume artifacts live below a fingerprint of
the checkpoint bytes, runtime/config sources, TTT/VICReg settings, and Hydra
overrides, so a newer GH200 checkpoint cannot silently reuse stale rows.
Partial runs keep their valid fallback rows, but a non-deadline failure of
every cohort returns an error instead of silently presenting a 100% fallback
as a DRM run. `DRM_ALLOW_ZERO_SUCCESS=true` opts back into that behavior.

For a faster visible/interactive smoke run, set `DRM_PUBLIC_MAX_TASKS=N` in
`notebooks/arc-2026-drm-kaggle.py`; DRM tasks are selected in challenge-file
order, while every unselected public task remains present in `submission.json`
with the valid copy-input fallback.
Its default is `0`, meaning the complete visible 120-task evaluation suite.
When `KAGGLE_IS_COMPETITION_RERUN=true`, the runner ignores this public-only
limit and automatically uses the complete 240-task hidden suite. It is safe to
leave `DRM_PUBLIC_MAX_TASKS=4` in the notebook when submitting. The visible
notebook execution and scored competition rerun are separate executions; this
limit applies only to the former. The older `DRM_MAX_TASKS` remains fail-closed:
any nonzero value is rejected during a scored rerun rather than silently
truncating it.

With the current width-1280 L4 planning rates, four visible tasks are a roughly
16-minute smoke test and eight are roughly 25 minutes; actual task shapes and
startup can move those numbers. The complete 120-task visible suite estimates
about 6 hours 11 minutes, while a representative 240-task hidden suite
estimates about 9 hours 36 minutes. Use `DRM_PUBLIC_MAX_TASKS=4` for a quick
pipeline check or `8` to exercise a second queue wave without risking any
hidden-rerun truncation.

Local shape/config smoke example:

```bash
PYTHONPATH=. python kaggle_drm_runner.py \
  --challenges /path/to/arc-agi_evaluation_challenges.json \
  --checkpoint /path/to/step_1600000 \
  --output-dir /tmp/drm-kaggle-smoke \
  --submission-path /tmp/drm-kaggle-smoke/submission.json \
  --group-size auto --num-gpus 4 --public-max-tasks 4 \
  --ttt-num-aug 8 --airv-num-aug 8 \
  --ttt-task-epochs-per-parent 4 --ttt-batch-size 8 \
  --eval-batch-size 16 --fail-on-partial
```

For Kaggle, upload the private code dataset, the exact completed GH200
checkpoint, and preferably an offline dependency wheelhouse, then use
`notebooks/arc-2026-drm-kaggle.py`. Build the wheelhouse with the same Python
major/minor used by Kaggle. The push wrapper requests and verifies the L4x4
accelerator class:

```bash
make upload-kaggle
make build-drm-wheelhouse
make upload-drm-wheelhouse
make upload-drm-checkpoint ARGS="--source /path/to/step_1600000"
make push-drm-kaggle-kernel
```

If the current Kaggle base image already satisfies every version in
`requirements-kaggle.txt`, `make push-drm-kaggle-kernel ARGS="--no-wheelhouse"`
omits that dataset. The model dataset is always required and is intentionally
not uploaded until the selected GH200 pretraining checkpoint is complete.

On the deployed single GH200, the width-1024 trainer retains about 63 GiB when
suspended. Evaluation batch 64 peaks around 23.5 GiB, so it fits alongside the
retained trainer context; batch 128 does not. `scripts/watch_checkpoint_evals.sh`
therefore defaults to batch 64 with a batch-32 fallback and automatically
evaluates steps 10k, 25k, 50k, 75k, and 100k.

The watcher accepts only one matching GPU trainer, verifies its process
identity and stopped state, runs support-only TTT, validates the resulting JSON,
and resumes the exact live process before moving to the next milestone. A
single-owner lock prevents overlapping watchers, and a detached pause-lease
guardian stops an orphan evaluator before resuming training if the watcher is
force-killed. This preserves optimizer steps completed after the last saved
checkpoint.

```bash
DRM_RUN_ID=my_run \
DRM_REMOTE_BASE=/path/to/drm-root \
PYTHON_BIN=/path/to/venv/bin/python \
bash scripts/watch_checkpoint_evals.sh
```

`scripts/run_paused_checkpoint_eval.sh` remains available for a one-off atomic
checkpoint evaluation. Keep its evaluation batch at 64 or below when retaining
the live width-1024 trainer context.

## Model and runtime

The main recipe is `configs/cfg_pretrain_80_15_5.yaml`, using the starter's
1024-wide DRM (16 heads, 6 gradient recurrences). It trains continuously for
up to 100,000 optimizer steps and writes atomic, optimizer-resumable
checkpoints. The batch size is overridden after a GH200 memory probe.

The starter feature extractor, feature heads/losses, reranker, and scaling
configs are packaged under `models/grid_features`, `evaluators`, and
`configs/arch`. The current broad-pretraining launch trains the DRM generator;
the target-independent feature branch is staged for the subsequent critic
phase after the generator smoke and throughput baseline.

## Lambda deployment

From the parent repository:

```bash
python3 scripts/lambda_drm.py deploy
python3 scripts/lambda_drm.py smoke --batch-size 128 --compile
python3 scripts/lambda_drm.py start --batch-size 128
python3 scripts/lambda_drm.py status
# Recovery after an interruption:
python3 scripts/lambda_drm.py start --resume --batch-size 128
```

The helper adopts the existing idle GH200 state, rechecks that the GPU is idle,
and uses only `/lambda/nfs/east-3/arc2026-drm`. It does not touch the existing
T5Gemma or NVARC remote roots.
