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
