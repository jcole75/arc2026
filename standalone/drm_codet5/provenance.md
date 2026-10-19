# Standalone DRM engine provenance

`drm_engine.py` owns the notebook-facing orchestration contract. Its ARC
canvas encoding, D4/color/translation augmentation, challenge-only checks,
logical-batch construction followed by microbatch slicing, Adam-atan2 update,
EMA, deadline prefix persistence, and AIRV vote aggregation follow the
corresponding paths in:

- `drm/DenoisingRecursionModels/puzzle_dataset.py`
- `drm/DenoisingRecursionModels/dataset/build_arc_submission_dataset.py`
- `drm/DenoisingRecursionModels/kaggle_drm_runner.py`
- `drm/DenoisingRecursionModels/finetune_checkpoint.py`
- `drm/DenoisingRecursionModels/evaluate_checkpoint.py`

The checkpoint-compatible neural architecture is the notebook-owned
`drm_model.py` module. `drm_engine.py` loads its `build_model` function by
default, while still allowing an explicit factory for CPU inspection or a
different compatible adapter. A bare state-dict checkpoint is never guessed
into an unrelated architecture.

TTT supports both the materialized reservoir mode and the source
`online_complete_puzzles` mode. With `online_augmentation=true`, every packed
logical batch receives a fresh family-consistent D4/color frame and
pair-specific translations. AIRV follows the source test serialization:
transformed views are top-left aligned unless `airv_translate=true` is set
explicitly. Invalid translated predictions are dropped rather than reinterpreted
or replaced by an input-grid fallback.

The engine intentionally does not read query solutions and refuses challenge
objects that contain a query `output`, `label`, or `target`. It requires CUDA
for the default `cuda:0` execution and never silently falls back to CPU or
reduces the requested batch, step, warmup, width, or AIRV budget. Progress
metadata is atomically refreshed during TTT and after each AIRV query,
including elapsed time, completion counts, and peak allocated GPU memory.

The W1280 saved 9/50 recipe has fixed C4 recurrence. The W2048 matched
112k launcher selects the anchored elastic TTT recipe: depths
`[4,2,4,3,4,5,4,6,4,4]` across successive optimizer updates, with fixed C4
inference. Both explicitly detach the halt loss from the backbone. These
settings are exposed in the notebook. Native top-left prediction cropping
is checked against the original ARC evaluator, including stray tokens outside
the retained rectangle. Optional translated decoding is separate.

The source recipes used native batch32, training seed0 and separately seeded
materialized AIRV suites. This extraction uses microbatch8/GA4, seed20260817,
and generates its own views. CPU parity checks cover model math and data
operations, but do not imply identical end-to-end trajectories or scores.
