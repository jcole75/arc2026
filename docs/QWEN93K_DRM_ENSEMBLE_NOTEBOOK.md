# Qwen 93k + DRM W1280 Kaggle ensemble

The generated notebook is
`notebooks/arc2026-qwen93k-drm-w1280-ensemble-kaggle.ipynb`. It runs the
29.03 Qwen 93k solver first. On a hidden rerun the 11.53 width-1280 DRM
recipe jointly adapts only Qwen-empty tasks in clean 15-30 parent groups
at 3500 steps/cohort; AIRV and merge cover those empty slots. Already-
answered tasks are not padded into TTT.
Interactive/editor runs adapt DRM on the whole `EVAL_ONLY_KEYS` group
(four public tasks) with TTT scaled as `3500 × 4 / 30` so the smoke can
finish, then still merge only into empty Qwen slots. One leftover task is
not adapted alone. wandb is never installed or upgraded; the notebook is
offline.

## Selection policy

Qwen is the primary model and is configured exactly as
`fork-of-93k-qwen-4b-final-l-64-128-noemb-lm-n-4-2`: LoRA rank 64 / alpha 128
without embed or lm_head adapters, train-aug permute 4, eval-aug permute 2,
`MAX_SCORE = -log(0.2)`, and `score_kgmon` with `KGMON_RESCORING_MODE=both`.
That DFS threshold is the native Qwen abstention knob; leave it unchanged to
preserve the 29.03 recipe.

After Qwen writes `submission.json`, the ensemble inspects decode sidecars in
`/kaggle/inference_outputs`:

- A written `[[0]]` is treated as empty unless that exact grid was decoded.
- A Qwen grid that equals the query input is treated as empty.
- `attempt_1` is kept whenever it was decoded at least once and is not copy-input.
- `attempt_2` is vacated when it appears only once across decode files, so DRM
  can fill weak seconds. Set `ENSEMBLE_QWEN_MIN_OCCURRENCES_ATTEMPT_2 = 1` to
  disable that extra filter.
- DRM may write only into empty slots. Copy-input DRM fallbacks and grids that
  duplicate the kept Qwen attempt are ignored.

This is safer than pooling votes or always assigning one slot per source. Qwen
answers that exist are preserved; DRM can only add coverage.

## Runtime profile

- Qwen: 4 L4 workers, one task per group, 1320 seconds/key cap, 8.5 hour
  reserved window (`12h - 3.5h`). Unused Qwen time is inherited by DRM.
- DRM: proven W1280 step-1.6M recipe, 3,500 Adam-Atan2 updates, AIRV-128,
  batch 32. Hidden reruns TTT only Qwen-empty leftovers in clean groups of
  15-30 (two 15s when there are 30 leftovers so both 3500-step jobs stay
  in one L4x4 wave). Already-answered tasks are not padded in. If leftovers
  need more than four groups of 30, extra groups become a second wave. AIRV
  runs only on the leftover tasks. AIRV writes a snapshot after every eval
  batch so a deadline kill keeps finished queries instead of discarding the
  cohort. Interactive runs jointly adapt the `EVAL_ONLY_KEYS` group with
  scaled TTT and one seed replica per GPU.
- Merge still writes DRM only into empty Qwen slots. The hidden rerun never
  consults solutions before ranking.

## Build and package

Regenerate the checked-in notebook:

```bash
.venv/bin/python scripts/create_qwen93k_drm_ensemble_notebook.py
```

Push a private kernel version without submitting:

```bash
.venv/bin/python scripts/push_qwen93k_drm_ensemble_kernel.py
```

The helper attaches the 93k Qwen model, the Unsloth utility kernel/runtime,
the existing W1280 DRM code/checkpoint/wheelhouse, and a Python 3.11
numba/llvmlite overlay (`jcole75/arc2026-drm-wheelhouse-cp311`) so DRM can
install on the Unsloth image. Editor/public runs keep DRM on leftover
`EVAL_ONLY_KEYS`. A hidden rerun TTTs leftover-only 15-30 groups, AIRVs
only empty Qwen tasks, and merges only into those slots. DRM failures
leave the Qwen submission in place.

The private kernel is
https://www.kaggle.com/code/jcole75/arc-2026-qwen93k-drm-w1280-safe-ensemble
and is uploaded without submitting to the competition.
