# Standalone DRM + CodeT5-large notebook

This small directory is the source of `drm_codet5_ensemble.ipynb`. It is kept
separate from the research pipeline: the notebook contains every custom module
as plain Python, and does not use a code dataset or import `src` or the DRM repo.
Only pretrained weights and competition challenges are attached on Kaggle.

Edit the notebook's Settings cell to enable DRM W1280, DRM W2048, CodeT5-large,
or any combination. Each engine has explicit cohort, training, and inference
budgets. The default full settings are:

| Engine | Source | TTT per cohort | Inference |
|---|---|---|---|
| DRM W1280 | Ordinary step 1.6M | Group30, 3,500 optimizer steps, logical batch32 | AIRV128 |
| DRM W2048 | Ordinary step 1.8M | Group30, 3,500 optimizer steps, logical batch32 | AIRV32 |
| CodeT5-large | Fine-tuned untied-head checkpoint | Group30, 11,250 items, one epoch, batch1 × accumulation16 | 3,000 prompts, two beams |

DRM uses microbatch8 × accumulation4, 500 warmup updates, EMA .999, and a
300-view augmentation pool plus fresh augmentation for each logical batch.
W2048 uses its anchored elastic TTT depth schedule; W1280 stays at C4.
Both use fixed C4 inference and detach halt loss from the backbone.
CodeT5 inference processes eight prompts per batch.
These explicit accumulated batches are not a claim of bitwise equivalence to
the historical native-batch32 runs. Consult the engine provenance notes for
other recipe differences introduced by extraction from the research code.

The visible notebook defaults to at most eight tasks, eight DRM updates per
engine, two DRM views per query, and 64/32 CodeT5 training/inference items.
This is a runtime check, not a meaningful quality measurement. Hidden reruns
ignore smoke limits and load all competition test challenges with full budgets.

The default fusion sums inverse ranks from each model's first two distinct
valid candidates with equal model weights. `one_each` instead reserves one
candidate per model in priority order (there are only two submission slots).
The three-model policy is unvalidated. Previous 10/50 evidence applies only
to a saved W2048 AIRV32 + W1280 AIRV128 two-model replay, not this new notebook.

Workers require CUDA and fail explicitly if the assigned GPU disappears.
Each cohort runs in its own process. There are no intermediate model saves;
only candidate JSON and small reports persist. The scheduler continually
writes `/kaggle/working/submission.json`, reserving two minutes for finalization.
Reports distinguish model predictions, copied valid siblings, and input-grid
fallbacks. No hidden or local test solutions are read by the notebook.

## Build and check

```bash
.venv/bin/python -m pytest standalone/drm_codet5 -q
.venv/bin/python standalone/drm_codet5/build_notebook.py
```

Checkpoint identities are verified before GPU work. The W2048 attachment must
be `jcole75/arc2026-drm-w2048-step1800k`: the older `arc2026-drm-model` dataset
contains step1.525M and is not interchangeable.

The CodeT5 attachment is the existing Kaggle `jcole75/codet5-large` model,
with weight SHA256 `57a2a353e9f2e2262cdcbe8beac190d88db8f2455bcb37fc3da14986d4c6c0e5`.
It differs from the local CodeT5 weights (`c2b6a121...`) used in the interrupted
September 25 holdout run. That run produced no scored predictions; this
notebook must not be described as a replication of its checkpoint.

This is a private development artifact. CPU tests, a completed Kaggle runtime
smoke, a full-budget evaluation, and an actual scored competition submission
are separate validation stages. No competition submission is part of this work.
