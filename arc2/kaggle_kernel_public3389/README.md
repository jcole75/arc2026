# Public 33.89 notebook — our first ARC-AGI-2 submission base

Derived from **mikelou1 / "ARC AGI2 LB33.89 Minimal Perfpatch"**
(kaggle.com/code/mikelou1/arc-agi2-lb33-89-minimal-perfpatch), itself a
lineage of the NVARC 2025 winning solution and the "Failed in AIMO"
baseline (koushikrudra). Pulled 2026-10-02 as the highest public score
among competition notebooks.

What it does: Qwen3-4B already fine-tuned on ARC grids
(sorokin/qwen3_4b_grids15_sft139), per-task test-time LoRA training on
augmented demos, depth-first decoding of candidate grids under 16
symmetry/colour augmentations, then re-ranking candidates by their
likelihood across augmentations. Four L4 GPUs, one task per GPU, 12 h.

`arc2-public3389.ipynb` is the untouched original. Our changes go on top
and are logged in `../IMPROVEMENT_LOG.md`.

## Checked and set aside: finalsunflower / "arc-agi-2-nvarc-plus" (2026-10-02)

Same notebook as above (its intro, in Chinese, is copied word for word) plus
three changes: a file-path fallback, picking the second guess from the other
ranking method, and a lookup of training-set answers. The lookup is broken —
it refers to a variable that never exists, so it silently skips. Its best
public score is 31.39 (its version 5), below the 33.89 base. Not used.

Translation of the shared intro: "A minimal speed patch on the original 33.89
baseline. Everything is kept — the model, four GPUs in parallel, the training
and prediction augmentations, the LoRA settings, the decoding threshold, the
answer ranking, the submission format. Only two slow spots change: the search
keeps its math on the GPU and copies back just the twelve grid tokens, and the
re-scoring step does the same and stops writing a cache nobody reads. Same
twelve-hour clock. The point is to finish more tasks in the same time, not to
change any answer."
