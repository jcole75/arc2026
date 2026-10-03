# NVARC Qwen-4B ARC-1.5 dev10 augmentation sweep

Status: complete

Panel: ARC-1.5 `eval_set_100_hard`, tasks 51-60. This is a development panel; ARC-2 holdout30 was not used for selection.

| Arm | Train augmentations | Top-1 | Official-equivalent top-2 | Wall time | Top-2 outputs/hour | Complete |
|---|---:|---:|---:|---:|---:|---|
| baseline_train32 | 32 | 8/10 | 9/10 | 46.6 min | 11.59 | Yes; one fallback-filled output |
| train16 | 16 | 7/10 | 8/10 | 38.7 min | **12.39** | Yes |
| train64 | 64 | 7/10 | 8/10 | 66.3 min | 7.24 | Yes |

Decision at this stage: reject train64 because it is slower without recovering accuracy. Train16 was the throughput winner in this initial sweep. The completed one-, three-, and four-pass learning-rate follow-up supersedes this provisional decision; see `nvarc93k_arc15_dev10_lr_passes_sweep_result_20260919.md`.

The host scored saved submissions after inference. No solution labels were supplied to the notebook worker.

Source artifacts: `/media/jcole75/8T/arc2026-runs/nvarc93k_arc15_dev10_sweep_20260919`.
