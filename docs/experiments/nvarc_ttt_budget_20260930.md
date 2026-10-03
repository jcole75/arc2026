# NVARC fine-tuning budget and speed (2026-09-30)

This is priority #1 in the plan: make NVARC stronger per L4 hour.

- **GH200 bundle:**
  `/home/ubuntu/arc2026-staged/ensemble-selection-20260930-ttt-r11`, a copy
  of r3 with these knobs:
  - `NVARC_TRAIN_PERMUTE`: fine-tuning items = 8 × this value
  - `NVARC_INFER_BATCH`: merges the hand-built 4-prompt DFS batches
  - `NVARC_RESCORE_BATCH`
- **Runs:** `/lambda/nfs/east-3/arc2026-drm/runs/nvarc_ttt_r11`
- **Panel:** holdout30. The 93k and 2B-27200 checkpoints are clean on it. The
  original 4B is not.

## Fine-tuning items (93k, 16 inference views, 8 rescore views, KGMon both, GH200, single GPU)

| Fine-tuning items | Outputs | Task-macro | Elapsed |
|---:|---:|---:|---:|
| 32 (r3) | 6/50 | 3.17/30 (10.6%) | 6,077 s |
| **128** | **11/50** | **6.67/30 (22.2%)** | 8,259 s |

- **128 vs 32:** gained 221dfab4.0, 2d0172a1.1, 4a21e3da.0, 53fb4810.0,
  78332cb0.1 and 7b0280bc.0. Lost 36a08778.1.
- **Leaderboard caveat:** the gap there was small (n=8/2, i.e. 64 items, gave
  30.14 and 29.03; n=4/2 gave 28.6–29.0). The likely reason is L4 time. The
  hidden rerun has 240 tasks (public plus private), and 128 items may not
  finish them all in 12 h.
- **L4 timing:** measured by Kaggle `jcole75/nvarc-h30-4b93k-t16i2r1`
  (running, about 10 quota-hours).

## Speed levers checked

- **Vocabulary is 16 tokens**, so the public "perfpatch" (transferring only ARC
  logits to CPU) has negligible effect on this model. Not a real speedup.
- **Per-task L4 time** (visible 32-item log): fine-tuning 45–90 s of a
  195–588 s task. Decoding and rescoring dominate.
- **DFS batching:** decoding uses a hand-built 4-prompt layout at 16 views
  (`INFERENCE_PROMPTS_PER_BASE_BATCH` is ignored). Merging to 8-prompt
  batches keeps the same prompts with fewer sequential steps. Queued arm:
  `nvarc93k_t4_b8`.
- **Fine-tuning scale:** queued `nvarc93k_t32_b8` (256 items) to test whether
  more fine-tuning keeps paying.
- **Reduced support** (earlier LB): inference support reduced to 1 scored
  27.78 and 23.33, and other support=1 variants scored 17.9–26.5, all below
  full support. Fine-tuning-only reduction is untested, but fine-tuning is
  only about 15–30% of L4 task time.
