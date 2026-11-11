# After SFT training completes — runbook

## Quick reference (one-pager)

```bash
# 1. Pull adapter from Spark to local 4090 box (where bench framework lives)
rsync -azh gx10-a108.tail57a229.ts.net:/home/son/arc2/training/checkpoints/sft_v1/final/ \
  /home/son/GitHub/autoresearch-arena/arc2/training/checkpoints/sft_v1/final/

# 2. Merge LoRA → swappable base model
PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.training.merge_lora \
  --base /home/son/GitHub/autoresearch-arena/arc2/data/models/qwen3_4b_grids15_sft139/transformers/bfloat16/1 \
  --adapter arc2/training/checkpoints/sft_v1/final \
  --out arc2/data/models/qwen3_4b_ours_sft_v1

# 3. Bench the new base — paired vs current 32.48 % champion
PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.bench.run_candidate c14_sft_v1_base --tier T1H --gpu 0

# 4. If T1H paired Δ ≥ +1pp → promote to T2 overnight
PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.bench.run_candidate c14_sft_v1_base --tier T2 --gpu 0 --wall 32400

# 5. T2 wins → user-approved Kaggle submit
#    (rebuild kaggle_kernel_min/ pointing model_sources at ours, push, swap GPU in UI, click Submit)
```

## What success looks like

- T1H paired Δ ≥ +1pp: meaningful improvement on the hard subset
- T2 paired Δ ≥ +1pp CI-clear: confirmed on full eval (157 inputs, ~±2pp paired CI)
- Kaggle leaderboard: ~32-35 % range (vs current 0.00 placeholder + JC's submitted 29.11)

## What failure looks like

- T1H paired Δ ≤ -1pp: SFT regressed. Likely causes:
  - Overfit to train pool (val_loss diverged — check tensorboard / log)
  - Too few epochs / undertrained — the LoRA didn't actually move base capabilities
  - Distribution mismatch (RE-ARC tasks too different from public eval)
- T1H ±0.5pp: SFT indistinguishable from base. Either:
  - Augmentation already captured what RE-ARC adds (the base model was already trained on RE-ARC by NVARC)
  - Need more diverse data (Tier-C generators)
  - Rank-256 LoRA too narrow; try rank-512 next

## Iteration loop after first SFT result

| Outcome | Next move |
|---|---|
| T1H Δ +1-3pp, T2 confirms | crown new champion, write c15 stacking another improvement on top |
| T1H Δ + but T2 regresses | overfit signal — try fewer epochs + early-stopping on val |
| T1H Δ -1 to +1pp | NVARC already trained on RE-ARC; need NEW data — write Tier-C generators |
| OOM mid-training | drop max-length to 2048 or rank to 128 |

## Multi-checkpoint analysis

Trainer saves every 500 steps. Bench EACH checkpoint, not just `final/`:

```bash
for ckpt in arc2/training/checkpoints/sft_v1/checkpoint-*; do
    step=$(basename "$ckpt" | sed 's/checkpoint-//')
    PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
      -m arc2.training.merge_lora \
      --base /home/son/GitHub/autoresearch-arena/arc2/data/models/qwen3_4b_grids15_sft139/transformers/bfloat16/1 \
      --adapter "$ckpt" \
      --out "arc2/data/models/qwen3_4b_ours_sft_v1_step${step}"
    # then bench each — find the BEST step (often not the last)
done
```

Best step ≠ last step — early stopping by val loss often misses the
peak-on-eval-task accuracy.

## Compute estimates (per-epoch)

Pool size: 39,479 train puzzles. Augmented on-the-fly (random per epoch).

| Box | Per-step | Per-epoch (~5k steps at grad_accum=8) | Notes |
|---|---|---|---|
| 4090 (24 GB) | ~5-7s | ~10-14h | grad-ckpt required |
| H100 (80 GB) | ~2-4s | ~4-7h | drop grad-ckpt for ~2× speedup |
| DGX Spark GB10 (130 GB) | ~13s | ~18h (smoke result) | sm_121 fallback; bigger batches help |

For Spark: bump `--per-device-batch-size 4 --gradient-accumulation 2` to use the 130 GB headroom.
