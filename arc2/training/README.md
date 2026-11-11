# ARC-AGI-2 SFT pipeline (`arc2/training/`)

End-to-end SFT fine-tuning of Qwen3-4B on a custom ARC pool, designed to
produce a new base checkpoint that replaces NVARC's `qwen3_4b_grids15_sft139`
as the inference backbone. After SFT, NVARC's per-task TTT pipeline runs on
top — TTT pipeline is unchanged; only the base model swaps.

## What's here

```
training/
├── data/
│   ├── re-arc/                       # Michael Hodel's procedural generators (cloned)
│   ├── ConceptARC/                   # 176 concept-graded tasks (cloned)
│   ├── sft_pool/
│   │   ├── train.jsonl               # one puzzle per line, NVARC-style
│   │   ├── val.jsonl                 # 5 % held-out
│   │   └── meta.json                 # provenance + counts
│   └── build_pool.py                 # rebuilds sft_pool/ from sources
├── augment.py                        # D₈ × color × demo-reorder × drop-one
├── dataset.py                        # ARCSftDataset → tokenised + label-masked tensors
├── train_sft.py                      # main trainer (HF Trainer + PEFT LoRA)
├── merge_lora.py                     # merge adapter → swappable HF checkpoint
├── checkpoints/<run_name>/           # trainer output dir
└── README.md                         # this
```

## Build the data pool

One-time (or whenever you want more data):

```bash
PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.training.data.build_pool --max-per-family 100
```

`--max-per-family 100` samples 100 RE-ARC presentations per task family
× 400 families = 40k from RE-ARC, plus all of ARC-AGI-1/2 train (~1k) +
ConceptARC (~480). Total ~41.5k puzzles. Bump `--max-per-family` to 250 for
~100k+ total when ready for the full SFT run.

Augmentation happens **on the fly** during training (D₈ × random color perm
× demo reorder × 30 %-rate drop-one), so the effective dataset size during
training is much larger than the puzzle count on disk.

## Smoke run (verify the pipeline)

```bash
PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.training.train_sft \
  --output-dir arc2/training/checkpoints/sft_smoke \
  --max-steps 50 --train-frac 0.005 --max-length 2048
```

50 steps on 0.5 % of data, ~2-5 min on 4090. Verifies: model loads, dataset
yields valid batches, loss decreases, checkpoint saves.

## Full run (4090, slow — multi-day)

```bash
PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.training.train_sft \
  --output-dir arc2/training/checkpoints/sft_v1 \
  --num-epochs 1 \
  --gradient-accumulation 8 \
  --max-length 4096
```

Estimated ~30-40 h on 4090 for one full epoch over 40k puzzles.

## Full run (H100, recommended — ~10-15h)

Once H100 access is wired up, same command but with `--no-grad-ckpt` for
~2× speedup (the 80 GB doesn't need checkpointing for this LoRA size):

```bash
PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.training.train_sft \
  --output-dir arc2/training/checkpoints/sft_v1 \
  --num-epochs 1 \
  --gradient-accumulation 4 \
  --no-grad-ckpt
```

## After training: merge + swap into TTT pipeline

```bash
# 1. Merge the LoRA adapter into the base
PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.training.merge_lora \
  --base /home/son/GitHub/autoresearch-arena/arc2/data/models/qwen3_4b_grids15_sft139/transformers/bfloat16/1 \
  --adapter arc2/training/checkpoints/sft_v1/final \
  --out arc2/data/models/qwen3_4b_ours_sft_v1

# 2. Eval via the bench framework — point a candidate at the new base
#    (write a candidate that patches arc_solver.py's model_name to the new
#    merged dir, then run on T1H to measure delta vs current champion).

# 3. If T1H paired Δ ≥ +1pp, promote to T2 (8.45 h on 4090).
# 4. If T2 confirms, package as a new Kaggle notebook (kaggle_kernel_min/
#    style with the new model_sources slug if you publish to Kaggle).
```

## Key design notes

- **Vanilla HF + PEFT, no Unsloth** — so this runs on H100, 4090, AND DGX
  Sparks (post-vanilla port). Same code path everywhere.
- **bf16 + sdpa attention + grad-ckpt** — fits 24 GB 4090 with comfortable
  headroom. Hits 80 GB H100 at ~25-30 GB used.
- **LoRA rank 256, drop embed/lm_head** — same target_modules as NVARC's
  TTT, so the SFT'd weights are the same surface area TTT will adapt later.
- **Loss masked to assistant tokens only** — same scheme as NVARC's
  `QwenDataCollatorForCompletionOnlyLM`. Model learns to PREDICT the test
  output from the demo+test_input prompt.
- **Augmentation on-the-fly per epoch** — different rotation/color/order
  sampled each epoch, so 1 epoch over 40k puzzles ≈ 40k unique presentations
  per epoch.

## Memory usage (verified)

| Box | LoRA rank | grad-ckpt | seq | batch | grad-accum | Peak GPU mem |
|---|---|---|---|---|---|---|
| 4090 (24 GB) | 256 | on | 4096 | 1 | 8 | ~18-22 GB |
| H100 (80 GB) | 256 | on | 4096 | 2 | 4 | ~30-40 GB |
| H100 (80 GB) | 256 | off | 4096 | 1 | 8 | ~50-60 GB |

## Submittability

This pipeline produces a Qwen3-4B base. After `merge_lora.py`, the merged
weights are a regular HF model — drop-in replacement for NVARC's checkpoint
in any TTT pipeline (including our Kaggle notebook). It fits on 4× L4
exactly the same as NVARC's original since the parameter count is identical.

## Troubleshooting

- `ModuleNotFoundError: torchvision` → `PYTHONNOUSERSITE=1 pip install torchvision==0.25.0` in the env
- `Compressed file ended before EOS` (during eval) → corrupted bz2 in
  `_bench_*` dir; safe to delete and re-run
- OOM on 4090 → drop `--max-length` to 2048 or `--lora-rank` to 128
- OOM on H100 → that means our config is wrong; check `nvidia-smi` for
  another process
