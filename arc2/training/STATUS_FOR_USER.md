# When you're back from the gym — what's where

(Living doc, last updated by the assistant during the 5h prep window.)

## Quick status

```bash
# One-page snapshot of everything running:
./arc2/training/scripts/status.sh
```

## What was built (durable artefacts)

```
arc2/training/
├── data/
│   ├── re-arc/              # Hodel's procedural generators (cloned)
│   ├── ConceptARC/          # 176 concept-graded tasks (cloned)
│   ├── sft_pool/            # 41,556 puzzles assembled (RE-ARC + ARC-AGI + ConceptARC)
│   │   ├── train.jsonl
│   │   ├── val.jsonl
│   │   └── meta.json
│   └── build_pool.py        # rebuild for bigger pools (e.g. --max-per-family 250 → 100k)
├── augment.py               # D₈ × color × demo-reorder × drop-one (on-the-fly)
├── dataset.py               # tokenizer + label masking (assistant-only loss)
├── train_sft.py             # vanilla HF Trainer + PEFT LoRA (no Unsloth, Spark-portable)
├── merge_lora.py            # adapter → swappable HF base model
├── README.md                # full runbook
├── POST_TRAINING_RUNBOOK.md # what to do after training completes
├── STATUS_FOR_USER.md       # this file
└── scripts/
    ├── launch_spark_full.sh # parametrised full-run launcher (Spark)
    ├── launch_local_4090.sh # same, for 4090
    └── status.sh            # one-page status
```

## Key design decisions

- **Vanilla HF + PEFT, no Unsloth** — runs at 96% GPU util on DGX Spark GB10
  even with sm_121 fallback. Spark is no longer "12× slower"; it's roughly
  on par with 4090 for vanilla SFT. **The Spark unlock is real now.**
- **LoRA rank 256, drop embed/lm_head, grad-ckpt on** — fits 4× L4 (Kaggle
  rerun envelope) and 4090 (24 GB). All training output is L4-submittable.
- **Loss masked to assistant tokens** — same as NVARC's TTT scheme, so SFT
  improvements are aligned with what TTT later builds on.
- **Augmentation on-the-fly per epoch** — D₈ × color perm × demo reorder ×
  drop-one (30% rate). Effective dataset >> raw 41k.
- **`SUBMITTABLE` flag in candidates** — bench framework now distinguishes
  candidates that fit 4× L4 from H100-only research candidates.

## What's running right now (check the status.sh output)

| Box | Job | Wall budget |
|---|---|---|
| DGX Spark gx10-a108 | SFT smoke (50 steps, 0.5 % data) → if green, full SFT v1 | <13 min smoke; ~3.5 h full |
| Local 4090 | c06_seed_calib bench candidate (T1H, 30 tasks) | ~2.5 h |

If the smoke completes cleanly with loss decreasing AND a checkpoint saves
to `arc2/training/checkpoints/sft_smoke/`, the assistant fires the full
SFT v1 run. The full run produces:
- `arc2/training/checkpoints/sft_v1/checkpoint-{100,200,300,400,500}/`
  (LoRA adapters at each save point — bench EACH, the best step is often
  not the last)
- `arc2/training/checkpoints/sft_v1/final/` (final adapter)

## When SFT v1 completes

```bash
# 1. Pull adapter from Spark (where SFT runs) to local 4090 (where bench runs)
rsync -azh gx10-a108.tail57a229.ts.net:/home/son/arc2/training/checkpoints/sft_v1/ \
  /home/son/GitHub/autoresearch-arena/arc2/training/checkpoints/sft_v1/

# 2. Merge LoRA → swappable HF model
PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.training.merge_lora \
  --base /home/son/GitHub/autoresearch-arena/arc2/data/models/qwen3_4b_grids15_sft139/transformers/bfloat16/1 \
  --adapter arc2/training/checkpoints/sft_v1/final \
  --out arc2/data/models/qwen3_4b_ours_sft_v1

# 3. Bench the new base via c14 candidate (paired vs current 32.48 % champion)
PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.bench.run_candidate c14_sft_v1_base --tier T1H --gpu 0
```

If T1H paired Δ ≥ +1pp, promote to T2 overnight. Then user-approved Kaggle
submit (per CLAUDE.md rule).

## Iterate from here

| If SFT v1 result is | Next move |
|---|---|
| +1-3pp T1H | crown new champion in `arc2/RECORD.md`, write c15 stacking another improvement |
| ±0.5pp (parity) | NVARC already trained on RE-ARC heavily; need NEW data — write Tier-C generators on Strix Halo, retrain |
| -1pp or worse | overfit / wrong recipe — try fewer steps with early-stopping, OR drop ConceptARC / try different LR |

## See also

- `arc2/PLAN.md` — overall 6-month plan, hardware budgets, phase milestones
- `arc2/IMPROVEMENT_LOG.md` — every variant attempt, hypothesis, result
- `arc2/RECORD.md` — curated champion timeline (will get a new entry on first SFT win)
- `arc2/bench/README.md` — bench framework + tier definitions + decision rules
- `arc2/training/POST_TRAINING_RUNBOOK.md` — detailed post-training workflow

## H100 follow-up (when access is wired)

Spark's 96 % util on vanilla SFT means H100 will be ~2-2.5× faster (per memory).
With H100 plumbed, full SFT runs that take 3.5h on Spark drop to ~1.5h.
That's where 5-candidate-per-day SFT iteration becomes realistic.
