# Replicating NVARC's pipeline with a better base + better training infra

## Why this is the next big move

c14 / c16 / c17 confirmed: **fine-tuning ON TOP of NVARC's released `qwen3_4b_grids15_sft139` checkpoint always regresses.** The checkpoint is saturated to its training distribution; further SFT damages it.

The right path: **train a new base model FROM SCRATCH on Qwen3-Instruct + our improved data + better infra** — then layer NVARC's TTT on top. This swaps NVARC's saturated base for a fresh one we control.

## Lessons from c14-c17 (don't repeat)

1. ❌ Don't fine-tune on top of NVARC's saturated checkpoint
2. ✅ Use `Qwen3-{4B,7B}-Instruct` as the base (fresh, no ARC bias)
3. ✅ Use vanilla HF (no Unsloth) — proven to hit 96 % GPU util on Sparks
4. ✅ Validate every checkpoint with multi-seed (σ_noise = 2.5pp on T1H from eval, ~5pp from training-seed)
5. ✅ Real signal threshold = ≥ 6-10pp paired Δ on T1H

## Hardware we have (now usable for training)

| Box | Role for training | Memory ceiling |
|---|---|---|
| H100 (80 GB) — primary | Qwen3-7B full SFT, large batches, fast iteration | 14B at LoRA-256 |
| RTX 4090 (24 GB) | Inner loop, short SFT runs, bench candidates | 4B comfortable |
| 2× DGX Spark GB10 (130 GB) — vanilla path validated at 96 % GPU util | Parallel SFT runs, longer training, one config per Spark | 4B easy, 7B feasible |
| Kaggle 4× L4 / 12 h | Eval + submit only (constraint envelope) | 7B at LoRA-256 max |

Spark unlock CONFIRMED — c14/v1 trained on Spark at 96 % GPU util via vanilla transformers + PEFT. 12.7 % trainable params (LoRA r=256). The "Spark is 12× slower" memory note is dead for the SFT path.

## The replication recipe

### Phase 1 — Data assembly (1-2 days, mostly done)

| Source | Status | Count |
|---|---|---|
| RE-ARC (Hodel) | ✅ in pool | 40k presentations |
| ARC-AGI-1+2 train + concept | ✅ in pool | ~1.5k tasks |
| ConceptARC | ✅ in pool | 480 puzzles |
| Claude synthetic (10 procedural families) | ✅ in pool | 800 puzzles |
| Hand-crafted (you/me) | ✅ infrastructure | 2 puzzles (room to grow) |
| **Augmentation explosion** | ✅ on-the-fly during SFT | D₈ × color-perm × demo-reorder × drop-one ≈ 3 000× per puzzle |

**Total presentations during one SFT epoch with augmentation**: ~50 k unique base × ~3 k augs = **~150 M training examples per epoch**. NVARC trained on 3.2 M examples — so even half an epoch gives us 75 M, > 20× their data volume.

What we should ADD to pool before training (Phase 1.5):
- Pull more RE-ARC variants (currently 100/family × 400 families = 40k; can bump to 1000/family = 400k)
- Generate 20-30 hand-crafted puzzles targeting concepts we observe weak on (post-error-analysis)
- Generate 5-10 more procedural families in `gen_claude_synth.py` covering: counting × relations, multi-object manipulation, conditional fills, inside-vs-outside

### Phase 2 — Choose base model

| Backbone | Memory on 4×L4 (Kaggle) | Wall on 4090 SFT | Recommended |
|---|---|---|---|
| `Qwen3-4B-Instruct` (fresh) | 16-20 GB ✓ comfortable | 1 day | **default — same scale as NVARC, ours from clean** |
| `Qwen3-7B-Instruct` | 22-25 GB ⚠️ tight, verify | 2-3 days | secondary — bigger capacity |
| Qwen3-14B / 32B | doesn't fit single L4 | needs tensor-parallel rewrite | parked (Phase 4) |

**Decision: start with Qwen3-4B-Instruct.** Proves the recipe works, fits Kaggle, fast iteration. After it lands a real win (≥+6pp), try Qwen3-7B.

### Phase 3 — Training recipe

Based on what NVARC published + our learnings:

```yaml
base: Qwen3-4B-Instruct  # fresh, not the sft139 saturated version
batch_size: 4  # H100 can do 4-8; Spark can do 2-4
max_seq_length: 4096
gradient_accumulation: 4  # effective batch = 16
lr: 1e-4  # higher than our 5e-5 for fresh base — needs to learn ARC priors fast
schedule: cosine_with_warmup
warmup_ratio: 0.05
n_epochs: 2-3  # vs NVARC's 139 — they over-trained their public checkpoint
loss_mask: assistant_only  # same as TTT scheme
augmentation:
  d8_symmetries: True
  color_perm_per_example: True
  demo_reorder: True
  drop_one_demo: probabilistic 30%
  padding_aug: NEW (try with 50% prob)
multi_objective:  # NEW — adds variety vs NVARC's pure input→output
  primary: input → output  (weight 1.0)
  secondary: drop-one-demo predicting the dropped output (weight 0.3)
  tertiary: output → input cycle (weight 0.2)
```

### Phase 4 — Allocate hardware for parallel sweep

The 5 candidates per day rule applies here. Spawn N variants with different hyperparams across boxes:

| Variant | Box | Wall |
|---|---|---|
| **A0** — Qwen3-4B-Instruct, NVARC-faithful recipe, lr=5e-5, 2 epochs | H100 | 12-15 h |
| **A1** — same as A0 but lr=1e-4 | Spark A | 18-22 h |
| **A2** — same as A0 but bigger LoRA rank=512 | H100 (after A0) | 12-15 h |
| **A3** — same as A0 + multi-objective head | Spark B | 22-26 h |
| **A4** — Qwen3-7B-Instruct base, lr=5e-5 | H100 (after A2) | 24-30 h |

After each finishes: rsync → merge → bench c-series candidate (paired vs current 30.14 champion). Keep only those clearing ≥6pp paired Δ on T1H.

### Phase 5 — Validation gates (lessons from c14-c17)

A trained checkpoint must clear ALL these gates before a Kaggle submit:

1. **Multi-seed reproducibility**: train 2 versions with different seeds. Paired Δ between them must be ≤ 5pp on T1H.
2. **T1H paired Δ ≥ +6pp** vs current 30.14 champion (above 2× σ_noise).
3. **T2 paired Δ ≥ +3pp** vs champion (full 120-task eval, ±2pp paired CI).
4. **Multi-checkpoint test**: best step is often not the last. Bench checkpoint-{50%, 75%, 100%} of the run.
5. **Submittability**: fits Qwen3-4B (or 7B) on 4× L4 with grad-ckpt + drop-embed/lm_head.

### Phase 6 — Iteration loop

After Phase 4 lands its first ≥+6pp checkpoint:

- A0 win confirms recipe → A1, A2 layer on tweaks
- If A0 is parity, NVARC's recipe is locked in some other way → pivot
- If A0 regresses, the issue is likely BASE MODEL — try Qwen3-Instruct's `chat-tuned` vs `base` variant

## Cost / time estimate to first real win

| Phase | Wall | Bottleneck |
|---|---|---|
| Phase 1.5 (more pool data) | 1-2 days | Strix Halo weekend gen, 4090 RE-ARC sampling |
| Phase 3-4 first run (A0) | 12-15h on H100 | H100 throughput |
| Bench A0 vs champion | 2.5h on 4090 | T1H bench wall |
| Multi-seed rerun (A0 v2) | 12-15h on H100 + 4090 | sequential |
| **Total to first conclusive answer** | **~3-4 days** | mostly H100 wait |

## Why this is HIGHER EV than just "more inference tricks"

ArcChitects' 71.6% on ARC-AGI-1 came from:
1. ✅ PoE scoring (we have it, 8 augs)
2. ❌ A trained-from-scratch base specifically tuned for ARC (we don't have, NVARC's is saturated)
3. ❌ Augmented-training data composition tuned for ARC (we don't have at this scale)

Without #2 and #3, we cap around 32-34 (where the NVARC plateau is). c20 gets us +1-3pp via the 2B ensemble — **a fresh base done right gets us +5-15pp**, into actual top-10 territory.

## What I should DO right now while c20 runs on Kaggle

1. ✅ Push c20 (DONE — running)
2. Pull a fresh `Qwen3-4B-Instruct` to local for Phase 3 (CPU + bandwidth, no GPU contention)
3. Write `arc2/training/train_sft_from_scratch.py` (variant of `train_sft.py` that loads `Qwen3-4B-Instruct` as the base instead of NVARC's checkpoint)
4. Once c20 finishes + we know its Kaggle score: launch A0 on H100 (or Spark if H100 not yet plumbed)

## TL;DR

**The path to a real win**:
- ❌ More SFT on NVARC's saturated checkpoint (proven dead)
- ✅ Fresh `Qwen3-4B-Instruct` + augmented training data + multi-objective head + Spark/H100 vanilla SFT pipeline
- ✅ 2-3 day cycle to first conclusive A0 result
- ✅ Real wins gated by multi-seed + T1H ≥+6pp + T2 confirmation
