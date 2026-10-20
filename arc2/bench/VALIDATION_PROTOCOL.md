# Validation protocol — don't fool yourself

A candidate is NOT improved until ALL gates fire. This doc exists because
small samples + stochastic TTT make false-positives easy. The cost of a
wrong "improvement" claim is real:
- Burned Kaggle daily-submit slot (5/day cap)
- Days of follow-up work building on a phantom win
- Pollution of `RECORD.md` with non-champions

## Step 0 — Establish the noise floor (do this ONCE per champion)

Before claiming any improvement, run **c06_seed_calib** on T1H:
- Same algorithm as champion, only RNG seeds change
- This measures the STDEV of paired Δ that pure stochasticity produces
- Call this ⟨σ_noise⟩

c06 is currently running (ETA 19:40 PT). When it completes, the result is
the bar every other candidate must clear. Any "gain" smaller than
**2 × σ_noise** is statistical noise, not real.

Expected σ_noise on T1H: **±1.5-3 pp paired**. So a candidate needs
**≥ +3-6 pp paired Δ** on T1H to be considered a real signal. A +1pp result
is INSIDE the noise band and IS NOT a win.

## Gate 1 — T1H paired Δ ≥ 2 × σ_noise

```bash
PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.bench.run_candidate <name> --tier T1H --gpu 0
```

- T1H = 25 currently-wrong + 5 sentinel tasks (~40 inputs paired)
- Paired CI at n=40: ±~5pp even after pairing reduces variance
- **Pass**: paired Δ ≥ 2 × σ_noise AND CI lower-bound ≥ 0
- **Fail/parity**: paired Δ in (-2σ, +2σ) — DO NOT promote

## Gate 2 — Multi-checkpoint consistency

For SFT candidates, training has many checkpoints. The peak is rarely the
final step. Bench EACH checkpoint and pick the best:

```bash
for ckpt in arc2/training/checkpoints/sft_v1/checkpoint-*; do
    step=$(basename $ckpt | sed 's/checkpoint-//')
    # merge each checkpoint into a swappable model
    PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
      -m arc2.training.merge_lora \
      --base /home/son/.../qwen3_4b_grids15_sft139/transformers/bfloat16/1 \
      --adapter $ckpt \
      --out arc2/data/models/qwen3_4b_ours_sft_v1_step$step
    # bench
    # ... write a candidate file or override model_name in c14 patch ...
done
```

If NO checkpoint clears Gate 1, the candidate fails. If the BEST checkpoint
isn't the LAST, that's a learning-curve signal — overfit at the end.

## Gate 3 — T2 (full eval) confirms

Even a clean T1H win can be a fluke on the 30-task hard subset. Promote
to T2 (full 120-task) overnight:

```bash
PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.bench.run_candidate <name> --tier T2 --gpu 0 --wall 32400
```

- T2 = all 120 public eval tasks (~157 inputs)
- Paired CI at n=157: ±~2pp
- **Pass**: paired Δ on T2 has same SIGN as T1H result AND magnitude ≥ 1pp
- **Fail**: T1H said +3pp but T2 says -1pp → overfit to T1H sample → DO NOT submit

## Gate 4 — Multi-seed validation (skip on first iteration, bake in by v2)

NVARC's TTT is stochastic. Re-run the candidate at 2-3 different
augmentation seeds (NOT just one) and average. If results are inconsistent
across seeds, the "improvement" is just lucky stochasticity.

For SFT models, seed variation comes from:
- TTT random_state (currently 42 in arc_solver.py)
- Augmentation seed during decode (currently seed=2)

Vary one at a time, bench 3 seeds, look at mean ± 1 SEM. Real wins survive
all seeds.

## Gate 5 — User-approved Kaggle submit

Per project rule (CLAUDE.md `Kaggle submit needs permission`): every
`kaggle competitions submit` requires explicit per-submission user
approval. Even a 4-gate-passing candidate doesn't auto-submit.

The submit eats a 5/day slot AND the result has its own ±130 ELO
variance (per memory `Don't over-react to Kaggle`). One submission
isn't conclusive — the user decides whether to spend the slot.

## What "real improvement" looks like

| Result | Diagnosis | Action |
|---|---|---|
| T1H +5pp, T2 +2pp, multi-seed consistent | real win | crown new champion, RECORD.md entry |
| T1H +3pp, T2 +1pp | likely real but small | promote to T3 / Kaggle gate |
| T1H +5pp, T2 -1pp | T1H-overfit / sample fluke | abandon, log lesson |
| T1H +1.5pp, T2 +0.5pp | noise | abandon — within σ_noise |
| T1H +0.5pp | noise | abandon |
| T1H -1pp | regression | abandon, investigate why |

## Honest base rates for SFT v1

- NVARC already trained Qwen3-4B on RE-ARC for 139 epochs
- Our pool is 41k puzzles vs their 3.2M
- We're training 300 steps × 4 grad-accum = 1200 examples ≈ 3 % of our pool
- Most likely outcome: **±0.5pp paired (parity, no win)**
- Best plausible: +1-2pp if NVARC's training had specific gaps we hit
- Real wins need NEW DATA NVARC hasn't seen (Tier-C generators on Strix Halo)

This is why c06 (noise-floor calibration) is critical: if SFT v1 returns
+0.5pp and noise is ±1.5pp, that's parity, not improvement.

## Update RECORD.md only on confirmed wins

`RECORD.md` is the curated champion timeline. Adding a non-champion to it
pollutes the lineage. Only entries that pass ALL gates above belong there.
For everything else, log to `IMPROVEMENT_LOG.md` (where dead-ends live).
