# When you're back from the gym 🏋️

**TL;DR**: The full SFT v1 run is going on the DGX Spark. It should finish
around **20:30 PT** (~3h after launch at 17:36). When you check back at
~22:00 PT, both this and the c06 noise-floor calibration on the 4090 will
be done.

## Right now (last assistant update — 17:47 PT)

**Three things running in parallel**:

| Box | Job | ETA | What to look at |
|---|---|---|---|
| DGX Spark A `gx10-a108` | **SFT v1** — 300 steps, max_len 3072, LoRA r=256 | ~20:25 PT (~3h) | `/tmp/sft_v1_spark.log`, checkpoints at Spark `/home/son/arc2/training/checkpoints/sft_v1/` |
| DGX Spark B `gx10-a424` | **Model rsync** (slow ~2h Tailscale-relay) → THEN SFT v1_seed43 (multi-seed validation) | rsync finishes ~19:30, training ~22:00 PT | `/tmp/sparkb_rsync_model.log` (rsync) → `/tmp/sft_v1_seed43_sparkB.log` (training, after rsync) |
| Local 4090 | **c06_seed_calib** bench — measures noise floor on T1H | ~19:40 PT (~2.5h) | `/tmp/bench_c06_T1H.log` |

**One-time generated artifact**:
- `arc2/training/data/sft_pool/synthetic_claude_v1.jsonl` — **800 novel puzzles** across 10 task families (counting, outline, gravity, mirrors, upscale, majority recolor, component labeling, plus-pattern, count-square). Hand-crafted procedural rules NVARC has NEVER seen. For SFT v2.

## Step-by-step when you get back

### 1. Snapshot status

```bash
./arc2/training/scripts/status.sh
```

Tells you: GPU usage, training progress, recent bench results.

### 2. Confirm SFT v1 finished cleanly

```bash
ssh gx10-a108.tail57a229.ts.net "tail -50 /tmp/sft_v1_spark.log | tr '\r' '\n' | tail -20"
ssh gx10-a108.tail57a229.ts.net "ls /home/son/arc2/training/checkpoints/sft_v1/"
```

Expect to see `final/` and `checkpoint-{50,100,150,200,250,300}/`. Each has
`adapter_config.json` + `adapter_model.safetensors`.

### 3. Pull the adapter from Spark to local

```bash
rsync -azh gx10-a108.tail57a229.ts.net:/home/son/arc2/training/checkpoints/sft_v1/ \
  /home/son/GitHub/autoresearch-arena/arc2/training/checkpoints/sft_v1/
```

### 4. Merge LoRA into a new HF base model

```bash
PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.training.merge_lora \
  --base /home/son/GitHub/autoresearch-arena/arc2/data/models/qwen3_4b_grids15_sft139/transformers/bfloat16/1 \
  --adapter arc2/training/checkpoints/sft_v1/final \
  --out arc2/data/models/qwen3_4b_ours_sft_v1
```

(~5 min on CPU.) Produces a swappable HF model dir at
`arc2/data/models/qwen3_4b_ours_sft_v1/`.

### 5. Bench it via c14_sft_v1_base

```bash
PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.bench.run_candidate c14_sft_v1_base --tier T1H --gpu 0
```

(~2-3h on 4090. Fits paired Δ vs current 32.48 % champion on 30 hard tasks.)

Result lands in `arc2/bench/results/c14_sft_v1_base/T1H.json`. If paired Δ
≥ **+1pp**, promote to T2 (full 120-task overnight on 4090).

## Smoke-validated facts (built up during your gym)

- Spark + vanilla transformers (no Unsloth) hits **96 % GPU util** on
  Qwen3-4B + LoRA r=256. The "Spark is 12× slower" memory note is now
  obsolete for the SFT path. (TTT path still goes through Unsloth, separate
  story.)
- Smoke loss decreased from 0.0215 → 0.0178 over 50 steps. Modest but
  steady. The starting loss is already low because NVARC's checkpoint
  was trained on RE-ARC.

## Things I built while you were gone

- `arc2/training/data/sft_pool/` — 41,556 puzzles assembled (RE-ARC × 100/family + ARC-AGI-1/2 train + ConceptARC)
- `arc2/training/{augment,dataset,train_sft,merge_lora}.py` — vanilla HF + PEFT pipeline
- `arc2/training/scripts/{launch_spark_full,launch_local_4090,status}.sh`
- `arc2/bench/candidates/c14_sft_v1_base.py` + `c15_sft_v2_bigpool.py` — bench candidates ready to run on the new merged checkpoint
- `arc2/training/{README,POST_TRAINING_RUNBOOK,STATUS_FOR_USER,WHEN_YOURE_BACK}.md` — runbooks
- `.gitignore` updates (training/checkpoints + data dirs excluded from git)

## If SFT v1 is still running when you check back

It probably won't be — should be done by 20:30. But if it is, just wait or
tail the log:

```bash
ssh gx10-a108.tail57a229.ts.net "tail -F /tmp/sft_v1_spark.log | tr '\r' '\n'"
```

## If SFT v1 failed

Pull the log + grep for the error:

```bash
ssh gx10-a108.tail57a229.ts.net "tail -100 /tmp/sft_v1_spark.log"
```

Common issues + fixes:
- OOM: drop `--max-length 2048` or `--lora-rank 128` and re-launch
- Disk full: `df -h /home` on Spark — checkpoints are ~1 GB each
- Process killed externally: re-launch via `arc2/training/scripts/launch_spark_full.sh sft_v1_retry --max-steps 300 --max-length 3072 --no-eval`

## Stop the SFT early (if needed)

```bash
ssh gx10-a108.tail57a229.ts.net "kill 3821676"
```

Latest checkpoint already saved is fine to use — pull + merge + bench from
e.g. `checkpoint-200/` instead of `final/`.

## Validation discipline (per your push)

You said: "I don't know if you will improve lol. Make sure to validate carefully to confirm improvement."

Required gates BEFORE crowning a winner — see `arc2/bench/VALIDATION_PROTOCOL.md`:

1. **Noise floor first**: c06_seed_calib gives σ_noise on T1H. Any candidate's
   claimed gain must be **≥ 2 × σ_noise** to be real signal.
2. **Multi-seed validation**: SFT v1 (seed=42) and SFT v1_seed43 (seed=43)
   trained on Spark A and Spark B respectively. If they give similar paired
   Δ, SFT is reproducible. Divergence > 2pp means training variance is high.
3. **T2 confirms T1H**: even a clean T1H win can be a fluke on the 30-task
   subset. Promote to T2 (full 120) overnight before claiming improvement.
4. **Multi-checkpoint test**: bench EACH checkpoint (50, 100, 150, 200, 250, 300).
   The peak is rarely the last step.

**Honest base rate for SFT v1**: NVARC trained Qwen3-4B on RE-ARC for 139 epochs.
Our v1 re-trains for 300 steps × grad-accum 4 = 1,200 examples on a SUBSET
of NVARC's data. Most likely outcome: **parity (±0.5pp)**. That's NOT
failure — it's the expected result that motivates SFT v2 with the
synthetic_claude_v1 pool (data NVARC has not seen).

## SFT v2 plan (after v1 confirms baseline + or - ε)

```bash
# 1. Rebuild pool with synthetic data included (new build_pool.py supports it)
python3 -m arc2.training.data.build_pool --max-per-family 250

# 2. New SFT v2 run on Spark (longer, more data — synth gets upsampled to ~5% of mix)
arc2/training/scripts/launch_spark_full.sh sft_v2 --max-steps 1500 --max-length 4096

# 3. Merge + bench c15_sft_v2_bigpool
PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.training.merge_lora \
  --base /home/son/.../qwen3_4b_grids15_sft139/transformers/bfloat16/1 \
  --adapter arc2/training/checkpoints/sft_v2/final \
  --out arc2/data/models/qwen3_4b_ours_sft_v2

PYTHONNOUSERSITE=1 /home/son/anaconda3/envs/arc2/bin/python \
  -m arc2.bench.run_candidate c15_sft_v2_bigpool --tier T1H --gpu 0
```

## ⚡ NEW: c06 noise-floor result is in (20:27 PT)

**Pure RNG-seed change → -2.56pp paired Δ on T1H**
- c06 (seed=11/13): 5/39 = 12.82%
- Champion (seed=42/2): 6/39 = 15.38%
- **σ_noise(T1H) ≈ 2.5pp** (single-pair point estimate)

**Implication**: any candidate's paired Δ on T1H must be **≥ 5pp** (2× noise) to
be a real signal. SFT v1 is unlikely to clear this bar (loss curve was flat,
NVARC's checkpoint already trained on the same data).

This is GOOD — it tells us where the bar actually is. Without c06 we'd have
been fooled by any "+2pp gain" thinking it was real.

## Predicted outcome for SFT v1 c14 bench

Based on flat loss curve + noise floor measurement:
- **Most likely**: paired Δ ∈ (-3pp, +3pp) → parity, no real signal
- **Best plausible**: +3-5pp if NVARC's training had specific gaps we hit
- **Real wins require**: NEW data NVARC hasn't seen → SFT v2 with synthetic_claude_v1.jsonl

This is exactly what your validation discipline asked for — we'll know
HONESTLY whether v1 is improvement or pipeline-validation-only. No
self-flattering claims.

## 🚨 Multi-seed validation result is in

| Candidate | Seed | T1H paired Δ |
|---|---|---|
| c14 (v1, seed=42) | 42 | +0.00pp (lucky) |
| **c16 (v1, seed=43)** | 43 | **-5.13pp** |
| c06 (just eval seed) | — | -2.56pp |

**SFT v1 mean across seeds ≈ -2.5pp** (slight regression, not parity).

The c14 alone reading was misleading — multi-seed exposed it. Going forward:
- Single-run "wins" below 6-10pp paired Δ on T1H are NOT actionable
- Multi-seed is mandatory for any SFT candidate
- v2 (with synth + handcraft data) needs to clear ≥+6-10pp to be real

## Status at 00:56 PT

| Job | Status |
|---|---|
| c06 (noise floor) | ✅ done — -2.56pp |
| c14 (v1) | ✅ done — +0.00pp |
| c16 (v1_seed43) | ✅ done — -5.13pp |
| **v2 training** (Spark A) | 🔄 26% (158/600 steps), ETA ~04:30 PT |

Once v2 finishes, auto-pull → merge → c17 bench will fire on the 4090
(currently free). Result lands ~07:00 PT.

If c17 paired Δ ≥ +6-10pp → real win, candidate for Kaggle submit
If c17 paired Δ < +6pp → still in noise band → need bigger pool / different recipe
