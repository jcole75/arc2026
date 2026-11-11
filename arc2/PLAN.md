# ARC-AGI-2 — 6-month plan

**Goal**: top-10 leaderboard on [ARC Prize 2026 ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2) + paper-track writeup ($50 K).
**Final-submission deadline**: 2026-11-02. Paper-track due: 2026-11-08. Today: 2026-04-28.
**Realistic top-10 target by deadline**: **45-50 %** (today's #1 is nvbanana 39.44; bar will rise).

---

## Where we stand (2026-04-28)

| Asset | Status |
|---|---|
| Local NVARC fork (`arc2/runner/`) | **32.48 %** on 113/120 public eval (8.45 h on 4090) |
| Local JC fork (`arc2/runner_jc/`) | 29.11 %, 5.96 h — 30 % faster but 3.37 pp worse; **abandoned for submission** |
| Vanilla-transformers port (`arc2/runner_vanilla/`) | scaffolded; model loads; TTT pending (HF Trainer needs pre-tokenize) |
| Kaggle hybrid notebook (`sonphamorg/arc2026-hybrid-v1`) | code correct; **blocked on manual GPU-set in UI** |
| Current leaderboard score | 0.00 (early identity-fallback submission) |

Leaderboard plateaus today: nvbanana 39.44 alone, then 33.47, 32.64 (8 teams), 31.81 (11), 30.97 (33 teams = the largest "vanilla NVARC" cluster).

---

## Hardware roster + daily budget

| Box | Daily ARC budget | Role | Compute (rel. 4090) |
|---|---|---|---|
| **H100 (80 GB)** — TBD access | **4 h/day** | T2 promotion runs (~3.4h) OR 4× T1 sweeps | ~2.5× |
| **RTX 4090 (24 GB)** — local | unlimited (this box) | T1 inner loop, overnight T2 fallback | 1× |
| 2× DGX Spark (GB10, 128 GB) — `gx10-a108` reachable | unlimited (when ported) | Parallel research swarm post vanilla port | 0.08× pre-port / ~1× post |
| Strix Halo (weekends, ROCm) | weekends only | Synthetic ARC task gen via local LLM | ~0.3× |
| Kaggle 4× L4 / 12 h | 5 submissions/day cap | Leaderboard rerun only | (eval target) |

**H100 access**: not yet wired up. Need to determine: separate hostname (probably `som.tail57a229.ts.net` — currently times out), shared filesystem? rsync workdir? Once accessible, bench framework's `--gpu` flag becomes box-targeted via SSH.

### Daily-flow math under the 4 h/day H100 budget

Per-task wall (vanilla `runner/`, 4.5 min/task average over 113 tasks):
- T1 (30 tasks): ~2.25h on 4090, ~0.9h on H100
- T2 (120 tasks): ~8.45h on 4090, ~3.4h on H100
- T3 (~280 tasks once ConceptARC plumbed): ~21h on 4090, ~8h on H100

Daily allocation:
- **H100 (4 h)**: 1 T2 promotion run (3.4h) **OR** 4-5 T1 sweep candidates (0.9h each)
- **4090 (24 h)**: 6-10 T1 candidates / day or 1 overnight T2 (8h) + 4 T1 in remaining 16h
- **Combined T1 throughput**: 10+ candidates/day → 5/day target very achievable
- **T2 throughput**: 1-2 promotions/day across both boxes

---

## Phased plan

### Phase 0 — Submission machinery — week 1 (now → 2026-05-05)
- Submit `arc2026-hybrid-v1` via Kaggle UI → land **~32 %** on leaderboard, replace 0.00
- Lock the iteration loop: `arc2/runner/local_starter.py` + `arc2/local_eval.py` daily
- Crown vanilla NVARC fork as seed champion in `arc2/RECORD.md`
- Stand up the daily eval cadence

### Phase 1 — Inference-only wins — weeks 2-5 (2026-05-05 → 2026-06-01)
No new training, no Spark dependency. Stack on top of NVARC's pipeline.
1. Strategic `attempt_1` / `attempt_2` split (zero compute) — different vote algos for the two attempts, force shape diversity
2. Structural-prior filter on candidates (zero compute) — palette ⊆ train palette, output dim relations, symmetry preservation
3. Voting algorithm mix (`α·kgmon + (1-α)·probmul_3` swept) (zero compute)
4. Aug count 16 → 32 (~1.5× decode wall, fits in budget)
5. Cross-checkpoint ensemble: 4B + 2B vote (~1.3× total wall)
6. Self-consistency verification (4-th-demo trick) — strongest single lever

Target: **38-40 %** by 2026-06-01. Each item gates on local CI-clear win on 120-task eval.

### Phase 2 — Unlock the Sparks — weeks 6-9 (2026-06-01 → 2026-07-05)
- Finish vanilla-transformers port: pre-tokenize + HF `Trainer` (or `trl.SFTTrainer`)
- Validate on 4090: must score within ±1 pp of Unsloth version on 120-task eval
- Deploy on H100 → expect ~3× 4090 throughput
- Deploy on each Spark → expect ~1× 4090 throughput on vanilla path
- Deploy parallel swarm on 2× Spark + 1× H100 + 1× 4090 = **~5× research compute** vs solo 4090

Target: research velocity ≥ 4× for hyperparameter sweeps and architecture experiments.

### Phase 3 — Bigger model + synthetic data — weeks 10-15 (2026-07-05 → 2026-08-16)
- Try Qwen3-7B (Qwen3-14B does NOT fit on 4× L4 — needs tensor-parallel rewrite, deferred to Phase 4+)
- Build custom synthetic ARC task generator on Strix Halo weekends (RE-ARC-style)
- Use synthetic tasks for SFT augmentation before TTT (per-task LoRA still applies)
- Bi-directional TTT (output→input cycle consistency)

Target: **42-45 %**.

### ⚠️ Hard constraint: 4× L4 / 23 GB per rank / 12 h wall

Kaggle rerun hardware caps the SUBMITTABLE candidate space. Memory math per L4:
- Qwen3-4B BF16 + LoRA-256 + Adam states + grad-ckpt activations ≈ **16-20 GB ✓** (NVARC's spot)
- Qwen3-7B BF16 + LoRA-256 + Adam + grad-ckpt ≈ **22-25 GB tight** (verify on 4090 first)
- Qwen3-14B BF16 alone is 28 GB → **does NOT fit**, requires tensor-parallel rewrite

**Bench-framework rule**: a candidate is SUBMITTABLE only if it fits 4090 (24 GB)
with NVARC's `gradient_checkpointing=True` + `use_gradient_checkpointing="unsloth"`
+ embed_tokens/lm_head DROPPED from target_modules. Candidates that only run on
H100 (e.g., c04 with rank-384 + embed/lm_head re-enabled) are RESEARCH-only —
explore capacity ceiling, but the final form pushed to Kaggle must respect the
4090/L4 envelope. Add `SUBMITTABLE = False` flag in candidate file to mark these.

### Phase 4 — Architecture moves — weeks 16-22 (2026-08-16 → 2026-09-27)
Pick 1-2 of these based on what Phase 3 learns:
- ARChitects-style masked-diffusion experimentation
- Hybrid program-search + LLM (LLM proposes programs, grid-execution verifies)
- Test-time MCTS over candidate outputs
- Multi-temperature sampling ensemble

Target: **47-50 %** if any breakthrough lands; safe floor 42-45 %.

### Phase 5 — Lock + writeup — weeks 22-26 (2026-09-27 → 2026-11-02)
- Freeze candidate by 2026-10-15
- Stress-test reliability on Kaggle hardware (full 12-h rerun simulation)
- Writeup for paper track ($50 K) — start drafting at month 4 in parallel
- Final submission window: last week of October

---

## Decision rules

- **Promote a candidate**: CI-clear win on 120-task local eval (n=157 inputs, ±~7 pp at p≈0.30) AND no regression on the Spark-time / Kaggle-time gates
- **Submit to leaderboard**: every `kaggle competitions submit` requires explicit user approval (CLAUDE.md rule). Never auto-submit. The 5/day cap is real money; we don't burn slots without intent.
- **Abandon a candidate**: -1 pp at n=120 (clearly below noise floor) → kill, log, move on
- **Hardware allocation**: 4090 for fast iteration, H100 for biggest models, Sparks for parallel sweeps once vanilla port lands

---

## Open questions / risks

1. **Spark unlock timing** — if vanilla port slips past 2026-07-05, we lose ~4 weeks of parallel compute. Mitigation: ports of NVARC have been published by the community; check Kaggle discussion pages monthly.
2. **HF Trainer vs Unsloth gradient checkpointing** — small loss-curve diff possible. Mitigation: validate by score not loss; ±1 pp tolerance.
3. **bf16 numerics** — JC fork showed bf16 nll costs 3.37 pp. Lesson banked: keep nll in fp32 in vanilla port and any future variant.
4. **Leaderboard creep** — top score 39.44 today; could be 50+ by 2026-11. We need genuine novelty, not just NVARC + dust.
5. **DGX Spark Blackwell sm_121** — vanilla `attn_implementation="sdpa"` may fall back to slow path on sm_121 too. Bench before committing weeks of training.

---

## Active workstreams (status at 2026-04-28)

### Track A — Hybrid Kaggle submission (`arc2/kaggle_kernel_hybrid/`)
- Build script: `python3 -m arc2.kaggle_kernel_hybrid.build_notebook`
- Generates `arc2026_hybrid.ipynb` from JC's docker shell + our `arc_solver.py`
- Pushed twice (v1, v2). Both ERROR'd because Kaggle CLI doesn't assign GPU.
- **Blocked on manual UI GPU swap** to unblock submission.

### Track B — Vanilla-transformers port (`arc2/runner_vanilla/`)
- `arc_solver_vanilla.py` mechanically ported from `arc2/runner/arc_solver.py` (15.7 KB, syntax-clean)
- Surface mapping in `runner_vanilla/PORT_NOTES.md`: 14 Unsloth refs replaced
- Smoke result: model loads ✓, TTT errors at `Trainer._remove_unused_columns` because HF Trainer needs pre-tokenized data (Unsloth's SFT-trainer auto-tokenized)
- **Next**: pre-tokenize via `train_ds.map(lambda x: tokenizer(x["text"]))` OR switch to `trl.SFTTrainer`
- Then 4090 validation gate before Spark deploy

### Track C — Phase 1 inference-only ideas (`arc2/iterations/` — TBD)
- All six items in Phase 1 are independent. Implement as standalone modules that wrap the existing decoder output dir.
- Each ships its own clarify-and-CI gate before being merged into `arc2/runner/`.

---

## Last updated
2026-04-28 — initial plan written after Day-1 exploration session.
Next review: end of Phase 0 (~2026-05-05) — confirm leaderboard score, set Phase 1 priorities.
