# 8x B300 RL lease: how to arrange inference and training (Lattice, 10-31)

Goal: one 4-hour lease (about 3 h 20 min after setup) continuing keep192 RL from step 40 (no skip-4). Maximise useful
updates, meaning correct-vs-wrong contrast on tasks the model sometimes solves. Codex (gpt-6-astra, max) reviews the same
question independently in b300_cluster_plan_codex_20261031.md.

## Rates per GPU (measured, then the assumptions)

| Quantity | Value | Source |
|---|---|---|
| Decode throughput at 128 / 256 / 384 / 512 lanes | 5.2k / 6.9k / ~8.1k / 8.7k tok/s | Vast sweep 10-31 (short contexts, so an upper bound) |
| Throughput at real lengths (30-60k contexts) | assume 0.7x of the sweep: ~5.5-6k at 384 lanes | **assumption**: attention cost grows with context |
| KV capacity | 13.9M tokens | measured |
| Mean answer length, keep192 RL step 40-41 | 28-47k (assume 40k) | GH200 step 41 = 28k; B300 P1/PT/W = 40-47k |
| Grad tokens per answer (headtail 4k + 8k) | ~5.4k | rl_log, 10-30 |
| Training throughput | 400 grad tok/s (280-470) | B300 10-31, ckpt on, chunk 8k |

So one GPU produces about 21M tokens/h, about **530 answers/h** when it only generates. It consumes about 1.44M grad
tokens/h, about **270 answers/h** when it only trains. **Training is about 2x slower than generation per answer**, so the
update, not the lanes, limits the lease.

## Layouts

| Layout | Answers / h (8 GPUs) | Optimizer steps in 3.3 h | Idle time | New code | Risk |
|---|---|---|---|---|---|
| **A. Colocated DP** (each GPU generates its share, then trains, then the gradients are averaged) | ~1,400 (harmonic 1/(1/530+1/270) = 179 per GPU) | 3 steps of ~1,500 answers (TPS 24) | rollout tail: the GPU idles as lanes empty (~20% of rollout) | none (kit ready, tested on CPU) | low |
| **B. Disaggregated async**: 3 GPUs only generate (refill lanes as groups finish, never sleep), 5 only train DP on finished groups; adapter pushed to servers after each update (1-step stale) | min(3x530, 5x270) = ~1,350 | **~15** (an update every ~256 answers, ~13 min) | none on either side | rollout queue + trainer consumer + adapter push: ~3-4 h to build and test | medium-high (new code under deadline) |
| C. Colocated with smaller batches (TPS 16, 128 answers/GPU) | ~1,250 (more tail waste) | ~4 of ~1,000 | more tail per answer | none | low |

Total answers barely differ (~4.5k in the lease): **the layouts mostly differ in how many optimizer steps they give**. B
gives 5x more updates from the same answers and removes the rollout tail, because servers refill lanes with new tasks
instead of waiting for the slowest answer of the step. B also fits inference at its measured sweet spot (384-448 lanes, kept
full continuously). A uses about 192 lanes per GPU, because more answers per step lengthen the update before the next step
can start.

## Training speed is the biggest lever

- With grad throughput at 400 tok/s, an update over 1,536 answers (8 GPUs x 192) takes ~43 min. Gradient checkpointing
  off (275 GB vs a 58 GB peak) usually saves the ~30% recompute. A bigger chunk (16-32k) cuts kernel launches.
  Unmeasured: the first step must measure it (rank 0: chunk 8k ckpt on; rank 1: CKPT=0; rank 2: CHUNK=32768).
  A 1.5x training speedup makes A's step ~55 min instead of ~70 and B's split ~4:4.
- Grad tokens per answer: 5.4k of an average 40k answer. Halving it (headtail 2k + 4k) halves training time with less
  signal per answer. Don't change it on this lease; it would be a recipe change without evidence.

## Rollout sizing for A (per GPU)

- 192 answers (TPS 24) on 192 lanes is about 7.7M tokens per step, 55% of KV at 40k average. That stays under KV even as
  answers grow, so expect few preemptions.
- Rollout time is max(tokens / throughput, tail): 7.7M / ~5k ≈ 26 min, and the tail is about the same. Then a ~43 min update.
  **Step ≈ 70 min, 3 steps ≈ 4,600 answers.**
- More lanes (384) would make the rollout ~35 min but the update ~86 min, so fewer steps. In layout A, inference beyond
  ~200 lanes does not pay until training gets faster.

## Recommendation

1. **Go with A now** (no new code). 8 ranks DP, TPS=24, LANES=192, extended pool (about 2.7k tasks; 3 steps x 192 tasks =
   576 drawn, no shortage), correctness cooldown, autotune off.
   - First step: ranks 1 and 2 test CKPT=0 and CHUNK=32768 (the math is identical, so each rank's t_train and peak memory
     compare directly).
   - From step 2: all ranks use the fastest. If training speeds up ≥1.4x, raise TPS to 32-40 for steps 2-3.
2. **Build B before the next lease** (or during this one, if one is booked later). It is the right design: 5x more updates
   and inference at 384-448 lanes all the time.
3. **First 15 minutes, go/no-go:**
   - all 8 servers ready;
   - per-rank KV < 85% with 0 preemptions;
   - GPU busy > 90% in rollout;
   - load average < 240;
   - after step 1: all ranks' adapter sha256 identical, dp weight_total = sum of locals, members 0-7.
   - Any rank failing its gate → relaunch with SKIPCHECK=1; DPTIMEOUT 600.
4. **Monitoring:** every 5 minutes, KV, running/waiting, GPU busy, load, phase, step times. Post a measured sizing table
   after step 1.

## Risks

- A rank dies: the others wait up to DPTIMEOUT (600 s) per step. Mitigation: relaunch rejoins from rank 0.
- Real-length throughput is lower than assumed: the rollout runs longer. Read it from step 1.
- Data: the extended pool's priors come from keep192 step 39. Tasks it now always solves get one draw and then cool down.
