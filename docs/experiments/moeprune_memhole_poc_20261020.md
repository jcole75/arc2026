# MoE expert pruning + router recovery + memory-hole RL — proof of concept on Qwen3.6-35B-A3B (2026-10-20)

User request (10-20): build a program for MoE pruning with intelligent per-layer budgets, recover the pruned model by
training the router on data recorded from the original, then RL with the memory hole (rolling attention window) so the
model handles a short rolling context and more attempts fit concurrently on Kaggle. Target: Qwen3.8-Flash-Next for ARC-2;
proof of concept on a smaller Qwen MoE.

## At a glance (updated 10-22 20:00 CT)
Qwen3.6-35B-A3B, 468 held-out forge tasks, thinking, 16k cap, 1 attempt per task, paired sign tests vs the unpruned
base (30.1 % solved, 66 % of attempts capped). Details and caveats in Results below.
| question | answer |
|---|---|
| Which experts to drop? | **REAP** (mean gate·‖out‖ over routed tokens): 4× lower held-out KL than routing mass at 50 %, 6× lower than frequency; keeps the super experts (frequency drops two of the top five). |
| How many per layer? | Per-layer proxies mislead (single-layer KLs are 3–7× sub-additive). **Hill-climbing on the combined model's KL** beats uniform by 14 % (50 %) and 32 % (62.5 %) in held-out KL. |
| Does pruning alone hurt? | At 50 %, within noise: uniform REAP 28.0 %, search 33.5 %, frequency 30.1 %. |
| Does router training recover it? | **Yes, and more:** end-to-end router KD (only router rows train, ~25 min) gives 36.8 % (uniform) and **38.5 %** (search mask), vs base 30.1 %. Layer-local fitting (the only option on Flash-Next) gets about half the gain (~33 %). In-domain calibration: domain specialisation, not general capability. Seed-4 repeat queued. |
| How short can the window be? | Unpruned: W4096 free (29.7 %), W2048 −6.6 (23.5 %), W1024 −14.5 (15.6 %). |
| Does RL fix the window? | **Not specifically (so far).** 20 RL steps under W2048 raised windowed accuracy 17.9 → 25.4 % (p 0.0009) **and** full-attention accuracy 32.9 → 40.4 % (p 0.0003; bf16, paired): the same +7.5 in both modes, so the window gap stayed 15 points. The RL made the model shorter and more decisive (full-attention cap hits 62.6 → 41.2 %), not window-robust. A full-attention RL control (q58l, 10-22/23) tests whether training under the window matters at all. fla's DeltaNet backward is off on some layers (worst cos 0.65) but does not change training outcomes here. |

## Why Qwen3.6-35B-A3B
Smallest Qwen MoE on HF (the 3.5/3.6/3.9 lines have no smaller MoE; 3.9 has none listed). Same family as Flash-Next:
hybrid Gated-DeltaNet + gated full attention (3:1, 40 layers), 256 routed experts top-8 + 1 shared expert, MTP head.
bf16 = 67 GB, so it runs on the GH200 only. vLLM 0.30 serves it (`Qwen3_5MoeForConditionalGeneration`, MoE block =
`Qwen3NextSparseMoeBlock`), so the R-SWA memory-hole patches already in the repo apply unchanged.

## Task and panels
ARC Concept Forge train_safe corpus (synthetic, generic core knowledge; quarantine partition never used), small boards
(≤ 15 per side, ≤ 1,800 cells, 2–5 train pairs, 1 test) so a thinking attempt is a few thousand tokens:
`scripts/moeprune/build_panels.py` → `/media/jcole75/8T/arc2026-data/moeprune_panels_20261020/` (also on GH200 NFS
`$MP/panels`):
- **calib**: 626 tasks / 223 families from the `train` partition → base traces, routing capture, router KD, RL prompts.
- **evalcand**: 468 tasks / 243 families from `test_unseen_composition` + `validation_parameter_holdout` → all accuracy.
Prompt = ARC Prize system prompt with JSON grids; answer = last JSON grid; Qwen thinking sampling (T 1.0, top-k 20,
top-p 0.95), 16k-token cap.

## Pipeline (scripts/moeprune/)
| step | script | what |
|---|---|---|
| J1 | `gen_client.py` (`q58d`) | base model: evalcand ×4 (screen; "base-solvable" subset), calib ×2 (teacher traces) |
| J2 | `capture.py` (`q58e`) | one HF pass over the teacher traces: per-layer per-expert routing stats (count, mass, soft, REAP, EAN) + teacher top-64 log-probs; ranking-criterion comparison by held-out KL; **per-layer KL sensitivity curves**; uniform and **non-uniform masks (exact DP / multiple-choice knapsack)** at 25 / 37.5 / 50 / 62.5 % |
| J4 | `train_router.py` (`q58f`) | router recovery for the 50 % masks: only router weights train; loss = KL to recorded teacher top-64 (+ tail) + per-layer local MoE-output reconstruction against the unpruned layer |
| J5 | `q58g` | vLLM accuracy of masks, recovered routers, and unpruned memory-hole baselines (W = 1024/2048/4096) |
| J6 | `rl_memhole.py` (`q58h`) | RL under the window on the best recovered model (W, model picked by `pick_rl_setup.py`) |
| J7 | `q58i` | accuracy of the RL'd model under the window and with full attention |

Mechanics:
- **Masked pruning** (`moe_lib.py`): dropped experts get logit −∞ before softmax/top-k, which is exactly physical removal
  (checked: masked vs physically sliced experts agree to fp32 rounding; own MoE forward = stock HF forward exactly).
  vLLM side: `patch_vllm030_moemask.py` (env `ARC_MOE_MASK`, `ARC_MOE_ROUTER`) adds the bias in the MoE runner and swaps
  router weights at load. Memory is not saved in this PoC (accuracy only); `moe_lib.physical_prune` slices per-layer.
- **Per-layer allocation:** for each layer l and drop level k ∈ {32, …, 224}, prune only layer l and measure the KL of the
  final next-token distribution vs the base on held-aside traces (re-running layers l..39 from cached layer inputs).
  Sum of single-layer KLs is the (second-order additive) cost; DP picks per-layer drops (multiples of 8, ≥ 32 kept)
  minimising it under the total budget. Combined masks are then measured on separate held-out traces (additivity check).
- **Memory-hole attention in training** (`rswa_attn.py`): query q sees key k iff k ≤ q and (k < P or q − k < W), exactly
  the vLLM R-SWA kernel mask (ARC_RSWA_HEAD = 0); checked equal to a dense reference to 1e-15. RL step 0 also compares
  HF window log-probs with vLLM's sampled-token log-probs.
- **RL loop:** one vLLM server (sleep mode + `/collective_rpc` weight sync via `vllm_ext.py`) and one HF trainer on the
  same GPU; LoRA r32 on attention q/k/v/o and DeltaNet in_proj_qkv/in_proj_z/out_proj; on-policy policy gradient with
  group-mean baseline (8 samples × 32 tasks per step), reward = exact grid match.

## Run log
- 16:13 CT J1 started (ARC-3 released early). bf16 serving: 66 GB weights leave a 16 GiB KV pool → ~59 streams
  (28 with MTP-2), ~2.7k tok/s. Restarted twice: MTP-2 (accept length 2.6), then **served FP8** (official block-e4m3
  checkpoint; routers stay bf16, so the mask / router patch is unchanged): 34 GB weights, 1.5M-token pool, ~157
  streams, **8.2k tok/s**. Every vLLM job without RL weight sync (J1, J5) serves FP8; the RL jobs (J6/J7) serve bf16 and
  carry their own baselines. The first ~200 J1 records are bf16 (resumable records kept). evalcand screening cut to
  1 sample (was 4).
- **Base (J1, 358 eval tasks, 16k cap): 31.8 % solved; 61 % of attempts hit the cap; 74 % of finished attempts are
  correct**, mean 13.8k tokens. Qwen3.6 thinks long on these. The cap stays at 16k: it is the budget-limited regime that
  matters on Kaggle (pruning that lengthens reasoning shows up as lost solves, as it would there), and it makes a 1–4k
  attention window bind hard.

- J2 (17:56–18:35): HF on the GH200 runs ~15k tok/s (stats pass 5.4M tokens in ~5 min). 427 finished calib traces
  (finish = stop): 15 sens, 17 held, 395 rest.
- Sensitivity curves showed ~0.001 KL at the smallest drop in every layer; a measured re-run floor is exactly 0
  (q58e2), so that cost is real, not noise. Masks unchanged.
- Router KD at lr 3e-4 raised held KL (0.0089 → 0.0109 at step 50); router weights have std 0.012–0.023, so Adam at
  3e-4 moves every weight by more than its size in ~100 steps. Restarted at **lr 2e-5** with best-checkpoint saving.
- 19:20 Read the user's brief "Claude MoE pruning and recovery" (Downloads PDF, 10-19). Matches: REAP on the model's own
  generations, searched (EvoESAP-style) non-uniform allocation, router-only KD as the cheap fix, generative eval.
  Added from it: a super-expert check (`super_experts.py`, extreme output peaks must never be dropped). Noted for later:
  router-distribution KD term; calibration must match the deployment domain (ARC-2 traces for Flash-Next, not forge).

## Results
### Ranking criterion (held-out KL vs base, uniform masks; 17 held traces, 215k tokens)
| criterion | 25 % | 50 % |
|---|---:|---:|
| **REAP** (mean gate·‖out‖ over routed tokens) | **0.0028** | **0.0089** |
| REAP sum (× frequency) | 0.0029 | 0.0152 |
| EAN (mean ‖out‖) | 0.0032 | 0.0283 |
| routing mass (the Flash-Next prune25/37.5/50 masks) | 0.0064 | 0.0357 |
| count (frequency) | 0.0072 | 0.0554 |
| soft (full-softmax mass) | 0.1618 | 0.3375 |

### Allocation: additive KL-curve DP vs uniform (REAP; held-out KL)
| prune | uniform | DP non-uniform | DP predicted (sum of single-layer KL): non-uni / uniform |
|---|---:|---:|---|
| 25 % | 0.0028 | 0.0029 | 0.0067 / 0.0208 |
| 37.5 % | 0.0043 | 0.0062 | 0.0148 / 0.0242 |
| 50 % | 0.0089 | 0.0090 | 0.0258 / 0.0310 |
| 62.5 % | 0.0192 | **0.0138** | 0.0397 / 0.0428 |
Single-layer KLs are strongly sub-additive (the sum overstates the combined KL 3–7×; every layer pays ~0.001 for its
first 32 drops), so the DP's predicted 3× gain at 25 % is absent. It helps only at 62.5 %. The DP piles drops into the
last 20 layers and spares the first ~10. Replaced by direct search on combined KL (`search_alloc.py`, q58fz).

### Allocation by direct search on the combined model (`search_alloc.py`, q58fz)
Hill-climb on per-layer drop counts scored by the combined masked model's KL on the 15 sens traces (12 rounds × 6
proposals, moves of 16 experts between layers, ~12 min per fraction); held-out traces never used in the search.
| prune | uniform REAP | additive DP | **search** |
|---|---:|---:|---:|
| 50 % | 0.00887 | 0.00902 | **0.00760** (−14 %) |
| 62.5 % | 0.01917 | 0.01377 | **0.01305** (−32 %) |
50 % search drops per layer stay near uniform (96–160): extra pruning in layers 3, 22–25, 38; less in 14, 9, 15, 21, 36.
The DP masks at 37.5 / 62.5 % were dropped from the accuracy eval (superseded); the 50 % search mask also gets router
KD (q58gz) and its own accuracy arm.

### Router recovery (50 % masks, lr 2e-5, 150 steps × 32k tokens, held-out KL)
| mask | step 0 | 25 | 50 | 75 | 100 | 125 | 150 |
|---|---:|---:|---:|---:|---:|---:|---:|
| uniform REAP, end-to-end (KD + local) | 0.0089 | 0.0063 | 0.0060 | 0.0059 | 0.0059 | 0.0059 | **0.0059** (−34 %) |
| DP non-uniform REAP, end-to-end | 0.0090 | 0.0075 | 0.0073 | 0.0071 | 0.0071 | **0.0071** (−21 %) | 0.0072 |
| uniform REAP, **layer-local** lr 2e-5 | 0.0089 | | | | | 0.0081 | **0.0079** (−11 %) |
| uniform REAP, **layer-local** lr 1e-4 | 0.0089 | **0.0075** (−15 %) | 0.0078 | 0.0077 | 0.0076 | 0.0077 | |
End-to-end = KL to the teacher's top-64 + per-layer MoE-output MSE on the student's own (not detached) inputs; ~25 min
on the GH200. Most of the gain comes in the first 25 steps (0.8M tokens). Layer-local (ARC-3's Flash-Next design:
teacher-trajectory inputs, detached, MSE only) recovers a third to a half as much and saturates within 25 steps, so
more data won't close the gap. Selection dwarfs repair: REAP sliced 0.0089 vs gate-mass sliced 0.0357.

### Memory-hole baselines (J5; unpruned, served FP8, Triton attention, 468 evalcand tasks, 1 sample seed 3, 16k cap)
| attention | solved | vs full | discordant +/− | p (sign) | mean tokens | cap hits |
|---|---:|---:|---:|---:|---:|---:|
| full | 30.1 % | — | — | — | 14.4k | 66.0 % |
| R-SWA W = 4096 | 29.7 % | −0.4 | 45/47 | 0.92 | 14.3k | 65.8 % |
| R-SWA W = 2048 | 23.5 % | −6.6 | 28/59 | 0.001 | 14.8k | 74.1 % |
| R-SWA W = 1024 | 15.6 % | −14.5 | 16/84 | 3e-12 | 15.5k | 82.5 % |
As on the 27B (Oct 7–10), the loss tracks the visible budget: a window of ~1/3–1/4 of a typical trace is free, below
that attempts get longer and cap out. RL target: **W = 2048** (picker threshold lowered to 5 points): the realistic
aggressive window (per-attempt attention KV plateaus at ~prompt + 2k ≈ 5k tokens vs ~17k full, ~3.4× the concurrency)
with a significant gap to close and a 23 % success rate (enough mixed groups for the group baseline).

### Accuracy of masks and router-recovered models (J5; same setup as the baselines, paired with `base`)
| arm | solved | vs base | discordant +/− | p | cap hits | mean tokens |
|---|---:|---:|---:|---:|---:|---:|
| base (full) | 30.1 % | — | — | — | 66.0 % | 14.4k |
| mask only: REAP uniform 25 % | 32.7 % | +2.6 | 53/41 | 0.26 | 60.9 % | 14.2k |
| mask only: REAP uniform 50 % | 28.0 % | −2.1 | 42/52 | 0.35 | 70.9 % | 14.7k |
| mask only: REAP DP non-uniform 50 % | 25.6 % | −4.5 | 41/62 | 0.048 | 72.0 % | 14.9k |
| mask only: REAP search 50 % | 33.5 % | +3.4 | 55/39 | 0.12 | 60.0 % | 14.2k |
| mask only: REAP search 62.5 % | 32.5 % | +2.4 | 60/49 | 0.34 | 53.6 % | 13.7k |
| mask only: frequency uniform 50 % | 30.1 % | 0.0 | 51/51 | 1 | 65.6 % | 13.8k |
| REAP uniform 50 % + router KD end-to-end | **36.8 %** | **+6.6** | 69/38 | 0.004 | 49.8 % | 13.6k |
| REAP DP non-uniform 50 % + router KD end-to-end | 36.3 % | +6.2 | 66/37 | 0.006 | 55.3 % | 13.9k |
| REAP uniform 50 % + layer-local router, lr 2e-5 | 33.1 % | +3.0 | 63/49 | 0.22 | 60.0 % | 14.1k |
| REAP uniform 50 % + layer-local router, lr 1e-4 | 32.9 % | +2.8 | 55/42 | 0.22 | 59.0 % | 14.0k |

Readings (one attempt per task; a seed-4 repeat of base / mask / KD is queued, q58j):
- **Router training carries the result.** Same REAP-50 mask: mask only 28.0 → layer-local ~33 (+5) → end-to-end 36.8
  (+9); DP mask 25.6 → 36.3 (+11). The held-out KL order (0.0089 / 0.0075–0.0079 / 0.0059) predicted it.
- The repaired 50 % model beats the unpruned base, by finishing more attempts within the cap (50 % vs 66 % cap-outs).
  Calibration (forge train partition) is in-domain for this eval (held-out compositions/parameters of the same
  families): the brief's "pruning specialises the model to its calibration domain", working in our favour. Not evidence
  of general capability; for ARC-2, calibrate on ARC-2 traces.
- One-shot selection: the combined-KL search mask is the best 50 % mask; the DP mask the worst (as its KL said).
  Frequency-50 ties base on accuracy despite 6× the KL of REAP-50: single-attempt accuracy on 468 tasks is noisy
  (±~3 points), and KL ranks masks more finely.

### Super experts (peak |output| per expert, 40 calib traces)
Peaks grow steeply with depth (layer 39 holds the top 19 of 20; global median 0.22, top 71.5). REAP 50 % keeps all 20
highest-peak experts; frequency 50 % drops two of the top five, (39,238) and (39,149), and 83 globally flagged experts.
The script now also flags per layer (the global threshold is dominated by the last layer).

### Decisions 10-20 evening
- User: keep the PoC on Qwen3.6 and send results to ARC-3 (they re-planned their 10-21 Flash-Next router block: REAP
  masks at 50/43.75 %, super-expert guard, lr check). ARC-3's trainer is layer-local (fla gradients wrong on Flash-Next),
  so q58fx runs the same layer-local fitting here (`--local-mode teacher_inputs --kd-weight 0`: original model on the
  main path, each pruned router fitted on detached teacher-trajectory inputs) at lr 2e-5 and 1e-4 for a head-to-head.
- Queue after q58f: q58fx layer-local, q58fy super experts, q58fz combined-KL search, q58g eval (FP8; arms trimmed:
  no nonuni 25 %, no frequency 25 %), q58h RL, q58i RL eval.

### Search mask + router KD (q58gz) and the RL starting point
REAP search 50 % + end-to-end router KD: **38.5 %** on evalcand (mask only 33.5 %, base 30.1 %); the best pruned model,
so the RL starts from it (`pick_rl_setup.py`: W = 2048, 216 RL tasks = calib "rest" tasks with ≥ 1 correct base
attempt in J1).

### Memory-hole RL (q58h, from 03:54 CT 10-21)
- Setup: bf16 vLLM 0.30 server (R-SWA W = 2048, mask + routers, MTP-2, sleep mode, weight-sync extension) + HF trainer on
  the same GH200; LoRA r32 (28.5M params, 130 modules: attention q/k/v/o, DeltaNet in_proj_qkv/in_proj_z/out_proj);
  32 tasks × 8 samples per step, 16k cap, lr 5e-5, on-policy policy gradient with group-mean baseline.
- First launch: some rollout requests failed with HTTP 400 once they also asked for sampled-token log-probs (only the
  step-0 exactness check needs them); the probe now uses two separate n = 1 requests and the batch never asks for
  log-probs.
- **Exactness (HF window mask vs vLLM R-SWA decode, 2 × 6k-token samples):** mean |Δ log-prob| 0.006–0.008 with the
  window mask vs 0.017–0.037 with full attention (0.024–0.058 on tokens past W). The trainer sees exactly what the
  server decoded.
- Step 1: reward 0.31, cap rate 66 %, 27/32 tasks with a success, 216/256 samples with non-zero advantage; weight sync
  130 HF tensors → 80 vLLM params (fused qkv / qkvz), as expected. 36 min per step (rollout 20, training 15): ~43
  streams fit in the bf16 KV pool at ~4k tok/s.
- **lr 5e-5 attempt (steps 1–3, stopped 05:40 CT):** reward 0.31 / 0.27 / 0.19, cap rate 66 / 70 / 77 %, mean length
  14.0k / 14.1k / 14.6k, grad norm 0.008 / 0.016 / 0.163. Different tasks each step: difficulty-adjusted (÷ the tasks'
  J1 base success) 0.36 / 0.39 / 0.26, so step 3 is a real drop. lr 5e-5 is ~5× the usual LoRA-RL rate (~10× the
  full-FT ~1e-6), and with one Adam step per batch the early updates are near sign steps. Restarted from step 0 at
  **lr 1e-5** (log kept in `attempt_lr5e-5/`).
- **lr 1e-5 run (from 05:39 CT), same task sequence as the 5e-5 attempt:**
  | step | reward 5e-5 / 1e-5 | cap rate 5e-5 / 1e-5 | grad norm 5e-5 / 1e-5 | 1e-5 reward ÷ tasks' J1 success |
  |---|---|---|---|---:|
  | 1 | 0.31 / 0.32 | 66 / 67 % | 0.008 / 0.010 | 0.37 |
  | 2 | 0.27 / 0.30 | 70 / 67 % | 0.016 / 0.010 | 0.43 |
  | 3 | 0.19 / 0.25 | 77 / 71 % | 0.163 / 0.009 | 0.34 |
  Stable (no length blow-up, flat grad norm); no improvement signal yet at 3 steps. Paused for ARC-3's 08:05 claim;
  resumes from the per-step checkpoint at 16:00 (q58h requeued), then q58i (window / full eval at steps 10 and 20) and
  q58j (seed-4 repeat of base / mask / router KD).
  Step 4 (before the 08:05 claim): reward 0.27, cap rate 69 %, difficulty-adjusted 0.35; checkpoint `adapter_step4`.
  Paused cleanly (rc 75); resume copy queued.

### Context from the ARC-2 coordinator (10-21 08:40 CT)
- The Flash-Next masks we serve (`configs/flashnext/*arc2_capture*`, keep384_jack) are routing-mass ranked; the next
  overlay build re-ranks by REAP (this PoC's 4× KL result).
- Son's INT4 Flash-Next stack (INT4 dense requant + INT4 KV) is accuracy-broken on ARC (27/30 cap-outs, 0 solved on
  eval120's 30 smallest outputs, vs 16–18 for the GH200 NVFP4/BF16 stacks); the BF16-dense arm recovers (3/4 so far).
  Details in the plan doc.
- GH200 queue: q58g9 self-check A/B (~4 h, user-approved) runs first after ARC-3 releases; RL (q58h) resumes ~20:05 CT.

### Transfer to Flash-Next (ARC-3 GH200 block 10-21, `gh200-router-recovery-20261021`; public25 × 3000 s, 10 streams)
Levels, one run per arm (control pool 14–22, mean 18.9):
| arm | levels |
|---|---:|
| gate-mass 50 %, mask only (earlier run) | 9 |
| **REAP 50 %, mask only** | **22** |
| REAP 43.75 %, mask only | 21 |
| REAP 50 % + layer-local trained router rows (teacher-trajectory inputs) | 17 |
| gate-mass 50 % + layer-local trained router rows | 7 |
- REAP selection transfers: it fixes the 50 % collapse on Flash-Next, as the KL ladder here predicted (4× vs gate mass).
- Teacher-trajectory layer-local router training did not help there (matches its weak +3 n.s. here). End-to-end KD (+9
  here) needs backprop through Flash-Next, which ARC-3 reports is broken (fla gradients).
- ARC-3's Colab follow-up: REAP-50 at R=18 without int3 per-token neutral (1.010); REAP-50 + int3 experts + R=20 loses
  per-action quality (int3 × REAP compounding, their reading).
- Next here (q58k): **student-trajectory** layer-local fitting (`--local-mode student_inputs`: the pruned model runs the
  main path, each router is fitted on its own detached input against the unpruned layer output). No gradient through the
  stack, so it is feasible on Flash-Next from captures of the pruned model; if it gets close to end-to-end KD here, it is
  the recovery method to hand to ARC-3.

### Student-trajectory layer-local router fitting (q58g9, 10-21 18:51–20:03 CT; REAP uniform 50 %, same eval)
| router repair | held-out KL | solved | vs base | discordant +/− | p |
|---|---:|---:|---:|---:|---:|
| none (mask only) | 0.0089 | 28.0 % | −2.1 | 42/52 | 0.35 |
| layer-local, teacher inputs, lr 2e-5 / 1e-4 | 0.0079 / 0.0075 | 33.1 / 32.9 % | +3.0 / +2.8 | 63/49, 55/42 | 0.22 |
| layer-local, **student inputs**, lr 2e-5 / 1e-4 | 0.0080 / 0.0077 | 31.0 / 32.7 % | +0.9 / +2.6 | 61/57, 57/45 | 0.78 / 0.28 |
| end-to-end (logit KD + local, backprop) | **0.0059** | **36.8 %** | **+6.6** | 69/38 | 0.004 |
Which trajectory feeds the layer-local fit does not matter; layer-local fitting tops out at about half the end-to-end
gain (not significant vs base). The extra recovery comes from the end-to-end logit signal. For Flash-Next that means
the open question is whether backprop through its stack can be made to work: here fla 0.5.2's Gated-DeltaNet backward
(HF Qwen3.5-MoE path) was fine (sent to ARC-3). RL resumed 20:04 CT from step 4.

### For ARC-3's Flash-Next router KD (10-21 evening)
- Jack approved router KD for ARC-3: desk check, then (if feasible before 11-02) a ~1M-token pilot in an ARC-3 GH200 block.
  Sizing sent (data 5.4M tokens, teacher top-64 cache 1.5 GB, 22 min / 150 steps, ~78 GB peak on the 35B); Flash-Next:
  hidden 2560, 48 layers, 512 experts top-10, ~38 GB of W4 experts after their 37.5 % prune, 62.9M router params.
- `train_router.py --window N` (commit 753ed79f) for their 140k-token prompts: prefix with no grad into a frozen
  hybrid cache (attention KV + DeltaNet conv/recurrent state), grad on the last N tokens only. On transformers 5.17 the
  window hidden states equal the full forward to 5e-5 (fp32); a checkpointed backward through the frozen cache works
  (`_can_checkpoint_with_cache` set, cache updates made non-mutating). Not yet run on the 35B.
- Queued for them: logit-only KD (`q58k`, `--local-weight 0`) — tells whether the per-layer local term (needs all
  experts resident) is needed.
- 10-21 evening: q58g8 (coordinator's recipe check) and q58g9 ran first; RL resumed 20:04 CT — "resumed from step 4
  (optimizer state restored)", step-4 weights synced into vLLM. The exactness probe re-ran at resume against vLLM serving
  the merged LoRA weights: |Δ log-prob| 0.005–0.009 (window) vs 0.026–0.039 (full attention), so the merged-weight export
  is exact too. Step 5: reward 0.29, cap 69 %. Difficulty-adjusted series, steps 1–5: 0.37 / 0.43 / 0.34 / 0.35 / 0.41.
- RL steps 1–10 (lr 1e-5; reward / cap rate / grad norm): 0.32/67 %/0.010, 0.30/67 %/0.010, 0.25/71 %/0.009,
  0.27/69 %/0.011, 0.29/69 %/0.015, 0.32/66 %/0.033, 0.29/68 %/0.035, 0.30/65 %/0.054, 0.32/63 %/0.189,
  **0.36/63 %/0.189**; mean length 13.9k → 13.1k. The resume re-seeds the task RNG, so steps 5–8 repeat the task sets of
  steps 1–4: paired on identical tasks, reward 0.282 → 0.298, cap rate 68.6 → 67.0 %. Difficulty-adjusted mean 0.37
  (steps 1–5) → 0.43 (6–10). Small, right-direction; grad norm rising (watch: 0.16 preceded the 5e-5 collapse). The
  window/full eval at steps 10 and 20 (q58i) decides.

### Router KD stepped the bf16 router weights: most updates were lost (found by ARC-3, 10-21 21:20)
Router weights are ~0.01; at lr 2e-5 an AdamW step is below half a bf16 ulp for |w| ≳ 0.005, so it rounds away when the
parameter itself is bf16. Checked on the trained routers (kept rows vs the original): **only 33 % of entries changed;
92 % of those with |w| < 0.004 changed, 0.0 % of those with |w| ≥ 0.008** (uniform and search masks alike). So every
router-KD result above (36.8 %, 38.5 %, the layer-local and student-trajectory variants) trained only the smallest
third of each router. Fix (commit e4643b69): fp32 master router rows (cast to bf16 in the forward, rounded to bf16 only
when saved for vLLM; `--bf16-routers` restores the old behaviour). Tiny-model check at lr 1e-4: bf16 stepping changed
0.0 % of |w| ≥ 0.05 entries, fp32 masters 24.9 %. Queued: fp32 lr sweep on uniform REAP 50 % (2e-5 / 5e-6 / 5e-5,
q58hz, before the RL eval so ARC-3's 08:00 pilot gets the lr) + best-lr accuracy arm; fp32 rerun on the search mask
(q58jz); the seed-4 repeat now also covers the fp32 model; logit-only KD (q58k) runs with fp32 masters. The RL started
from the bf16-trained search routers (frozen during RL), which is unaffected.

### fp32-master lr sweep (q58hz, 10-22 04:11 CT; uniform REAP 50 %, held-out KL at steps 0/25/…/150)
| lr | 25 | 50 | 75 | 100 | 125 | 150 | best |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5e-6 | .0066 | .0062 | .0060 | .00595 | **.00591** | .00592 | .00591 @125 |
| 2e-5 | .0063 | .0060 | **.00592** | .0061 | .0061 | .0061 | .00592 @75 |
| 5e-5 | .0068 | **.0067** | .0070 | .0071 | .0072 | .0072 | .00670 @50 |
| (bf16-stepped 2e-5) | .0063 | .0060 | .0059 | .0059 | .0059 | .00589 | .00589 @150 |
The floor (~0.0059) does not move with the rounding fix: the router-only repair floor, not the lost updates, limits
it. With fp32 masters 2e-5 reaches the floor fastest and then overshoots; 5e-6 is smooth. Sent to ARC-3; their
~1M-token Flash-Next pilot (10-22 08:00 CT) uses 2e-5 + eval every 10 steps + best-step keep. Accuracy arm for the 5e-6
routers: pending (q58hz).

### RL steps 11–20 (finished 04:03 CT 10-22)
| step | reward | cap | mean len | grad norm (pre-clip) | loss |
|---|---:|---:|---:|---:|---:|
| 11 | 0.31 | 66 % | 13.8k | 0.41 | −0.017 |
| 12 | 0.35 | 62 % | 13.3k | 0.78 | −0.026 |
| 13 | 0.30 | 66 % | 13.9k | 1.69 | −0.036 |
| 14 | 0.37 | 59 % | 12.9k | 3.31 | −0.065 |
| 15 | 0.34 | 61 % | 12.9k | 5.24 | −0.116 |
| 16 | 0.35 | 57 % | 13.4k | 6.14 | −0.196 |
| 17 | 0.48 | 46 % | 11.8k | 6.85 | −0.260 |
| 18 | 0.32 | 60 % | 13.7k | 5.78 | −0.313 |
| 19 | 0.38 | 58 % | 12.6k | 7.59 | −0.493 |
| 20 | 0.41 | 55 % | 12.6k | 7.31 | −0.576 |
Training reward up (steps 1–10 mean 0.30 / 67 % capped → steps 11–20 mean 0.36 / 59 %), traces shorter; but the
pre-clip gradient norm grew ~exponentially (0.01 → 7; clipped at 1.0) with the loss magnitude, i.e. the LoRA update is
accelerating — a common precursor of collapse — and the 216 RL tasks repeat 2–3× over the 20 steps (resume re-seeds the
task order), so part of the late reward is memorisation. The held-out eval (q58i: window / full, steps 10 and 20 vs the
pre-RL model) decides.

### RL eval (q58i, 10-22 05:51–08:00 CT; bf16 serving, 468 evalcand tasks, seed 3; cut by ARC-3's 08:00 claim)
| arm | attention | solved | vs pre-RL window | discordant +/− | p | cap hits | mean tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| pre-RL: search 50 % + router KD | W2048 | 17.9 % | — | — | — | 79.3 % | 15.1k |
| **after 20 RL steps** | W2048 | **25.4 %** | **+7.5** | 71/36 | 0.0009 | 68.4 % | 14.2k |
| after 20 RL steps | full | **40.4 %** | +22.4 | 117/12 | 8e-23 | 41.2 % | 12.9k |
References (FP8 serving, J5): unpruned base full 30.1 % / W2048 23.5 %; pre-RL model full 38.5 %; rl20_full vs base
+10.3 (77/29, p 4e-6). Readings:
- The window costs the pruned + router-KD model much more than the base (38.5 → 17.9 vs 30.1 → 23.5).
- 20 RL steps under W2048 recover ~1/3 of that gap and land above the unpruned base under the same window, at ~3.4×
  less attention KV per attempt. The training reward was still rising at step 20 (but see the grad-norm warning).
- Window RL also made full-attention decoding shorter and more decisive (41 % cap-outs vs 50–53 % pre-RL) without
  hurting accuracy (40.4 vs 38.5 %, different serving precision; the bf16 pre-RL full-attention arm is still to run).
- Not yet run (cut by the claim, requeued): rl10_window, kd_full_check (bf16 pre-RL full attention).
- fp32-master router KD (lr 5e-6) accuracy: 37.4 % vs 36.8 % bf16-stepped (same mask) — no difference, as the KL floor said.

### ARC-3 Flash-Next router-KD pilot (10-22 08:00–15:40 CT, their GH200 block)
- fla 0.5.2 failed their gradient gate: router-gradient cosine vs an exact segmented-torch reference worst global 0.82,
  worst per-layer 0.31 (thresholds 0.99 / 0.95), so the pilot trained on the exact torch DeltaNet. Our training also
  used fla (transformers 5.17 binds `torch_chunk_gated_delta_rule` to fla when importable) → own parity check
  (`fla_parity.py`, q58h5) and torch-path router KD (q58g6, `ARC_GDN_TORCH=1`) queued 10-22 evening; the RL continuation
  switches to the torch path if parity fails.
- Pilot: Intel W4 experts, non-uniform gate-mass 37.5 % mask, fp32 router masters, lr 2e-5: held-out KL vs the
  unpruned W4 teacher 0.0529 → 0.0511 (step 10) → 0.0502 (step 19), −5 %, still falling; only 19 steps (W4 expert path
  40–56 grad tok/s, per-expert eager loop).
- Their mask KL ladder: unpruned+int3 0.078; non-uniform gate-mass 37.5 % 0.052 (W4) / 0.094 (int3); uniform REAP
  37.5 % 0.084 / 0.112; REAP 43.75 % 0.100 / 0.124; REAP 50 % 0.128. Non-uniform gate-mass beats uniform REAP at 37.5 %
  — but that mixes criterion with allocation; the untested cell is REAP ranking with their per-layer counts (here REAP +
  searched counts was the best one-shot mask).

### fla vs exact torch DeltaNet backward for router KD (q58g6, 10-22 16:00–18:35 CT)
Same run as the fla fp32 lr 2e-5 sweep arm, but with `ARC_GDN_TORCH=1` (transformers' fp32 torch reference instead of
fla 0.5.2's kernel). Held-out KL at steps 25/50/75/100/125: fla 0.00625 / 0.00598 / 0.00592 / 0.00606 / 0.00609; torch
0.00629 / 0.00606 / 0.00595 / 0.00602 / 0.00611. **Identical trajectories within noise: on Qwen3.6 fla's backward does
not limit router KD, and the ~0.0059 floor is the router-only repair limit.** The torch path is ~7× slower (59 vs 8.8
s/step). The RL continuation therefore stays on fla (the auto-switch to torch was removed). Per-layer gradient parity
numbers (q58h5) follow.
Queue reordered 10-22 18:30 (the torch job ran 1.5 h over): q58h5 parity → q58i RL-eval leftovers → q58k logit-only KD
(ARC-3 needs it before 10-23 08:00) → q58l RL continuation to **36** steps (~8.3 h) → q58m eval (steps 30, 36) → q58n
seed-4 repeat → q59.

### RL eval complete (10-22 19:53) — correction: the window gap did not close
All arms bf16 serving, paired on 468 evalcand tasks (seed 3):
| arm | W2048 | full attention |
|---|---:|---:|
| pre-RL (search 50 % + router KD) | 17.9 % | **32.9 %** (kd_full_check) |
| after 10 RL steps | 19.0 % (+1.1, n.s.) | — |
| after 20 RL steps | 25.4 % (+7.5, 71/36, p 0.0009) | 40.4 % (+7.5, 63/28, p 0.0003) |
Earlier sections compared the windowed RL model with the FP8-served pre-RL full-attention score (38.5 %) and called it
"a third of the gap recovered". With the matching bf16 baseline the gain is the same in both modes and the window gap
is unchanged (15.0 → 15.0 points). Reading: 20 RL steps made the model better in general (shorter, fewer cap-outs: full
attention 62.6 → 41.2 %), not specifically robust to the window. Also note the serving-precision gap for the same
pruned + KD model: 38.5 % FP8 vs 32.9 % bf16 (single samples; part noise). Compare like with like.
**Next (queued):** full-attention RL control (q58l): same start, tasks, lr, 20 steps, rollouts/training with full
attention; eval under W2048 and full (q58m). If its windowed accuracy matches 25.4 %, training under the window adds
nothing and ordinary RL (or none) can be paired with the window at deploy time; if lower, window training matters.
The window continuation to 36 steps is parked.

### fla vs torch gradient parity (q58h5, 10-22 18:40)
Router-weight gradients, same masked model + KD loss, 3 calib traces × 8k tokens: forward KD loss 0.142936 (fla) vs
0.142970 (torch); global cosine 0.943, worst layer 0.646 (layer 2), then layers 5/0/9/3/10/4/20 at 0.80–0.90 (early layers
worst); norm ratio 0.86–1.08; FLA_FLASH_QLA=0 identical. Off, but much less than ARC-3's Flash-Next (0.31), and
router KD on the exact path matched the fla trajectory (above).

## Stopped (10-22 ~20:30 CT)
The user stopped the PoC on learning that every result is on small synthetic forge puzzles (in-domain calibration and
eval) and none on ARC-AGI-2: GPU time goes to work that can score. Parked jobs (gh200_queue/parked/): ARC-2 eval of
the PoC models, full-attention RL control, seed-4 repeat. What carries over to the competition: REAP ranking (4× lower
KL than routing mass; fixed Flash-Next's 50 % collapse in ARC-3's harness), searched per-layer budgets, end-to-end
router KD > layer-local, `train_router.py --window` for long prompts, the fla-backward parity check.
- Last job, q58k logit-only router KD (uniform REAP 50 %, fp32, lr 2e-5): held-out KL 0.00613 / 0.00564 / 0.00548 /
  0.00539 / 0.00533 / 0.00530 (steps 25–150, still falling) vs logit+MSE best 0.00592 @75; accuracy 35.0 % vs 37.4 %
  (n.s.). The MSE term is optional; sent to ARC-3.
