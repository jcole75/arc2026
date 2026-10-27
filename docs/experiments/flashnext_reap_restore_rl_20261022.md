# Flash-Next (served Albucino W4A16 hybrid): REAP re-rank → restore → RL (from 2026-10-22)

Jack (via Lattice, 10-22 evening): "if we can REAP re-rank the Flash-Next, then restore, then RL it" — the moeprune
recipe (docs/experiments/moeprune_memhole_poc_20261020.md) on the real competition model, measured on ARC-2.

## Ground rules
- Served model: albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE rev c6af9fee (auto-round W4A16, auto_gptq packing, sym g128),
  dense INT8 (requant_dense.py), lm_head unquantized. REAP stats and router KD must use these expert weights (not Intel's).
- Calibration: ARC-2 TRAINING tasks only. Accuracy: fnx_acc 30-output eval panel (reference keep384_jack 16/16/18 of 30
  with FP8 KV at 20 lanes; replicate spread ±4–5) — valid until RL, which trains on mid-range eval tasks; after RL,
  evaluation uses the first 15 holdout30 tasks (held out from the RL set, data/rl/arc2_rl_midrange_20261022.json).
- Budget: arc2-jobs boxes (daily cap $100); GH200 from ARC-3 when needed (Lattice arranges).

## Step 1 — REAP re-rank
- `fnx/plugins/arc2_fnx_plugins/reap_capture.py` (env ARC2_FNX_REAP_CAPTURE): per forward, every 16th real token's MoE
  input, MoE output (routed + shared), top-10 ids and renormalised weights, same rows in all 48 layers, ≤ 60k rows per
  layer; eager mode. Stub test `fnx/plugins/tests/test_stub_reap_capture.py`.
- `arc2vllm/reap_score.py`: dequantises each layer's 512 experts from the checkpoint, recomputes every routed expert
  output, accumulates count / mass / REAP / EAN / peak; validates Σ w·E(x) + shared against the server's captured
  output (CPU test with a packed fake checkpoint: REAP sums match a direct computation to 3e-4, reconstruction 0.3 %).
- `arc2vllm/make_reap_masks.py`: REAP ranking (shrunk toward 0 for rare experts), super-expert guard, uniform and
  equal-tau per-layer counts at keep-384 / keep-320; report vs keep384_jack.
- Job `flashnext_vllm/jobs/fnx_reap` (copy of fnx_acc): unpruned hybrid TP1 on one RTX PRO 6000, FP8 KV, 16 lanes,
  200 random ARC-2 training tasks (215 outputs, ≤ 12k-char prompts), 32k cap, 90-min capture window, then scoring.
  Run fnxreap-001 submitted 10-22 20:56 CT (rtx6000x1 Spot, $1.20/h).

## Step 2 — restore (router KD): plan (10-22 21:30 CT)
- ARC-3's loop copied read-only to `flashnext_vllm/router_kd/` (from jcole75/arc3-agent-research fdce97c,
  scripts/router_kd/; runbook research/router_kd_pilot_runbook.md there). Bulk W4 experts (243k grad tok/s on the
  GH200), exact segmented-torch DeltaNet (fla failed their parity gate on Flash-Next), prefix-no-grad + window KD,
  held-KL eval, router-override export.
- Albucino fits it with little change: only the routed experts are quantized (all other tensors bf16, same names as
  Intel), the expert tensor names equal their EXPERT_NAME, and the auto_gptq convention (qweight [K/8, N], stored zero 7)
  is what their dequant expects. Patch needed: read experts from the checkpoint itself (ExpertCache(source=DenseSource))
  instead of their per-layer cache; check that their n-gram (PLE) loader handles Albucino's FP8 PLE tables.
- Data: convert the fnxreap-001 client traces (unpruned model on ARC-2 training tasks) into their examples.jsonl; build
  the teacher cache with the unpruned Albucino model on the GH200 (after ARC-3's block, 10-23 22:00 CT).

## 10-22 22:00 CT — REAP is not a given on Flash-Next
ARC-3 measured REAP ranking at their per-layer counts (reapnu375) vs gate-mass at the same counts (base375) on Flash-Next:
held KL 0.0771 vs 0.0525 (plain W4, 400k held tokens) — the criterion, not the allocation, is worse there, opposite to
Qwen3.6 (yet REAP-50 fixed the 50 % collapse in their game harness, 22 vs 9 levels). So the mask builder now emits three
criteria from the same ARC-2 training capture — `mass` (keep384_jack's criterion), `reap` (REAP mean), `reapsum`
(REAP × frequency) — at uniform and equal-tau counts, keep-384 / keep-320. Selection: forward-only held-KL ladder on the
GH200 (ARC-3's mask_ladder, ~minutes per mask) after their block, then panel runs for the 1–2 best only.

## 10-22 21:45 CT — router_kd adapted to Albucino; ladder moves to a box (GH200 is ARC-3's until 10-23 21:40)
- Son (#arc-2, 21:12): "tested REAP vs non REAP and found non REAP better" (no setup yet; Lattice asked for variant,
  mask size, panel, replicates). Consistent with ARC-3's KL result; the ladder ranks mass vs REAP vs REAP-sum anyway.
- Albucino's PLE n-gram tables are FP8 E4M3 (128 shards × [2.5M, 160] per PLE layer) with one bf16 `weight_scale`
  per table; dequant = fp8 × scale (checked against the Red Hat checkpoint's BF16 table, 2000 rows: rel err 2.7 %,
  q/s and q alone are off by 10^3+). router_kd changes (f073775b + this note): checkpoint.py reads F8_E4M3 (and writes
  it), ShardedEmbedding gathers FP8 rows as bytes (no CPU fp8 index) and scales, `--experts dense` reads the routed
  experts from the checkpoint itself, `kept_from_mask` reads arc2-keep-v1 masks, data.Encoder passes pre-tokenized
  examples through (ARC-3's session-log tooling is not needed), `arc2_examples.py` turns direct_arm traces into
  examples (served template render + the model's own reply as targets; split by task, 15 % held).
- CPU check `router_kd/test_albucino_tiny.py`: tiny checkpoint in Albucino's layout vs the ARC-3 layout with the
  dequantised table (logits must match), then teacher_session (teacher cache + ladder, arc2-keep-v1 masks) end to end.
- Job `flashnext_vllm/jobs/fnx_ladder` (box, rtx6000x1): ARC-3's image recipe (vllm 0.30 torch + transformers 5.18 +
  fla 0.5.2), Albucino download, teacher_session with `--modes w4 --int3-layers ""` (ARC-2 serves no int3 layers),
  base arm = keep384_jack (tagged base375 for the paired diffs), held = 15 % of the fnxreap-001 tasks.

## 10-22 23:51 CT — held-KL ladder (fnxladder-002, rtx6000x1, 25 min, $0.64)
Held: 14 sequences / 126k target tokens from 13 ARC-2 training tasks (none in the KD train split); teacher = unpruned
Albucino W4A16 (all 512 experts, FP8 PLE); plain W4, no int3. Paired = sequence bootstrap vs keep384_jack ("base375").
fnxladder-001 died at load (EMFILE: one fd per memmapped tensor) -> one shared mmap per file.

| mask | held KL | top-1 agree | paired vs jack (95 % CI) |
|---|---|---|---|
| unpruned | 0 (sanity) | 1 | |
| keep384_reapsum_tau | **0.00258** | 0.9806 | −0.00073 [−0.00084, −0.00064] |
| keep384_reapsum_uniform | 0.00274 | 0.9795 | −0.00057 [−0.00069, −0.00045] |
| keep384_mass_tau | 0.00285 | 0.9796 | −0.00046 [−0.00054, −0.00038] |
| keep384_reap_tau | 0.00298 | 0.9779 | −0.00033 [−0.00061, −0.00015] |
| keep384_mass_uniform | 0.00312 | 0.9782 | −0.00019 [−0.00033, +0.00003] |
| **keep384_jack** (served) | 0.00331 | 0.9776 | — |
| keep384_reap_uniform | 0.00333 | 0.9763 | +0.00002 [−0.00031, +0.00017] |
| keep320_reapsum_tau | **0.00450** | 0.9753 | +0.00119 [+0.00090, +0.00144] |
| keep320_reapsum_uniform | 0.00458 | 0.9739 | +0.00127 |
| keep320_reap_tau | 0.00503 | 0.9715 | +0.00172 |
| keep320_reap_uniform | 0.00523 | 0.9702 | +0.00192 |
| keep320_mass_uniform | 0.00535 | 0.9725 | +0.00204 |
| keep320_mass_tau | 0.00547 | 0.9736 | +0.00216 |

Reading: REAP × frequency beats routing mass at both sizes (−10 % KL at 384, −18 % at 320), equal-tau beats uniform at
384; REAP-mean is between. Caveat: the held tasks come from the same ARC-2 training capture the masks were built from
(different tasks, same distribution), while keep384_jack came from another capture; the eval panel decides. All KLs are
small (top-1 ≥ 97 %); a 30-output panel cannot resolve 384-vs-384 differences, so the panels target the question that
matters: keep384_reapsum_tau and keep320_reapsum_tau (speed) vs the jack references (16/16/18).
Panels fnxreapacc-001..004 submitted 23:59 (fnxacc-030's config: rtx6000x1 TP1, 16 lanes, INT8 dense, FP8 KV, seeds
20261022/20261021, uneven via ARC2_FNX_PER_LAYER_EXPERTS). The train teacher cache (904k targets, 513 MB) came back too.

## 10-23 00:04 CT — router KD on keep320_reapsum_tau (fnxkd-001)
train.py logit KD, fp32 master routers, lr 2e-5, 2 epochs / 100 min, held KL every 10 steps; exports
pruned-routers.safetensors under the served names (arc2-routers-v1). Serving: fnx_acc FNX_ACC_ROUTERS=<file> swaps it in
after prune (fnx_dp2.apply_routers checks names/shapes/dtypes; model dirs tagged by the file's sha).

## 10-23 01:25 CT — first panels: lower held KL did NOT transfer at keep-384
30-output eval panel, fnxacc-030 config (rtx6000x1 TP1, 16 lanes, INT8 dense, FP8 KV, 64k cap); masks confirmed by the
served model dir names (lanes_keep{K}_keep{K}_reapsum_tau_q48). ~$1 per panel (all 30 outputs in 36-41 min).

| config | seed | solved | length cap-outs | 2nd-half gen tok/s |
|---|---|---|---|---|
| keep384_jack fnxacc-028 (L4 TP4, 20 lanes) | 21 | 16 | 8 | — |
| keep384_jack fnxacc-029 (L4 TP4, 20 lanes) | 22 | 18 | 7 | 276 |
| keep384_jack fnxacc-030 (RTX TP1, 16 lanes) | 22 | 16 | 7 | 607 |
| keep384_reapsum_tau fnxreapacc-001 | 22 | **12** | 12 | 457 |
| keep384_reapsum_tau fnxreapacc-002 | 21 | **13** | 10 | 517 |
| keep320_reapsum_tau fnxreapacc-003 | 22 | **17** | 8 | 549 |

Per output: keep384_reapsum_tau solves 75 % of the 14 outputs jack solves 3/3 (misses b0039139 and 16de56c4 in both
runs) and caps out more; keep320_reapsum_tau solves 13 of those 14 plus two outputs jack never solves (97d7923e,
78332cb0). The −22 % held KL of keep384_reapsum_tau was measured on short (≈2k-token) replies to easy training tasks; it
did not predict long eval reasoning. keep384_reapsum_tau is not adopted; keep320_reapsum_tau awaits its replicate
(fnxreapacc-004, seed 21). fnxkd-001 died at its first --save-every (export key; fixed); fnxkd-002 queued 01:20.

## 10-23 04:45 CT — panels complete; keep320_reapsum_tau ≥ keep340_tau with an 11.5 % larger KV pool
30-output panel, fnxacc-030 config (rtx6000x1 TP1, 16 lanes, INT8 dense, FP8 KV, 64k cap), ~$1 each:

| mask | readings (seed 22 / 21 / 23) | median | mean | cap-outs |
|---|---|---|---|---|
| keep384_jack (fnxacc-028/029/030; 028/029 on L4) | 16 / 18 / 16 | 16 | 16.7 | 7–8 |
| keep320_reapsum_tau (fnxreapacc-003/004/005) | 17 / 14 / 15 | **15** | 15.3 | 8–9 |
| keep340_tau, v6's mask (fnxreapacc-006/007) | 13 / 14 / — | 13.5 | 13.5 | 8–9 |
| keep384_reapsum_tau (fnxreapacc-001/002) | 12 / 13 / — | 12.5 | 12.5 | 10–12 |

Per-output expected-solved difference (output bootstrap): keep320_reapsum_tau − keep340_tau = +1.8 [−2.0, +5.7];
keep320_reapsum_tau − keep384_jack = −1.3 [−3.7, +1.3]. So on accuracy keep-320 REAP×freq is at least as good as v6's
keep-340 mass mask and close to jack-384, at 60 fewer experts per layer than 384.
L4x4 v6-shape servers (fnx_acc_k340 int8 arm, DP2×TP2+EP4, INT4 KV, max-num-seqs 24/engine, 98k): KV pool per engine
1,240,755 tokens (keep320_reapsum_tau) vs 1,113,226 (keep340_tau): **+11.5 %**; weights 13.85 vs 14.4 GiB per GPU.
fnxspeed320-001: 504 gen tok/s over the run, ~265 tok/s per engine at 15 running (the holdout30 panel has 30 tasks and
the client chains tests, so only 30 lanes ran — not 48). fnxspeed340-001 crashed 100 s into the client (CUDA illegal
memory access → NCCL error, all 50 requests failed); rerun fnxspeed340-002 submitted 04:40.
Router KD on keep320_reapsum_tau (fnxkd-002, 93 steps / 2 epochs of 904k targets, $1.76): held KL 0.004545 → 0.004363
(−4 %, all 48 layers changed); routers in /media/jcole75/8T/arc2026-runs/fnxkd-002 (to download). Not panelled: the
keep-384 lesson says held KL on training replies does not predict eval accuracy, and −4 % is well inside panel noise.

## 10-23 06:25 CT — keep340_tau speed rerun crashed the same way; line on hold
fnxspeed340-002 ($1.10) repeated fnxspeed340-001 exactly: server ready, then ~100 s into the client a CUDA illegal
memory access -> NCCL "unhandled cuda error", all 50 requests failed. Same job/bundle/env as fnxspeed320-001, which ran
65 min clean with keep320_reapsum_tau: per engine 253 tok/s mean at 14.6 running, KV peak 80-84 % of 1.24M tokens.
Both masks have per-layer counts divisible by 4 (keep340_tau 236-408, keep320_reapsum_tau 212-400). Cause not isolated
(the job is fnx_acc_k340 at 24 seqs/engine with the BF16 indexer, not necessarily byte-identical to v6). Per Lattice: no
more spend on this line until Son decides; his next ask would be a 48-lane eval120 speed pair.

## 10-23 — ARC-3 replicates the criterion ordering on their Flash-Next
At their base375 per-layer counts (plain W4, 12 held sequences): REAP-sum 0.0498 < gate-mass 0.0525 (paired −5.1 %, CI
excludes 0, 10/12 sequences) < REAP-mean 0.077. REAP-sum vs gate-mass Jaccard 0.90. Their KD on the REAP-sum mask
(3 epochs) is running; their earlier gate-mass KD: 0.0529 → 0.0491 (−7.1 %, data-limited).

## 10-23 08:45 CT — REAP-256 panel (Jack's ask via Lattice, before Son's next submission)
keep256_reapsum_tau from the fnxreap-001 capture (equal-tau, EP4-aligned 152–344 per layer, 93.8 % routing mass kept,
min layer 92.4 %), fnxacc-030 config, $1.84 for both:

| mask | seed 22 | seed 21 | (seed 23) | mean | cap-outs | 2nd-half tok/s (RTX TP1) |
|---|---|---|---|---|---|---|
| keep256_reapsum_tau (fnxreapacc-008/009) | 14 | 12 | — | 13.0 | 10 / 9 | 492 / 499 |
| keep340_tau (v6) | 13 | 14 | — | 13.5 | 8 / 9 | 478 / 528 |
| keep320_reapsum_tau | 17 | 14 | 15 | 15.3 | 8 / 9 / 8 | 549 / 485 / 482 |
| keep384_jack | 16 | 16 / 18 (L4) | — | 16.7 | 7–8 | 607 |

Per-output expected-solved differences (output bootstrap 95 %): 256 − 340 = −0.5 [−4.0, +3.0]; 256 − 320 = −2.3
[−6.2, +1.0]; 256 − jack384 = −3.7 [−6.5, −1.3]. On the 14 outputs jack solves 3/3: 256 solves 89 %, 320 86 %, 340 75 %;
256 loses on the middle outputs. Reading: keep-256 REAP-sum ≈ v6's keep-340 on accuracy at 84 fewer experts per layer;
keep-320 stays the accuracy pick. Single-GPU tok/s barely moves with expert count (decode reads top-10 either way); the
L4 gain is KV memory. Estimate only (linear from 320 vs 340: 0.55 GiB/GPU and +127k KV tokens per engine per 20
experts/layer): keep-256 ≈ 2.3 GiB/GPU less weight and ≈ 1.6M KV tokens per engine (+45 % vs keep340_tau) — not measured.

## 10-23 — ARC-3 play test: REAP-sum's KL gain does not transfer at ~320 kept either; scope of our claim
ARC-3 (their Flash-Next, 37.5 % prune, avg 320 kept, 256–400 per layer): held KL gate-mass 0.0525, +KD 0.0491,
REAP-sum 0.0496, REAP-sum + KD 0.0473 (mask and KD stack on KL). Play (25 games × 4 passes, 9000 s): REAP-sum mask 190
levels vs gate-mass 209 / 191 — no gain; gate-mass + KD neutral at mid-run.
Scope correction for our own result: we never panelled a mass-ranked keep-320 mask, so "keep320_reapsum_tau ≥ keep340_tau"
(+1.8 [−2.0, +5.7], different counts) does NOT show REAP-sum beats mass at equal counts. What the panels support: on
ARC-2 eval, 320 REAP-sum experts per layer (uneven) are at least as accurate as v6's 340 mass experts, so 20 experts per
layer (≈ 11.5 % KV pool on L4) come free; held-KL rankings between criteria did not predict eval in either project.
ARC-3 follow-up: gate-mass + KD override (held KL −7.1 %) played 194 levels vs 209 / 191 without (levels per action
0.99 / 1.06 of the controls) — neutral; ARC-3 parked router KD. Our keep-320 KD routers (−4 % held KL) stay unpanelled;
router KD is not pursued further here either.

## 10-25 20:20 CT — deep-prune held-KL ladder (Jack's ask; fnxladder-003, rtx6000x1, forward only, $0.28)
REAP-sum masks from the fnxreap-001 capture (equal-tau, EP4, 38 super experts protected, per-layer floor 32;
flashnext_vllm/masks/reap_arc2_deep/), same 14 held sequences and teacher cache as fnxladder-002 (sanity −4e−8):

| mask | routing mass kept (mean / min layer) | held KL | × jack-384 | × keep256 | top-1 |
|---|---|---|---|---|---|
| keep384_jack | — | 0.00331 | 1.00 | 0.39 | 0.977 |
| keep320_reapsum_tau (fnxladder-002) | 97.3 % / 96.4 % | 0.00450 | 1.36 | 0.53 | 0.975 |
| keep256_reapsum_tau (served) | 93.8 % / 92.4 % | 0.00844 | 2.55 | 1.00 | 0.967 |
| keep192_reapsum_tau | 87.7 % / 85.2 % | 0.0343 | 10.4 | 4.1 | 0.934 |
| keep128_reapsum_tau | 77.4 % / 69.4 % | 0.0781 | 23.6 | 9.3 | 0.900 |
| keep96_reapsum_tau | 69.7 % / 57.0 % | 0.127 | 38.2 | 15.0 | 0.871 |
| keep64_reapsum_tau | 59.2 % / 41.9 % | 0.276 | 83.4 | 32.7 | 0.814 |

Knee between 256 and 192 (4× the KL for a 25 % cut); nothing below 256 is within 2–3× of keep256. keep64 is the floor
panel per the coordinator. (Held KL on training replies is a coarse filter; panels decide.)
- 10-26 fnxladder-004 ($0.24): keep215_reapsum_tau held KL **0.0159** (top-1 0.954) = 1.9× keep256 (0.00844), vs keep192
  0.0343 (4.1×). keep192's timed full-172 run was 56/172 vs keep256's 70/72 (premature wrong / no-grid commits).

## 10-26 — dots3-note-prev prune knee (GH200; bias-ranked uniform masks, int4 experts, FP8-block dense)
Pipeline: prune_experts (DeepSeek path) → convert_fp8_moe_to_wna16 --bits 4 (compressed-tensors, loads in vLLM 0.30) →
serve TP1 (offload only where needed). Quality: 10 ARC-2 training traces sampled by keep96 (122k tokens), FP8 teacher
(offload) log-probs; d_nll = mean(logp_T − logp_S) on those fixed tokens (not KL: keep96 sampled them and masks are nested).
| keep K | top-1 agree | d_nll [95 % CI] |
|---|---|---|
| 192 | 0.933 | −0.010 [−0.026, +0.008] |
| 160 | 0.893 | −0.016 [−0.034, +0.005] |
| 128 | 0.896 | −0.019 [−0.047, +0.013] |
| 96 | 0.873 (own text) | — |
| 64 | 0.834 | +0.045 [+0.005, +0.097] |
Knee between 96 and 64. keep96 int4 serving (GH200): 60.5 GiB weights, BF16 KV only (FP8 refused by the sparse MLA
backend), 412k-token pool (~48.6 KB/token incl. MLA rows padded to SWA width), decode 600–645 tok/s at 11–12 running ×
40k context; util 0.92 OOMed on a 6.8 GB prefill activation (0.85 + 4096 batched tokens fine). Blocker for L4: the DSA
layers' sparse MLA backend is Hopper-only (FA3); dense Triton fallback scoped at 0.5–1 day.

### 10-26 dots3 REAP capture + REAP vs bias rungs (GH200)
Capture (q78, fast route): keep192 int4 generated 22 ARC-2 training traces (278k completion tokens, 55 GB offload); the
unpruned FP8 server (offload 215, --enforce-eager, capture plugin) prefilled them (343k tokens, 2.0k tok/s) → 40,118 rows /
layer; reap_score reconstruction rel err 2.7–5.6 % (FP8 activation quantization). (The first attempt captured nothing: the
c54a3c56 bundle sync had dropped ARC2_FNX_REAP_CAPTURE from register(); restored + guard test.) Masks (uniform, all 45 MoE
layers) in /home/ubuntu/runs/dots3_reap/masks/ incl. GGUF {layer: ids} copies; routing mass kept keep96 reapsum 87.6 %
(min 69.7), mass 88.9 %, REAP-mean 47.4 %.
Rungs on the keep192 traces vs FP8 teacher (int4 experts), d_nll [95 % CI] / top-1:
| K | REAP×freq | bias (lowest router bias) |
|---|---|---|
| 160 | −0.002 [−0.003, −0.001] / 0.980 | +0.009 [+0.003, +0.014] / 0.912 |
| 128 | +0.002 [+0.0005, +0.003] / 0.974 | +0.147 [+0.129, +0.165] / 0.869 |
| 96 | +0.013 [+0.009, +0.018] / 0.961 | +0.336 [+0.303, +0.372] / 0.823 |
REAP keep96 is closer to the teacher than bias keep160; the earlier bias ladder (keep96-sampled text, nested masks)
understated bias damage. Panel q80: dots3 keep96 REAP int4 on panel_v60 started 13:54.
**dots3 CLOSED for the Kaggle entry (coordinator, 10-26 ~15:30 CT).** q80 panel_v60 at 57/60, scored vs the three FN
keep256 controls on the same outputs (64k cap): dots3 REAP96 int4 12 correct / 2 incorrect / 1 no-grid / 42 capped,
58.8k tokens per output; FN 13–16 correct → dots3 = 0.77× FN correct per token (gate 2.5×). 4×L4 llama.cpp IQ2 (patched)
decodes 49 tok/s aggregate at 24 slots; the RTX sm120 path is numerically broken beyond ~2k tokens (0/58). Kept: the
precision property (12 of 14 committed answers correct) and the tooling (DeepSeek-style prune / FP8→int4 compressed-tensors
converter / REAP capture + scoring / uniform + GGUF masks) for any GH200-only use.
q80 final (60/60, 16:54 CT): 12 correct, 15 stop / 45 length-capped, 1 no-grid stop, 3.55M completion tokens (59.1k per
output). Same 12 as at 57/60 → 12 of 14 committed answers correct. GH200 released 16:54 CT.
**keep115 reapsum (Jack 10-26 17:45 "try reap 115 to get closer to the knee").** Uniform keep115 mask: kept routing mass 0.916
mean / 0.767 min (tau variant 0.924 / 0.905). Built CPU-only by q82 (prune 1 min + convert_fp8_moe_to_wna16 --device cpu 426 s,
expert rel err 0.102) → /home/ubuntu/models/dots3-keep115-reapsum-int4 (84 GB). KL rung pending: q79 RUNGS="reapsum:115" on the
GH200 (not RTX: the traces exceed sm120's ~2k working length); compare with reapsum_96 d_nll +0.013 / top-1 0.961.
keep115 KL rung (GH200 18:11–18:21 CT, same 21 keep192-sampled traces, 262k tokens, FP8 teacher):

| uniform reapsum K | d_nll (95% CI) | top-1 agree |
|---|---|---|
| 160 | −0.0020 (−0.0027, −0.0014) | 0.979 |
| 128 | +0.0018 (+0.0005, +0.0033) | 0.974 |
| **115** | **+0.0046 (+0.0027, +0.0069)** | 0.970 |
| 96 | +0.0128 (+0.0087, +0.0175) | 0.961 |

Knee is between 115 and 96: the cost per removed expert doubles below 115 (+0.00022/expert 128→115 vs +0.00043/expert
115→96), and 115's CI clears 96's. 115 passes the coordinator's ≤ +0.008 gate → q83 runs panel_v60 on keep115 after ARC-3's
08:00 release 10-27 (runs/dots3_panel_keep115).
REAP50-class builds (coordinator 10-26 19:2x, CPU, q82 K=64/48): keep64 uniform reapsum kept mass 0.777 mean / 0.562 min,
int4 58 GB (convert 582 s); keep48 0.700 / 0.474, 50 GB (203 s); expert rel err 0.102 both. Size slope 84→58 GB over 51
experts ≈ 0.51 GB per kept expert per layer-set, so ≈ 25 GB is non-expert (dense, attention, MTP, embeddings). KL rungs queued:
q85 (tmux arc2-dots3-kl6448wait) after the keep115 panel chain, not before 08:00 10-27.
**DeepSeek V4 Flash 0731 50 % prune staged (Jack 10-26 evening).** vLLM 0.30 serves deepseek_v4 natively on sm90 (FlashMLA sparse,
Mxfp4MoEMethod, built-in DSv4 tokenizer/renderer + reasoning parser; xhigh → DSv4 "high"). Picked Nickyang RAZOR E128of256 (128 in
every MoE layer incl. MTP and the 3 hash layers; native MXFP4 experts + FP8 rest, 88.1 GB; 128 is a fused sqrtsoftplus router
size, 132/160 are not). Downloaded to /home/ubuntu/models/dsv4-flash-0731-razor-k128; panel script q87 staged, not launched.
keep115 panel partial (coordinator, 10-26 ~21:00): 6/33 correct vs keep96 9/33 on the same outputs, both ~70 % capped. The better
held KL (+0.0046 vs +0.0128) did not show up in play: same lesson as FN; under the 64k cap the token budget decides.
keep64 / keep48 KL rungs (GH200 20:46–21:07 CT 10-26, same 21 traces / 262k tokens): reapsum_64 d_nll +0.104 (+0.081, +0.130),
top-1 0.920; reapsum_48 +0.254 (+0.204, +0.305), 0.871. keep64 is 8× keep96's +0.013 (gate was ≤ 2×, +0.026) → REAP50-class
dots3 closed by measurement; the cliff is below 96 (ladder 160 −0.002, 128 +0.002, 115 +0.005, 96 +0.013, 64 +0.104, 48 +0.254;
for scale the bias-ranked keep96 was +0.336).
