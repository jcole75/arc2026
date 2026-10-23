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
