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
