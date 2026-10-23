# FN MoE repair loop (2026-10-22) — hand-over

Son's plan: prune 20% per round, retrain, repeat: 512 -> 408 -> 328 -> 256 experts/layer. Retrain = router rows +
shared expert (+ its gate) per MoE layer, layer-local distillation against the unpruned 512-expert layer (experts stay
INT4, so no serving-format change). In-box check per round: held-out NLL / top-1 agreement vs the teacher on its own
training-task text (a pipeline diagnostic). Scoring a repaired model follows Son's 22-Oct protocol: eval120 (172
outputs), Jack's client, concurrency = lanes + 1, 90-min cut, steady-state tok/s + solved per hour vs a same-day
keep-340 control. No targets30.

All uncommitted, branch `fnx` in D:\codex-work\arc2-vllm-fnx (shared with the lever session; no branch switch):
- `fnx/plugins/arc2_fnx_plugins/moe_capture.py` (ARC2_FNX_MOE_CAPTURE=<dir>), registered in the plugin `__init__.py`
  (one new `if` block; inert unless the env var is set).
- `arc2vllm/repair_moe.py` (trainer), `arc2vllm/patch_tensors.py` (in-place patch, copy-on-write for symlinked shards).
- `jobs/fnx_repair/` (fnx_repair.py driver, repair_client.py gen/nll/compare, make_bundle.py, run.sh).
- `masks/repair/keep408_tau.json` (equal-tau from routing_arc2_capture_1019.json; 99.4% of top-10 mass kept).
- Tests (CPU, `D:\codex-work\_bigmoe_scratch\venv\Scripts\python.exe`): tests/test_repair_moe.py,
  tests/test_moe_capture.py, tests/test_repair_client.py — all pass.

Round 1: `arc2fnx-repair-r1-1022` on rtx6000x1 did not boot. Our stack (PyPI vLLM 0.30 + our plugins, TP1, eager)
died in warmup with a device-side assert that surfaced at the QSA pre-indexer Triton kernel, in all three KV / indexer
configs. Cause NOT isolated: it may be our plugins or flags, not Blackwell, and others do serve Flash-Next on
Blackwell. Rerun as `arc2fnx-repair-r1l4-1022` (4x L4, TP4 + EP), queued 07:05Z.
Rounds 2-3 chaining is built (FNX_REPAIR_PREV_MASK / FNX_REPAIR_PREV_PATCH / FNX_REPAIR_KEEP; make_bundle.py prints the
env), and so is the eval120 `-rep` arm in jobs/fnx_acc_k340 (FNX_ACC_REPAIR_MASK / FNX_ACC_REPAIR_PATCH). Neither has run on a box yet.

Update (22-Oct, afternoon): the RTX PRO 6000 serves FN with VLLM_USE_FLASHINFER_SAMPLER=0; the driver sets it on SM 12.x
by itself (arc2fnx-rtxboot2/3-1022), so rounds 2-3 run on rtx6000x1. Round 1's Adam overshot (0/48 layers improved); the
trainer now does a closed-form ridge refit of the shared down projection, then Adam at 1e-5/2e-6. Replayed round 1 is
`arc2fnx-repair-r1b-l4-1022` (teacher NLL fixed: 512-token chunks). Later rounds now A/B the cut's ranking (routing
mass vs REAP = weight x expert output norm, arc2vllm/reap_scores.py) on the held-out NLL and train only the winner
(FNX_REPAIR_RANK=ab|mass|reap).
