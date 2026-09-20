# r15 harness-adaptation RL smoke audit — 2026-09-20

The r15 smoke passed its mechanism gate.  It reused the immutable, policy-bound
r14 group of four valid native OpenCode trajectories and completed one native
group-relative PPO update with dense verifier reward, token importance
sampling, and reference KL.

## Verified update evidence

- The source group hash is
  `1f7739ac65ee92adb0850797bb2cb8d6c864842d16f8468181d34932dab99ecd`.
- All four siblings were valid, training-perfect, and query-exact.  Their
  rewards were 3.782672, 3.759683, 3.752243, and 3.774429, giving useful
  nonzero group contrast.
- The backend audit covered 42,917 generated tokens.  Mean absolute logprob
  drift was 0.01156, p99 was 0.12373, maximum was 1.20429, and only one token
  (0.00233%) exceeded absolute drift 1 or required the upper importance cap.
- The loss was finite at `-2.56985e-06`; gradient norm was finite and nonzero
  at `0.00104161`.
- All 496 trainable adapter tensors changed.  The initial adapter hash was
  `5f40b851...452a033`; the updated smoke adapter hash is
  `569421e7...542505`.
- The adapter is 467,047,680 bytes.  The preserved optimizer state is
  934,721,477 bytes with SHA-256
  `1018f55871108d46711867dd0aca9a8875a8eeb308779106f5d4ba42f4157a6a`.
- The update took 1,698.27 seconds and peaked at 82.67 GB allocated / 88.30 GB
  reserved according to PyTorch.

This proves the corrected capture, reward, backend-correction, gradient, and
artifact path works.  It does not establish an accuracy improvement.

## Campaign transition

The orchestrator correctly started the 12-update campaign from the original
zero-effect adapter, not from the smoke adapter or the earlier failed
two-update checkpoint.  `campaign/PLAN.json` records initial hash
`5f40b851...452a033`, and live group 0 points to the corresponding original
adapter path.  The first task is `aabf363d`, with seed 20260920.

Authoritative machine-readable receipt:
`arc2_rlvr_harness_dense_r15_smoke_audit_20260920.json`.
