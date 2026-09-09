# Ordinary executable RLM on L4: three-task canary

Status: **prepared, not dispatched**. This replaces the incompatible pseudocode
teacher command in the earlier teacher3 readiness proposal.

The authoritative archive is
`/media/jcole75/8T/arc2026-runs/opencode_l4_rlm_solver3_landlock_20260909_prepared`.
`PLAN.json` contains the exact argv and environment; its SHA-256 is
`8d61e608ac2ce38c8c6c911b7631b1c282dd18fea310105c885a468f335c81d7`.
The bundle manifest SHA-256 is
`b818f68b66f8112b188e4f8d1a62fbce94079fcb82224cc48b03ebddf4a3a072`.

The entrypoint is `run_nvarc_opencode_fallback.py`, with ordinary RLM training
context, Landlock helper bridge, concurrency 3, context 65536, output allowance
32768, digits, and `ARC_OPENCODE_SAMPLING_SEED=20260909`. There is no task timeout.
The explicit training-pass barrier stops a task after an executable solver
passes the training verifier; record that separately from natural model exit.
No autonomous-artifact, native compaction, vision, or native REPL treatment is
enabled. This is a runtime canary, not a matched speed or score comparison.

The panel contains training tasks 332efdb3, d4c90558, and 18286ef8. All query
labels are absent. Query inputs remain prompt-only in the solver workspace;
the host may execute delivered code to produce predictions. Predicted outputs
are distinct from withheld answer labels. Training verification does not prove
query correctness.

## Verified locally

- Source and challenge hashes checked; 27 current Python files staged separately
  from all frozen GH200 bundles, including the Landlock relay and scratch-path fix.
- Ordinary fallback imports and help succeeded with `/tmp` as cwd and only the
  staged source root on PYTHONPATH.
- Exact planned argv parsed successfully. Assertions checked concurrency,
  prompt-only queries, Landlock bridge, no task deadline, RLM, and the verifier
  barrier. These checks started no model or sandbox process.
- The subsequent `local_landlock_preflight/RECEIPT.json` records an actual
  local OpenCode 1.18.21 process using the staged runner and Landlock relay.
  It passed in 15.40 seconds: root and REPL helper requests reached a scripted
  loopback upstream, the helper consumed the host-owned budget, direct upstream
  TCP and host-budget-file reads were denied, and protected configuration was
  restored. This test used no GPU and no real model. It did not exercise native
  scratch writes or an actual model-generated solver; those remain unproven.
- A separate scripted-provider native-tool canary subsequently passed both
  backends with OpenCode 1.18.21. Bubblewrap wrote and read back
  `/tmp/opencode/analysis.txt` inside its guest tmpfs while denying sibling and
  outside paths. Landlock wrote and verified the file beneath the real host
  workspace's `.tmp/opencode`; it denied host `/tmp/opencode` and its sibling.
  Landlock has no `/workspace` mount alias. The first Landlock attempt exposed
  that path mismatch and is retained; the corrected test passed. Receipts are
  in `opencode_external_scratch_permission_canary_20260909_isolated` and
  `opencode_external_scratch_permission_canary_20260909_landlock_v2` beneath the
  8T runs root. Root reviewed the actual tool results and ran five relevant
  unit tests successfully. This is tool-policy evidence, not model quality or
  model-backed training-verification evidence.
- The complete staged fallback then passed a synthetic CPU-only execution in
  10.15 seconds. Scripted fake completions drove actual native OpenCode `write`
  and `bash` tools through Landlock. The delivered non-stub transform passed
  the unchanged training verifier; the host published its query prediction.
  `synthetic_fallback_preflight/ROOT_REVIEW.json` binds source, record and
  submission hashes. The audit reports `protocol_clean=true`, no protected
  fixture mutations, and no query inputs in executable workspace files.
  This closes the local executable-path check, not real-model quality, L4
  throughput, or remote model-backed admission. The synthetic host prediction
  is an integration assertion and is not an ARC score.

## Remaining admission work

Revalidate the Vast budget and actual retained instance before starting it.
The billing endpoint reports provider UTC daily buckets, not exact Chicago-day
spend; do not relabel the observed $5.375 bucket as an exact local-day total.
Both retained instances were stopped at the last live check.

For the next admission, `vast_daily_budget_guard.py` now supports
`--timezone UTC --reserve-remaining-utc-storage` together with both explicit
`--known-instance-id` values. Set `--reserve-dollars` to the proposed incremental
compute envelope only. The opt-in policy adds the verified retained-disk cost
remaining through UTC midnight, without adding already billed storage again.
It refuses stale/missing provider buckets or missing verified rates. Root ran
10 budget tests, including a CLI case where billed $1 plus proposed $2 compute
would otherwise pass, but $3 future storage correctly makes the projection $6
and denies admission against $5. This is a conservative planning reserve,
not proof of invoice completeness or exact Chicago-day cost. Existing callers
retain their old behavior unless they opt in.

Bind the live Qwen3.8-27B NVFP4 server image, TP4/MTP2, context and KV allocation
to a server receipt. Then verify actual model traffic through the Landlock
relay, forbidden upstream/host-file access, protected configuration restoration,
and executable training verification. Preserve traces and usage. Ordinary
submission and records files update as tasks finish, but immutable intermediate
capture remains a separate admission requirement; do not claim it from those
mutable files alone. No public-eval or offline Kaggle success is established.
