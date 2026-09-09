# Matched 27B runtime reference audit

Generated `2026-09-09T07:50:41.036542+00:00` from frozen plan, command, dispatch, clock, and final-comparison metadata. This is a read-only provenance audit; no query labels or solver-facing outputs were read.

## Reference that defines the half-time target

The authoritative comparator is the **original arm** of `opencode_rlm_matched_random15_20260908`, using the frozen `random15` panel (15 tasks, 23 query rows). Its independently recomputed final receipt reports **3.0/15 top1 and 3.0/15 top2** in **2100.5326447486877 startup-inclusive seconds**. The candidate gate is **6.0 top2 points by 1050.2663223743439 startup-inclusive seconds** (half the reference wall time).

That 1050.2663223743439-second value is a denominator for a future candidate. The half-budget audit did not show the target: at its 699.2627611160278-second checkpoint it had 3.0 live top2 points, `generation_stopped=false`, and `target_score_demonstrated_by_budget=false`. The original then completed at 3.0/15. It is therefore valid to say “the target is 6 points within half of the matched original time,” and invalid to say that the original itself passed that target.

The current c15/random15 reference is distinct from the older confirmation/digits-r0 c4 reference (the existing audit records that older result as 6/15 in 2776.883651 seconds). That historical number must not replace the matched c15 denominator.

## Configuration comparison

| Dimension | Matched original reference | Autonomous 27B | Early control | Early treatment |
|---|---|---|---|---|
| Model/source | Qwen3.8-27B NVFP4; `qwen38-nvfp4`; source image `sha256:2c211a1273b48e8929f893b267aeb1509e6b84654cdbde1bad56d79e3964224d`; compressed-tensors | Same recorded identity | Same recorded identity | Same recorded identity |
| Panel | random15, challenge SHA `d4c93a58…e43aed0`, 15 tasks/23 queries | Same | Same | Same |
| Generation seed | 20260910 | Same | Same | Same |
| Concurrency/context/output | c15; root 65536; server 262144; output 32768 | Same | Same | Same |
| Outer/task deadlines | null in plan; command `--deadline-seconds 0` | Same | Same | Same |
| Compaction/policy | `default`; original command has stage/rescue policy | `qwen27_nonthinking_matched` plus autonomous contract | Same plus early flag false | Same plus early flag true |
| Lifecycle clock | completed, 2100.5326447486877 s | completed, 10064.0446870327 s | queued/pre-start at audit snapshot; no CLOCK | queued/pre-start at audit snapshot; no CLOCK |

Serving provenance is equal at the recorded source image, source container, model mount, expected vLLM command, and quantization level. The plans do not contain an independent model-revision field. The 40-GiB plan KV field and the expected 55834574848-byte vLLM command are the same across these plans; this is not a between-arm difference.

The original command contains `--stage-timeout 1200`, six unmodified-solver steps, 600-second no-write rescue, 900-second reconcile timeout, and short precommit/recovery/final-candidate timeouts. The autonomous and early commands omit that original stage/rescue policy and instead add `--autonomous-artifact-contract`, `--rlm-training-context`, `--no-task-timeout`, `--stop-on-training-pass`, `--disable-runtime-recovery`, `--disable-direct-candidates`, and `--rlm-compaction-policy qwen27_nonthinking_matched`. These are material policy differences. After excluding run-specific paths, ports, and identity metadata, the early control/treatment pair changes only `--early-runnable-hypothesis` and its effective-prompt hash between the two arms.

The predecessor gates also differ: the autonomous run uses a synthetic transport-canary `TERMINAL.json` status gate; the early pair uses the ordinary completed-plus-terminal predecessor contract. Waiting/setup time must be kept separate from model generation when future early-pair clocks are interpreted.

## Bound artifacts

- Reference final comparison: `/home/jcole75/arc2026/docs/experiments/opencode_matched_random15_final_comparison_20260908.json` (SHA256 `d04c0ce87991eb5eaeebe95cd0ee28c9690724e4f94486fb7b46d149e6860a8b`).
- Reference plan: `/home/jcole75/arc2026/eval_out/opencode_rlm_matched_public_pairs_20260908/random15/bundle_public_priority/PLAN.json` (SHA256 `91b24c0fa9198b3cadab14dd00bd713ed139625a777a6f524f8733936fae5286`).
- Reference dispatch receipt: `/home/jcole75/arc2026/eval_out/opencode_rlm_matched_public_pairs_20260908/random15/DISPATCH_RECEIPT.json` (SHA256 `6791e05d96fbfd193393312486a94b0c64a407a70b12ecaa822e4d003010536f`).
- Reference original command file: `/home/jcole75/arc2026/eval_out/opencode_rlm_matched_public_pairs_20260908/random15/bundle_public_priority/COMMANDS.json` (SHA256 `b724d3760d1c6f0ef6e7afcca8d6339aeceb6bb737a2a1a57f230a843b9fd1f0`).
- Reference CLOCK: `/media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/original/CLOCK.json` (SHA256 `b16a3a94d031b0cee80ce42e9834eefac35b2510fb8927b931a1b9356f67c4cb`).
- Half-time audit: `/home/jcole75/arc2026/eval_out/opencode_rlm_matched_public_pairs_20260908/random15/HALF_BASELINE_CHECKPOINT_AUDIT.json` (SHA256 `f4f52f1a827fbd87e1a05cf824b6cc559f2fdc0f9ac9443f1148c9a228b61713`).
- Autonomous plan/commands/CLOCK: `/home/jcole75/arc2026/eval_out/opencode_rlm_27b_autonomous_random15_20260908/bundle_dispatch/PLAN.json` (SHA256 `777d360fcb825e264a911541a0b3228f765d1a52f4ec50da97e5c70a15378647`), `/home/jcole75/arc2026/eval_out/opencode_rlm_27b_autonomous_random15_20260908/bundle_dispatch/COMMANDS.json` (SHA256 `cf62313e265402b9e9206a3f92a52fd61939f4d31c373998e8f1d0051144d5b4`), `/media/jcole75/8T/arc2026-runs/opencode_rlm_27b_autonomous_random15_20260908/text/CLOCK.json` (SHA256 `0cc7fc1e2391985ff7644af6ac18ce0fee3bc39b5fc582956d89c6dc682498a5`).
- Autonomous dispatch receipt: `/home/jcole75/arc2026/eval_out/opencode_rlm_27b_autonomous_random15_20260908/DISPATCH_RECEIPT.json` (SHA256 `f688239dd482974b4b1bc9c5a0768328f43d45329bf1ffc81407afb9190b42fc`).
- Early control plan/commands: `/home/jcole75/arc2026/eval_out/opencode_rlm_27b_early_hypothesis_control_random15_20260909/bundle/PLAN.json` (SHA256 `af54b21c572343d0eaee09bd689db5b69b0fe8b96fe6d7371997f1166382159a`), `/home/jcole75/arc2026/eval_out/opencode_rlm_27b_early_hypothesis_control_random15_20260909/bundle/COMMANDS.json` (SHA256 `16e555e091be05d1a403504f66c1c9408bb16abfc4aee742e60fcd61872efc3c`).
- Early control dispatch receipt: `/home/jcole75/arc2026/eval_out/opencode_rlm_27b_early_hypothesis_control_random15_20260909/DISPATCH_RECEIPT.json` (SHA256 `6b3f31f467713889990401d17987d3e3c588d780c3442d37e8c36613ad4c9a6c`).
- Early treatment plan/commands: `/home/jcole75/arc2026/eval_out/opencode_rlm_27b_early_hypothesis_random15_20260909/bundle/PLAN.json` (SHA256 `6b3dbeece2fe1f9be3f89ffa11b83f66843883f6ef4591dd62775970154ceb57`), `/home/jcole75/arc2026/eval_out/opencode_rlm_27b_early_hypothesis_random15_20260909/bundle/COMMANDS.json` (SHA256 `b75ea1b2cd07ff6adc56c633cb3a0358e112381e10bfd93d66c61096590a49e6`).
- Early treatment dispatch receipt: `/home/jcole75/arc2026/eval_out/opencode_rlm_27b_early_hypothesis_random15_20260909/DISPATCH_RECEIPT.json` (SHA256 `3549ee56c2b3e764ffa4a8102cc2cad259169121c3cede24419615004a948ee4`).

The recorded submission digest uses canonical parsed JSON, not raw file bytes. The current original submission has raw SHA256 `e713a4fae8b966f4f7f54da0759cb0860cb6b52621fd19c24d643e3fe1916e60` but canonical SHA256 `71b1147042bad7ee5c37b8e9d0cfa65ce614c73ba25316bfe94cbb4167e9704b`; the latter matches the immutable checkpoint, records metadata, `LIVE_SCORE.json`, and final comparison. The earlier raw-format discrepancy is therefore serialization only, not stale score data.

## Final score reconciliation

The immutable original score snapshot is `/home/jcole75/arc2026/eval_out/opencode_rlm_matched_public_pairs_20260908/random15/live_score/checkpoints/original/00000017-71b1147042bad7ee5c37b8e9d0cfa65ce614c73ba25316bfe94cbb4167e9704b.json` (SHA256 `4cc5b3c1857ed89e00b9fb2d3e80dcd4a052427120536c6dae03b5c527fafa53`). Recomputing the host score from the coherently bound submission gives **3.0/15 top1 and 3.0/15 top2**, exactly matching that snapshot. The canonical submission digest is `71b1147042bad7ee5c37b8e9d0cfa65ce614c73ba25316bfe94cbb4167e9704b`; the records metadata binds the same digest at checkpoint 17 and rereads unchanged.

The matched RLM final snapshot independently recomputes to **7.5/15** and records 7836.993706226349 seconds at checkpoint; its terminal CLOCK is 7837.533213853836 seconds. The autonomous27B final snapshot `/home/jcole75/arc2026/eval_out/opencode_rlm_27b_autonomous_random15_20260908/live_score/checkpoints/text/00000017-16ae1f41c56bccc54da066f22908c55b0370259a2d40221de72c2e9a0d1d8539.json` (SHA256 `a515e5b38e0a3b48549ac27c228565db77d1b15c248c29433fdccbcb0f2b3065`) independently recomputes to **7.5/15**; it records 10063.396162509918 seconds at checkpoint and its terminal CLOCK is 10064.0446870327 seconds.

The half-budget `LIVE_SCORE` snapshot remains an interim receipt (`status=running`, `all_arms_frozen=false`) and is not used as the final score. The full reconciliation is in [the provenance update JSON](</home/jcole75/arc2026/docs/experiments/opencode_27b_runtime_reference_provenance_update_20260909.json>), while the pre-correction report is retained at `/home/jcole75/arc2026/docs/experiments/opencode_27b_runtime_reference_comparison_20260909_pre_provenance.json`.

## Decision

Use 2100.5326447486877 seconds and 3.0/15 as the matched c15 original denominator. Treat autonomous27B as a completed but policy-different treatment measurement, not a clean speed comparison. Treat early control and treatment as a future matched one-factor pair; until they have STARTED/CLOCK/terminal receipts, they provide no runtime result. A valid speed claim requires the required score and startup-inclusive wall under 1050.2663223743439 seconds on the same frozen panel and serving envelope, with the intentional policy factor named explicitly.
