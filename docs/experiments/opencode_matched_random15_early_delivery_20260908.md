# Matched random15 RLM: early verified-source delivery audit

This is a bounded audit of the frozen matched random15 comparison and its
startup-inclusive checkpoints. It uses runtime, token, training-verifier, and
host-checkpoint metadata only. Expected query outputs and gold labels were not
read or used. One preliminary debug print accidentally exposed a truncated
candidate row; it was not analyzed, persisted, or used for the recommendation.

## Decision-relevant observation

The RLM arm did not have a durable 6/15 checkpoint by the 17.5-minute target
(1050.266 s). Its retained checkpoints were:

| Startup-inclusive time | Complete tasks | Host top-2 points |
| ---: | ---: | ---: |
| 699.263 s | 3 | 3.0 |
| 1207.691 s | 4 | 4.0 |
| 1621.264 s | 5 | 5.0 |
| 2101.015 s | 6 | 6.0 |

Thus the first observed 6/15 checkpoint was about 35.0 minutes, 1050.749 s
past the requested target. The RLM result eventually reached 7.5/15 in
7837.533 s. The matched original arm reached 3.0/15 in 2100.533 s. These
checkpoint scores are host-side aggregate receipts used to locate delivery
times; they were not used to choose a task or a solver policy.

**Correction after implementation audit:** the earlier suggestion that the
single best next change was first-training-pass delivery is not supported as a
speed intervention. The frozen runner already polls `solver.py` every 0.25 s,
requires 0.75 s of unchanged file state, runs the training verifier, atomically
escrows a passing source, and stops the OpenCode process at
`stop_reason=validated_watch`. For four long tasks, the recorded pass-to-stage
end delays were only 0.205, 0.348, 0.295, and 0.374 s. The matched run did not
enable the separate `source_snapshot_sink` (`source_snapshot_journal` was empty
for all 15 tasks and `code_delivery_reserve_seconds` was zero), so there is no
evidence of a material verified-source publication delay to remove.

An early-source queue could still be a useful *diagnostic* for unverified
hypotheses, but this audit retracts it as the priority route to 6/15 by 17.5
minutes. The currently queued nonthinking-compaction arm is the justified
one-factor throughput experiment; adding an early-delivery arm solely to chase
this target would not be evidence-backed.

## Evidence for the bottleneck

- The RLM final task-service area was 43,680.3 task-seconds, with a configured
  concurrency of 15 and an occupancy proxy of only 5.57/15. Three tasks were
  at or below 600 s, six at or below 2400 s, ten at or below 3600 s, and one
  exceeded 7200 s. The longest tasks were `faa9f03d` at 7726.43 s and
  `6e4f6532` at 5701.11 s. These are service-time diagnostics, not measured GPU
  utilization or observed admission intervals.
- The RLM task-record lower bound was 18,263,902 tokens (15,143,221 prompt and
  3,120,681 completion), versus 3,485,416 for original. The RLM lower bound is
  5.24 times larger, and both receipts mark this accounting incomplete because
  helper/provider and some final-HTTP usage are outside the task-row total.
- The trajectory audit recorded 29 training snapshots for the then-observed
  tasks: 18 failed and 11 passed. Every unique task's first snapshot failed at
  roughly 1.0–1.1 s; the only passing snapshot in that snapshot was the final
  snapshot. The four longest observed root stages reached their final passing
  snapshot at approximately 2490.1, 2790.7, 3318.8, and 3644.5 s. This shows
  that the current arm obeyed the first observed training-pass stopping rule,
  but it does not show whether an earlier runnable source could have been
  safely published.
- The trajectory audit recorded two 90.006 s helper timeouts with no provider
  usage. A separate live HTTP sidecar snapshot found 83 compaction-shaped
  requests, 81 with terminal usage trailers, four `length` finishes, and two
  BrokenPipe truncations; their summed service time was 12,214.77 s over a
  4264.55 s overlapping wall span. The authoritative terminal native SQLite
  audit counted 110 compaction-agent messages, 2,494,789 compaction input
  tokens, 1,150,870 compaction output tokens, and 36.8788% compaction share of
  assistant output. These are separate observation scopes and must not be
  added together or treated as exact billed usage.

The current arm has no task timeout, zero root step limits, and
`stop_on_training_pass=true`; therefore an outer timeout alone would mostly
censor work. The queued nonthinking-compaction arm already tests the measured
context/compaction cost, while this implementation audit found no equivalent
publication bottleneck.

## Reproduction bindings and limits

- Matched comparison: `docs/experiments/opencode_matched_random15_final_comparison_20260908.json`
- RLM trajectory audit: `docs/experiments/opencode_matched_random15_rlm_trajectory_audit_20260908.json`
- Compaction sidecar/native follow-up: `docs/experiments/opencode_rlm_current_public_random15_compaction_cost_audit_20260908.json`
- Frozen panel/plan: `eval_out/opencode_rlm_matched_public_pairs_20260908/random15/PLAN.json`
- RLM records: `/media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/rlm/pilot/records.json`
- RLM host checkpoints: `eval_out/opencode_rlm_matched_public_pairs_20260908/random15/live_score/checkpoints/rlm/`
- Terminal native cost audit: `docs/experiments/opencode_rlm_random15_final_native_cost_20260908.json`

The trajectory snapshot predates terminal completion and covers only 11 unique
tasks; the final comparison covers all 15. Per-task score outcomes were not
used to choose the proposed delivery boundary. A positive result still needs a
fresh fixed-panel confirmation before it can support a public submission claim.
