# OpenCode matched replication and training-signal audit

Updated 2026-09-07, 17:50 UTC. These are local official-equivalent scores,
not new Kaggle submission scores.

## Completed seed 20260907

Both policies used Qwen3.8-27B NVFP4, digits, concurrency 15, separate model
starts, and the same frozen 15-item ARC2 public-evaluation iteration panel
outside holdout30. The panel has 19 queries. Scores average query correctness
within each task, then sum over tasks; a half-point is therefore possible.

| Policy | Top 1 | Top 2 | Startup-inclusive seconds | Points/hour |
|---|---:|---:|---:|---:|
| Original structured executable OpenCode | 4/15 (26.67%) | 4/15 (26.67%) | 1287.43 | 11.19 |
| Single pseudocode-prepass v3 | 1.5/15 (10%) | 1.5/15 (10%) | 1315.90 | 4.10 |

Both completed normally with all 15 tasks attempted. The time bound passes
the historical half-time gate of 1388.45 seconds, but neither reaches 6/15.
The reused small panel and one seed do not establish representative performance.
The pseudocode policy is not promoted. Query solutions stayed on the workstation.

Authoritative archive:
`/media/jcole75/8T/arc2026-runs/opencode_eval15_original_v3_single_replication_20260907_run2`.
It contains 1945 files covered by `ARCHIVE_SHA256SUMS`, including prompts, HTTP
captures, programs, final submissions, and each arm's startup-inclusive clock.
Local score receipt:
`eval_out/opencode_eval15_original_v3_single_replication_20260907/live_score/LIVE_SCORE.json`.

A second seed, 20260908, was frozen before inspecting these final scores and
launched at approximately 17:44 UTC. It changes only sampling seed. The remote
pair launcher queues both arms without depending on the workstation. Its bundle
is `eval_out/opencode_eval15_original_v3_seed20260908_20260907`. Inference was
verified at 96% GPU utilization; the dashboard now follows this pair.

## Why the previous GRPO signal is inadequate for scaling

The frozen 32-group/128-sample corpus has 104 executable candidates, four that
match all visible demonstrations, and zero that match the held-out demonstration.
Only three groups contain any fully visible-demonstration-correct candidate.
Every group has shaped-reward variance, so all 32 were admitted to training.
Of the 63 positive-advantage samples, only four match all visible demonstrations;
none demonstrates held-out generalization. Reward variance alone is an inadequate
admission criterion for the next larger run.

The support-fold construction leaves only one visible demonstration in 15/32
tasks, two in another 15, and three/four in the remaining two. This is a plausible
source of ambiguity, not proof that every failure was underdetermined. The next
curriculum should retain more demonstrations and establish an actual mixture of
successful and unsuccessful candidates before training. Use task-disjoint public
training problems for development, and preserve the public-eval policy freeze.

The audit reads existing reward fields, not query grids. Its hash-pinned receipt
is `eval_out/opencode_grpo_reward_signal_audit_20260907.json`. The unchanged broad
GRPO sweep remains held. These findings do not reject GRPO as a technique.

## L4 execution test and lifecycle correction

Follow-up: the [detailed L4 stall diagnosis](opencode_l4_stall_diagnosis_20260907.md)
recovers SQLite/WAL reasoning, quantifies the repeated long-turn bottleneck,
and distinguishes working shell tools from absent code delivery. Use that
analysis for the next experiment; the brief account below was insufficient.

Vast retry4 completed its 1200-second per-task limit on four reused regression
tasks. All four still had the original 212-character solver stub. Bash inspection
and analysis calls ran; no successful solver implementation was delivered.
Thus fixing binary access and native file-tool incompatibility was necessary but
did not resolve the long exploratory phase. A captured GPU0 decode segment was
17.89 tokens/second; this is one segment, not aggregate throughput or a benchmark.
Preserve the distinction between file-tool compatibility and solver quality.

Complete archive:
`/media/jcole75/8T/arc2026-runs/opencode-v25-vast-l4x4-smoke-retry4-20260907`.
Instance 50170304 was destroyed and verified absent after the final sync.

Boot evidence shows the workstation stopped at 16:13:19 UTC and restarted at
17:42:19 UTC. Temporary local units did not survive; the intended 16:51:33 rental
shutdown therefore did not run. The remote GH200 pair finished at 16:42 during
that outage. The new read-only scoring/archive service is a persistent enabled
user unit with restart-on-failure. It publishes per-task official-equivalent
scores and exits after the full archive sync; it sends no feedback to generation.
Future rental lifetime protection must account for the workstation being offline.

Validation: scorer tests cover fractional multi-query scores, missing-query
denominators, and duplicate guesses. All three passed. Dashboard API verified the
new seed, running state, and both policies; Python compilation also passed.

## Second seed finished, 18:28 UTC

Host receipt: `eval_out/opencode_eval15_original_v3_seed20260908_20260907/live_score/LIVE_SCORE.json`; both arms frozen and all 15 tasks complete. Seed 20260908 original digits scored **3.5/15 top-1 and top-2 (23.33%)**, startup-inclusive **1287.45 seconds**. The v3 pseudocode-prepass digits arm scored **3/15 (20%)**, **1314.69 seconds**. Across the two paired seeds, original scores sum to 7.5/30 (25%); v3 sums to 4.5/30 (15%). These are repeated runs of the same 15 tasks, not 30 independent tasks. Neither candidate reaches the immediate 6/15 goal. V3 was slightly slower and has no observed score advantage across these two seeds.

After both arms froze and the GPU became idle, the reserved-delivery training canary acquired the server. Its labels and results are separate from this public-evaluation comparison.
