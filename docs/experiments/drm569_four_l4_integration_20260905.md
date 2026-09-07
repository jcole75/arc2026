# Authorized four-L4 integration test

User authorized one four-L4 Vast test with a total $5 spending cap. Added
account credit does not increase this cap. No Kaggle push/submission or GH200
access is authorized by this test.

- Instance: 49960720, exact label `arc-drm569-four-l4-integration-20260905`.
- Created 2026-09-05 12:35:58 UTC. Offer $1.285185/hour; observed instance
  rate including allocated storage $1.305926/hour. Storage allocation 40GB.
- Independent cleanup timer fires 2026-09-05 14:30:56 UTC and retries on failure.
- Controller service `arc-drm-four-l4-integration-20260905.service` collects
  outputs and destroys this exact labeled instance on exit; ExecStopPost is
  a second cleanup path. No other instance is targeted.
- Local root `/media/jcole75/8T/arc2026-runs/drm569_four_l4_integration_20260905`.
- Frozen bundle plan SHA256
  `c53bcf7d83534078df8df268d63ab5ea6b6c4a88082a2bb504d2b855257e1c7d`.

Panel: first 24 lexicographic task IDs from the frozen development30 challenges,
chosen without query-label access. Only challenge inputs/demonstrations, exact
published runtime, audited base checkpoint and observer/auditor are transferred.
No solutions, score files, or previous predictions are mounted on the server.

Keep the 5.69 recipe unchanged: group3, epochs/cap1750, trainbatch12, pool583,
AIRV8/evalbatch8, original seeds and EMA. Operational differences are four L4s,
24 public tasks, isolated fresh output paths, and a bounded test lease.
The container uses Torch2.7.1/CUDA12.8; this is not asserted identical to the
historical hidden Kaggle binary environment.

Acceptance: all groups complete fresh, every GPU receives at least two groups,
each final query row exactly matches the saved per-group submission, no missing
task/query rows, and timestamped telemetry demonstrates concurrent GPU work.
The dynamic queue is unchanged; if it gives one device fewer than two groups,
the repeated-worker requirement is inconclusive, not silently passed. Host-side
score is not needed for this integration test. Failures are preserved as failures.

Initial status: rental and four-device ownership checks passed; bundle transfer
in progress. No solver-start claim yet. Terminal outcomes belong in a separate
audit after collection. Normal completion never by itself proves full coverage.

## Transfer failure and bounded retry

The first transfer exceeded its 300-second timeout before solver launch. The
controller was stopped; cleanup initially failed because DELETE used the v1
endpoint. Corrected to the existing guard's v0 endpoint and independently
confirmed instance 49960720 absent. This is infrastructure failure, not model
evidence. The first attempt's artifacts remain preserved and unscored.

Retry instance 49961472 was created at 2026-09-05T12:46:27Z, exact label
`arc-drm569-four-l4-integration-20260905-retry1`. Charges before retry were
$0.213; the combined cap remains $5. Fresh root is the original root suffixed
`_retry1`. Frozen bundle plan hash is unchanged. Transfer allowance is now
900 seconds; model settings are unchanged. Partial checkpoint files are excluded
from collection. A separate 115-minute cleanup timer was installed before rental,
plus controller exit cleanup and ExecStopPost. Controller service is
`arc-drm-four-l4-integration-retry1-20260905.service`. Six integration/telemetry
auditor tests pass. Retry is in startup, not yet a completed scientific result.

## Terminal audit — 2026-09-05 14:01 UTC

PASS_OUTPUT_INTEGRATION and PASS_CONCURRENT_ACTIVITY, independently rerun
host-side on the collected artifacts. All 8 groups completed fresh: exactly
2 groups on each of 4 L4s. All 24 tasks / 37 queries are present, with zero
both-empty slots, zero missing second attempts, and no incomplete groups.
Every final query row exactly matches its saved per-group output.

Telemetry contains 660 samples, including 560 showing simultaneous compute
processes and nonzero utilization on all four devices. The host telemetry parser
initially rejected NVIDIA's percent suffix; it was corrected without modifying
raw telemetry, with unit-bearing and unit-free regression tests (9 tests pass).
Generation returned 0 after approximately 56m50s. Both test instances 49960720
and 49961472 were independently confirmed absent from the live Vast API.
No query solutions were used and no correctness scoring was performed.

This rules out an observed four-GPU integration loss in this reproduction;
it does not prove the historical hidden Kaggle run had no crash or lost output.
The 5.69-versus-13.61 score gap is therefore still unresolved. Preserve the
unchanged recipe and artifacts; no Kaggle upload or new rental was performed
after this terminal. The test-specific wake-up monitor is being paused.
