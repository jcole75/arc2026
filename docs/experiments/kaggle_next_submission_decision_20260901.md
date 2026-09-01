# ARC-AGI-2 Kaggle submission decision for 2026-09-01

## Hard constraints

- Earliest submission time: after 19:00 America/Chicago on 2026-09-01.
- Remaining interactive Kaggle GPU quota at the last verified snapshot:
  10.9782030556 GPU-hours. Four L4s consume about four quota-hours per wall
  hour, so no further Kaggle GPU experiments are authorized before submission.
- A competition submission rerun itself does not debit this quota, but Kaggle
  will refuse a submission if the quota is exhausted. Preserve a positive
  balance until the submission starts.
- Push and submit at most one new notebook version after the gate. Never reuse
  or resubmit the rejected Qwen3.8 v23 smoke.

## Default

The fallback decision is the exact Qwen3-4B/NVARC 93k recipe that previously
scored 29.03. Its decoded candidates must remain authoritative. No secondary
model may overwrite a valid NVARC slot.

The authoritative submission history also contains higher one-off standalone
NVARC outcomes: `30.28` on 2026-07-15 and `30.14` on 2026-08-02. Those exact
historical sources are not available through the current versioned-kernel API,
and their titles do not bind enough settings to reconstruct them safely. The
`29.03` configuration is therefore the reproducible fallback, not a claim that
29.03 is the historical peak. Do not synthesize a nominally higher-scoring
recipe from titles alone.

## LLaDA challenger

LLaDA is eligible only as a label-safe hole filler. The notebook must:

1. Run the unchanged NVARC primary and atomically publish its submission.
2. Classify slots without solutions. Only `invalid`, `placeholder`, and
   `copy_input` slots are replaceable; `low_occurrence` candidates remain
   untouched.
3. Schedule only tasks with at least one replaceable slot, ordered using visible
   challenge geometry and distributed deterministically across available L4s.
4. Train each task only on its visible training pairs. No solution path or test
   output may be accepted by the coordinator or runner.
5. Preserve every noneligible NVARC candidate byte-for-byte and atomically
   update `submission.json` after each completed LLaDA task.
6. Stop early enough to leave a valid submission and receipt before Kaggle's
   notebook deadline.

The challenger is promoted only if all of the following are available before
the build is frozen:

- immutable full30 fixed-policy audit with no lost primary hits;
- a selected TTT horizon with measured wall time and no errors;
- the exact private LLaDA model, step16 adapter, and runtime package uploaded;
- L4 memory risk is bounded conservatively (reduce inference batch size if the
  24 GB margin is too narrow);
- projected total solves and solves/hour exceed the four-worker NVARC-only use
  of the same 12-hour wall clock.

If the last condition is not supported, submit NVARC-only. A complementary
source is not useful if deploying it reduces total expected solves.

## Current quality evidence

The immutable full30 fixed merge is positive but development-only. Against the
frozen Qwen3.8 primary, step16 added `1.333333/30` official task-macro points
and step64 added `2.0/30`; neither lost a primary query. The dense hard8 run is
terminal and independently hash-verified. On the repeat, fixed
production-1/LLaDA-1 deltas were step16 `+1.333333/8`, steps24/32/64
`+1.0/8`, and step48 `+0.0/8`, all with zero losses. Step16 is therefore the
selected deployment horizon. Peak reserved CUDA memory was `21,854,420,992`
bytes, below the `24,696,061,952`-byte L4 gate. Timing from a mixed RTX3090/GH200
campaign is still not an actual four-L4 wall-time measurement, so the reserve
must include conservative scaling and setup allowance. The quality evidence is
behind Qwen3.8, not NVARC 4B; NVARC-specific complementary coverage remains a
promotion requirement.

The attempted local NVARC-specific positive-task gate did **not** satisfy that
requirement. Three immutable infrastructure-invalid attempts are preserved:
the local TRL stack first rejected `half_precision_backend`, then `no_cuda`,
and after removing only those deprecated compatibility keys, training reported
non-finite loss and decoded only one of five required query outputs. The
fail-closed runner rejected the incomplete run. An earlier audit that compared
LLaDA against an empty NVARC result is explicitly invalid and must never be
used as promotion evidence. The corrected runner now exits nonzero on any
group exception or incomplete decoded/result-key coverage, and the independent
audit requires an exact, error-free source panel.

Consequently, unless an exact successful NVARC runtime artifact supplies the
missing complementary-coverage evidence before the build freeze, the September
1 branch is **NVARC93k-only**. Uploading the LLaDA package does not itself
authorize including it; that package remains available for a later matched
gate in a compatible runtime.

## Label-free ordering and routing evidence

The 30-task retrospective visible-feature audit supports shortest-job-first
ordering, not correctness routing:

- compact serialized task size correlated with Qwen3.8 task seconds at
  Spearman `rho=0.56485`, `p=0.00115`;
- visible cells correlated with task seconds at `rho=0.54734`, `p=0.00175`;
- neither serialized size nor visible cells correlated materially with official
  points or exact solves;
- a dev15-selected single-feature correctness ordering scored only `0.46383`
  ordering utility on confirm15;
- a standardized ridge model trained on all visible features scored `0.46241`
  on confirm15, below plain visible-size SJF at `0.57589`.

Therefore tomorrow's notebook retains visible SJF. A learned future router
must predict *marginal official points per GPU-second* for each secondary
solver on a substantially larger matched outcome matrix. It must be confirmed
on disjoint task families and may not use holdout labels or task IDs as
features. Dynamic primary signals such as validity, copy-input status,
occurrence count, training verification, and rollout agreement are preferable
to geometry-only correctness prediction.

## Current implementation evidence

### Rejected paired experiment: successive reveal

The label-safe successive-reveal protocol frozen in
`docs/experiments/qwen38_counterexample_reveal_protocol_20260901.md`: begin with
one complete training pair and the input-only board of the next pair; ask for
that output and executable code; privately verify the code against every
training pair; early-stop if it passes all, otherwise reveal the correct next
training output and continue. The bounded hard4/K2 gate is terminal and
independently audited. Full context and successive reveal both scored `0.0/4`
official top-1/top-2, with zero exact tasks and `0/6` query hits. Successive
reveal made 20 requests versus 8, generated 84,419 output tokens versus
13,305 (`6.34x`), consumed 582.13 aggregate request seconds versus 109.00
(`5.34x`), made zero correct next-pair predictions out of 12, and never early
stopped. The audit rejected promotion. Do not place successive reveal in the
September 1 notebook or broaden it unchanged. Counterexample-selected reveal
remains a distinct unproven mechanism and must not inherit the successive
arm's score.

- `scripts/build_llada_eligible_slots_from_nvarc.py` freezes the exact hard-hole
  eligibility map without accepting solutions.
- `scripts/run_architects_llada_kaggle_parallel.py` runs independent per-GPU
  shards, preserves the primary, and checkpoints the scored submission after
  every completed task. It greedily balances total visible cells across GPUs
  and then uses visible SJF within each GPU. Replaying the observed step16
  full30 task times reduced the slowest static shard from 1,827.42 to 1,449.77
  seconds (20.7%). Both schedules completed 20 tasks by 900 seconds, while the
  balanced schedule completed all 30 by 1,800 seconds versus 29 for the earlier
  SJF round-robin schedule. This is retrospective scheduling evidence, not an
  L4 speed measurement.
- Their focused unit/integration suite plus notebook builder and reveal safety
  core remains covered by the focused test suite. The generated LLaDA phase starts a separate process group,
  sends `SIGTERM` at the hard deadline, escalates only after a grace period,
  and leaves the last atomically published NVARC-plus-LLaDA submission intact.
- `scripts/push_nvarc93k_only_kernel.py` freezes the exact private/offline/L4
  fallback without changing the source notebook and refuses a real push before
  the September 1 submission window.
