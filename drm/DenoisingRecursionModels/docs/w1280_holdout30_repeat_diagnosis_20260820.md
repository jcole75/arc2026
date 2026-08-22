# W1280 holdout30 repeat diagnosis (2026-08-20)

## Initial finding: materialization mismatch

The poor W1280 step-1.6M repeat was not an exact replication of the earlier
`g15_3500` result, despite matching high-level settings and seeds. The two
runs used the same checkpoint SHA-256, challenge SHA-256, cohort task IDs,
optimizer, LR schedule, batch sizes, EMA, and AIRV count. Their materialized
TTT and AIRV tensors differed.

For cohort 0 with `num_aug=0`, only 8 of 47 serialized support-input rows were
shared between the two runs. The current builder reproduces the later poor
run byte-for-byte in two independent builds, but does not reproduce the
earlier winning tensors. The training logs are identical at step 1 and diverge
by step 25, consistent with the changed translated support views driving a
different TTT trajectory.

The runner's cache validation checked only source hash, task IDs, requested
augmentation count, and seed. It did not fingerprint the resulting tensors,
so the manifests made these materially different datasets look equivalent.
The runtime fingerprints also differ:

- earlier winner: `d68033f8acc5976fc29ecb0defab87f98910477597924df27f8782da0b201d38`
- poor repeat: `c63e2f293fbb0539689c85b7114e330b3084a604afcad76d8950314ea83686b6`

## Score impact

On the same 50 query items, the earlier step-1.6M run scored 8 attempt-1 hits,
8 top-2 hits, and 2 fully solved parent tasks. The later repeat scored 4, 5,
and 1 respectively. The lost or changed top-2 hits were on `36a08778`,
`4a21e3da`, `78332cb0`, and `b6f77b65`.

The LongT5+DRM comparison used the later materialization too, so its poor exact
score is not directly comparable to the earlier W1280 winner. Its strong dense
cell accuracy remains informative, but it does not validate exact solving.

### Historical two-group results before the deterministic fix

Every row below used two sequential 15-task cohorts, 3,500 optimizer updates
per cohort, batch 12, and AIRV-8.  Runtime is the sum of the two cohort
durations.  Dense accuracy is the mean, over 50 queries, of the better
shape-aligned attempt's cell accuracy; an attempt with the wrong shape receives
zero.  These rows used the default nondeterministic CUDA path and therefore are
observations, not stable checkpoint-quality measurements.

| Run | TTT/AIRV tensors | Attempt 1 | Top 2 | Solved tasks (top 2) | Dense cell accuracy | Runtime |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| W1280 1.6M original winner | original frozen materialization | 8/50 | 8/50 | 2/30 | 74.57% | 2.06 h |
| W1280 1.6M rebuilt-data repeat | rebuilt materialization | 4/50 | 5/50 | 1/30 | 78.25% | 1.32 h |
| LongT5+DRM 1.65M rebuilt-data run | rebuilt materialization | 4/50 | 4/50 | 2/30 | 79.59% | 1.97 h |
| W1280 1.6M frozen replay | original frozen materialization | 3/50 | 3/50 | 1/30 | 70.56% | 1.34 h |
| W1280 1.8M frozen replay | original frozen materialization | 3/50 | 3/50 | 1/30 | 70.29% | 1.36 h |

The original winner's 2.06-hour runtime is anomalous because cohort 0 took
5,056 seconds while cohort 1 took 2,374 seconds.  The other W1280 runs took
roughly 2,400 seconds per cohort.  The slowdown did not change the protocol or
merge the groups; it is consistent with transient GPU contention.

## Frozen replay result: materialization was not the whole problem

Reusing the earlier winner's cohort tensors byte-for-byte did not recover the
score.  A frozen step-1.6M replay scored 3/50 top-2 query hits and 1/30 solved
tasks; the frozen step-1.8M replay produced the same result.  This rules out
checkpoint degradation as the main explanation and shows that the original
8/50 run was not reproducible under the default CUDA training path.

With the same checkpoint, tensors, resolved configuration, and seed, default
group-0 runs all report the same first update (`lm_loss=0.147896`) but differ by
update 25:

- original 8/50 run: `0.255866`
- first frozen repeat: `0.223150`
- second frozen repeat: `0.226510`

The group-1 trajectory also diverges despite matching first-update loss and
normal throughput.  The old run's slow first group was transient contention,
not a different two-group protocol: both old and new runs contain two
independent 15-task cohorts.

## Root cause and fix

Full-weight TTT used CUDA kernels without enabling PyTorch's deterministic
algorithm contract.  The fused Flash SDPA training path was accepted in its
default nondeterministic mode, so minute backward/update differences amplified
over 3,500 full-weight steps.  Source, dataset, checkpoint, seed, LR, batch,
EMA, and group count were therefore insufficient to reproduce a trajectory.

`finetune_checkpoint.py --deterministic --deterministic-sdpa-backend flash`
now enables strict deterministic algorithms, deterministic cuDNN behavior,
the required cuBLAS workspace contract, Flash SDPA, and disables the
memory-efficient fallback.  Flash preserves the historical first-update value
and ~8 GiB memory footprint; the strict math fallback is available but changes
the numerical forward path and uses about 19.5 GiB at batch 12.

The runner exposes this as `DRM_TTT_DETERMINISTIC=true` and
`DRM_TTT_DETERMINISTIC_SDPA_BACKEND=flash`, records both settings in the run
report and cohort fingerprint, and forwards the cuBLAS environment before the
worker starts.  Two independent 25-update probes matched every logged update
in each cohort.  The two group-1 EMA checkpoints also matched byte-for-byte at
the tensor level across all 27 saved tensors (aggregate tensor SHA-256
`724c1567454ebd1278190cfdefa11dbeafa7047f54b16f78c92697386e41c5dd`).

The historical 8/50 score remains a valid observed stochastic result, but it
is not a stable checkpoint-quality baseline.  Checkpoint comparisons must use
the deterministic two-group contract below.

## Deterministic control result

The corrected step-1.6M control completed both independent 15-task cohorts
under strict deterministic Flash SDPA using the original frozen tensors.  It
scored 5/50 attempt-1 query hits, 6/50 top-2 query hits, and 2/30 fully solved
tasks at top 2.  Mean best shape-aligned cell accuracy was 80.15%, and top-2
shape coverage was 88%.  Cohort 0 contributed 5/25 attempt-1 and 5/25 top-2
hits; cohort 1 contributed 0/25 attempt-1 and 1/25 top-2 hit.

Both cohort submissions were clean: no missing tasks, fallback attempts,
query repairs, or copied sibling attempts.  Cohort runtimes were 2,528.20 and
2,512.37 seconds, for 5,040.57 seconds (1.40 hours) total.  The run report
records `ttt_deterministic_cuda=true`, backend `flash`, checkpoint SHA-256
`d4127c1c82f2c207594c25a8ac6acbabd2696edcacf41a5c165699e9bf292c00`,
two cohorts, group size 15, and 3,500 updates per cohort.

This result is lower than the historical stochastic 8/50 top-2 observation,
but better than the 3/50 frozen replay on the default CUDA path.  More
importantly, it is the first trustworthy checkpoint-comparison baseline under
the corrected reproducibility contract.

## Deterministic step-1.8M result

The step-1.8M continuation checkpoint completed the same deterministic,
frozen-data two-group evaluation.  It scored 5/50 attempt-1 query hits, 7/50
top-2 query hits, 2/30 fully solved tasks at attempt 1, and 4/30 fully solved
tasks at top 2.  Mean best shape-aligned cell accuracy was 77.33%, and top-2
shape coverage was 86%.  The top-2 solved tasks were `221dfab4`, `4a21e3da`,
`53fb4810`, and `7666fa5d`.

Cohort 0 contributed 5/25 attempt-1 and 6/25 top-2 hits, with three tasks
solved at top 2.  Cohort 1 contributed 0/25 attempt-1 and 1/25 top-2 hit, with
one task solved at top 2.  Both submissions were clean: no missing tasks,
fallback attempts, query repairs, or copied sibling attempts.  Cohort runtimes
were 2,513.37 and 2,508.40 seconds, for 5,021.77 seconds (1.39 hours) total.
The run report records checkpoint SHA-256
`c39af342c241a23947bb8fa5ab9226a6393d9dac226082692965cba11132c93b`,
strict deterministic Flash SDPA, two cohorts, group size 15, batch 12,
evaluation batch 32, and 3,500 updates per cohort.

Relative to the deterministic step-1.6M control, step 1.8M gained one top-2
query hit and two fully solved top-2 tasks, while losing 2.82 percentage points
of dense cell accuracy.  It did not improve attempt-1 query or task count.
Thus the 1.8M continuation improved this holdout's exact top-2 outcome but is
not uniformly better; exact and dense metrics moved in opposite directions.

## Deterministic LongT5+DRM result

The latest LongT5+DRM step-1.65M checkpoint completed the same frozen-data,
deterministic two-group protocol with its LongT5 support-encoder configuration.
It scored 5/50 attempt-1 query hits, 6/50 top-2 query hits, and 2/30 fully
solved tasks at both attempt 1 and top 2.  Mean best shape-aligned cell accuracy
was 79.73%, and top-2 shape coverage was 88%.  The two solved tasks were
`4a21e3da` and `7666fa5d`.

Cohort 0 contributed all five attempt-1 and six top-2 hits; cohort 1 added no
exact hits.  Both submissions were clean, with no missing tasks, fallback
attempts, query repairs, or copied sibling attempts.  Cohort runtimes were
4,013.58 and 3,756.57 seconds, for 7,770.14 seconds (2.16 hours) total.  The
run report records checkpoint SHA-256
`defbf77c136e25d28f24f2e4691618a6bd0526e73d4c96144de349b0fe9e1a0b`,
config `cfg_eval_support_w1280_edit_longt5_large_arc2_holdout30`, strict
deterministic Flash SDPA, two cohorts, group size 15, batch 12, evaluation
batch 32, and 3,500 updates per cohort.

### Corrected deterministic comparison

| Checkpoint | Attempt 1 | Top 2 | Solved tasks attempt 1 | Solved tasks top 2 | Dense cell accuracy | Shape coverage | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W1280 1.6M | 5/50 | 6/50 | 2/30 | 2/30 | 80.15% | 88% | 1.40 h |
| W1280 1.8M second epoch | 5/50 | 7/50 | 2/30 | 4/30 | 77.33% | 86% | 1.39 h |
| LongT5+DRM 1.65M | 5/50 | 6/50 | 2/30 | 2/30 | 79.73% | 88% | 2.16 h |

LongT5+DRM matched step 1.6M's exact counts, scored 0.42 percentage points
lower on dense accuracy, and took about 54% longer.  Step 1.8M produced the
best top-2 exact result and fully solved twice as many tasks, but had the
lowest dense accuracy and shape coverage.  This is one fixed 30-task holdout,
so the ranking should be treated as matched evidence rather than a broad
generalization.

## Corrected evaluation contract

The step-1.8M continuation evaluation reuses the earlier winner's frozen
cohort TTT and AIRV directories byte-for-byte. The launcher verifies aggregate
tree hashes before starting and refuses to replace an existing non-symlink
dataset. It retains the winning `g15_3500` settings: two 15-task cohorts,
3,500 updates per cohort, Adam-Atan2, batch 12, warmup 500, EMA 0.999, and
AIRV-8 with evaluation batch 32.

Launcher:

`scripts/run_local_w1280_step1800k_frozen_g15_holdout30.sh`

This is a deterministic checkpoint-progression comparison against a frozen
materialization, not evidence that a fresh build from the nominal seed
reproduces the winner.

The LongT5 launcher uses the same four frozen cohort directories and the same
two-group horizon, batch, EMA, AIRV, and deterministic settings, while changing
only to the checkpoint's required LongT5 support-encoder configuration.
