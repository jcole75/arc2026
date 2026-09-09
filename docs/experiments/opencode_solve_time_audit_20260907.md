# OpenCode solve-versus-time audit

This is a bounded retrospective audit of frozen host-scored OpenCode results. It uses startup-inclusive wall time from each frozen `RESULT.json`; it does not rerun models, infer L4 timing, or add historical policies together as one execution.

## Scope against the broader frozen record

The four `RESULT.json` rows below are the current 15-item arms available in the local evidence set. They should be read alongside the matched reference and transfer results in `docs/experiments/arc_relaxed_pseudocode_optimization_20260906.md`:

- The usual digits OpenCode reference scored 6/15 top-2 in 2,776.9 startup-inclusive seconds at concurrency 4 with 3,889,116 reported tokens.
- The earlier v3 public-evaluation seeds scored 3/15 in 924.6 seconds and 3/15 in 925.3 seconds; their 5/15 complementary union is a diagnostic comparison, not a valid single execution.
- The broader transfer sweep outside holdout-30 totals 13/90 for seed 0, 10.67/90 for seed 1, and 18/90 for the per-query two-seed union; the frozen holdout-30 result is 1/30.

## Frozen public-evaluation results

| Run | Status | Scheduled | Scored rows | Top-1 | Top-2 | Top-2 rate | Startup-inclusive min | Service min | Top-2 points/hour | Concurrency | Reported tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | frozen_complete | 15 | 15 | 3.000 | 3.000 | 20.0% | 20.75 | 21.29 | 8.673 | 15 | 2639616 |
| joint | frozen_rejected | 15 | 15 | 1.000 | 1.000 | 6.7% | 21.59 | — | 2.779 | — | 2479706 |
| airv | frozen_rejected | 15 | 15 | 2.000 | 2.000 | 13.3% | 22.82 | 23.49 | 5.259 | 30 | 2723175 |
| triple | frozen_failed_gate | 15 | 15 | 0.000 | 2.000 | 13.3% | 23.50 | — | 5.107 | 30 | 2478167 |

Top-1 and top-2 are official-equivalent task-macro points divided by the total scheduled task count. Startup-inclusive candidate wall time is the primary throughput denominator; service wall time is shown when the receipt reports it.

## Publication timing

Publication observer receipts record when a checkpoint was observed to be available. They do not provide a host-scored answer for that checkpoint unless a separate host-scored checkpoint file is supplied. The final result score is therefore never backdated to an earlier receipt.

- **original**: no publication-observer receipt directory supplied.
- **joint**: no publication-observer receipt directory supplied.
- **airv**: latest observed checkpoint at 1287.07s (1369.53s startup-inclusive from GLOBAL_STARTED_UNIX); receipt-only history, so first correct publication is unavailable and the final score remains at final-result time.
- **triple**: no publication-observer receipt directory supplied.

## Host-scored publication cutoff curves

These curves are scored after the frozen run from each immutable submission snapshot and its host-only solution file. The elapsed time is the observer's checkpoint-availability upper bound; when the sibling `GLOBAL_STARTED_UNIX` marker exists it is startup-inclusive, otherwise it remains observer-relative. They are separate from final `RESULT.json` timing; a checkpoint score is not substituted for a final-result score.

| Curve | Panel role | Timing basis | Checkpoint | Elapsed sec | Top-1 points | Top-2 points | Top-2 rate | Top-2 points/hour | Exact top-2 tasks |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| historical_seeded_eval_r0 | confirmation | startup-inclusive | 1 | 84.25 | 0.000 | 0.000 | 0.0% | 0.000 | 0 |
| historical_seeded_eval_r0 | confirmation | startup-inclusive | 2 | 247.26 | 0.000 | 0.000 | 0.0% | 0.000 | 0 |
| historical_seeded_eval_r0 | confirmation | startup-inclusive | 3 | 299.62 | 0.000 | 0.000 | 0.0% | 0.000 | 0 |
| historical_seeded_eval_r0 | confirmation | startup-inclusive | 4 | 362.04 | 1.000 | 1.000 | 6.7% | 9.944 | 1 |
| historical_seeded_eval_r0 | confirmation | startup-inclusive | 5 | 472.78 | 1.000 | 1.000 | 6.7% | 7.615 | 1 |
| historical_seeded_eval_r0 | confirmation | startup-inclusive | 7 | 746.66 | 3.000 | 3.000 | 20.0% | 14.464 | 3 |
| historical_seeded_eval_r0 | confirmation | startup-inclusive | 8 | 833.33 | 3.000 | 3.000 | 20.0% | 12.960 | 3 |
| historical_seeded_eval_r0 | confirmation | startup-inclusive | 9 | 887.76 | 3.000 | 3.000 | 20.0% | 12.165 | 3 |
| historical_seeded_eval_r0 | confirmation | startup-inclusive | 17 | 926.08 | 3.000 | 3.000 | 20.0% | 11.662 | 3 |
| training_original_r0 | development | startup-inclusive | 1 | 84.30 | 0.000 | 0.000 | 0.0% | 0.000 | 0 |
| training_original_r0 | development | startup-inclusive | 2 | 221.50 | 1.000 | 1.000 | 6.2% | 16.253 | 1 |
| training_original_r0 | development | startup-inclusive | 3 | 296.16 | 2.000 | 2.000 | 12.5% | 24.311 | 2 |
| training_original_r0 | development | startup-inclusive | 4 | 338.52 | 3.000 | 3.000 | 18.8% | 31.903 | 3 |
| training_original_r0 | development | startup-inclusive | 5 | 358.72 | 4.000 | 4.000 | 25.0% | 40.142 | 4 |
| training_original_r0 | development | startup-inclusive | 6 | 378.90 | 5.000 | 5.000 | 31.2% | 47.506 | 5 |
| training_original_r0 | development | startup-inclusive | 7 | 512.04 | 6.000 | 6.000 | 37.5% | 42.184 | 6 |
| training_original_r0 | development | startup-inclusive | 8 | 536.25 | 6.000 | 6.000 | 37.5% | 40.280 | 6 |
| training_original_r0 | development | startup-inclusive | 9 | 574.59 | 7.000 | 7.000 | 43.8% | 43.858 | 7 |
| training_original_r0 | development | startup-inclusive | 10 | 590.76 | 8.000 | 8.000 | 50.0% | 48.750 | 8 |
| training_original_r0 | development | startup-inclusive | 11 | 641.20 | 9.000 | 9.000 | 56.2% | 50.530 | 9 |
| training_original_r0 | development | startup-inclusive | 12 | 679.55 | 10.000 | 10.000 | 62.5% | 52.977 | 10 |
| training_original_r0 | development | startup-inclusive | 13 | 695.67 | 11.000 | 11.000 | 68.8% | 56.923 | 11 |
| training_original_r0 | development | startup-inclusive | 14 | 729.94 | 11.000 | 11.000 | 68.8% | 54.251 | 11 |
| training_original_r0 | development | startup-inclusive | 15 | 780.34 | 12.000 | 12.000 | 75.0% | 55.361 | 12 |
| training_original_r0 | development | startup-inclusive | 16 | 923.43 | 13.000 | 13.000 | 81.2% | 50.681 | 13 |
| training_original_r0 | development | startup-inclusive | 18 | 925.45 | 13.000 | 13.000 | 81.2% | 50.570 | 13 |


## Data quality and limits

The records section reports missing task rows, timeout markers, duplicate query rows, and a utilization proxy only when task durations are complete, untimed-out, and unambiguous. That proxy describes the source host's deduplicated task durations; it is not a measurement of competition L4 utilization.

No historical score union is treated as a deployable ensemble. A run with a faster clock but a lower score remains a separate policy observation. Public-evaluation labels were consumed only by the frozen host scoring evidence represented by the input results.

### Per-run notes

- **original**: records are incomplete, conflicting, or contain timeout/censoring markers; records: 19 rows, 15 unique tasks, 15 usable task durations
- **joint**: records are incomplete, conflicting, or contain timeout/censoring markers; records: 19 rows, 14 unique tasks, 14 usable task durations
- **airv**: records are incomplete, conflicting, or contain timeout/censoring markers; publication observer history has no OBSERVER_COMPLETE marker; records: 4 rows, 4 unique tasks, 4 usable task durations
- **triple**: RESULT has no per-task score rows; denominator comes from top-level scheduled tasks; records are incomplete, conflicting, or contain timeout/censoring markers; records: 18 rows, 13 unique tasks, 13 usable task durations
