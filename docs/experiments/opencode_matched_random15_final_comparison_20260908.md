# Final matched random15 comparison: original vs RLM

Audit generated 2026-09-08T17:45:45.269652+00:00. The run is terminal and both arms are frozen. The final score was independently recomputed from each immutable `pilot/submission.json` against the host evaluation solutions after generation; the canonical submission hashes match the live score and sequence-17 checkpoint receipts.

## Result

| Arm | Official top-1 | Official top-2 | Startup-inclusive wall | Points/hour (top-2) | Task rate/hour | Final checkpoint |
|---|---:|---:|---:|---:|---:|---:|
| Original | 3.0/15 | 3.0/15 | 2100.533s (0.583h) | 5.142 | 25.708 | seq 17 |
| RLM | 7.5/15 | 7.5/15 | 7837.533s (2.177h) | 3.445 | 6.890 | seq 17 |

The RLM score target was **met**: 7.5/15 versus the required 6.0/15. The half-baseline runtime target was **missed**: the allowed wall time was 1050.266s, while RLM took 7837.533s. RLM took 3.7312x the original wall time and produced 0.6700x the original top-2 points/hour. The combined speed/score gate therefore was not met.

## Provenance and score binding

- Frozen plan: `/home/jcole75/arc2026/eval_out/opencode_rlm_matched_public_pairs_20260908/random15/PLAN.json` (SHA-256 `91b24c0fa9198b3cadab14dd00bd713ed139625a777a6f524f8733936fae5286`); the dispatched `bundle_public_priority/PLAN.json` has the same hash.
- Challenge hash: `d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0`; source manifest hash: `97e859a81c7b91a4a2e8c4fcd9468e19eb9dadd5d28bcb0089f5e903a828d5e8`; panel has 15 tasks and 23 queries, concurrency 15, seed `20260910`.
- Dispatch receipt binds run `opencode_rlm_matched_random15_20260908` to `/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_matched_random15_20260908` and runtime bundle `/home/jcole75/arc2026/eval_out/opencode_rlm_matched_public_pairs_20260908/random15/bundle_public_priority`.
- The final canonical submission hashes are original `71b1147042bad7ee5c37b8e9d0cfa65ce614c73ba25316bfe94cbb4167e9704b` and RLM `7a9ce9327672746dc0133bb229788644ebcdaaa45a00aeae24c9a9f28998be27`. Each equals its live-score hash and sequence-17 checkpoint hash.
- Final clocks are `/media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/original/CLOCK.json` (2100.532645s) and `/media/jcole75/8T/arc2026-runs/opencode_rlm_matched_random15_20260908/rlm/CLOCK.json` (7837.533214s); both have terminal markers and generation exit code 0.

## Known prior exposure subset

The plan records six IDs with known collection/validation history. This is an exposure-history grouping, not proof that model weights were trained on them. The nine IDs with no exposure found in the audited artifacts are not proven untouched. Both groups are descriptive subsets of this public panel, not new promotion panels.

| Group | Tasks | Queries | Original top-2 | RLM top-2 | Original rate | RLM rate | IDs |
|---|---:|---:|---:|---:|---:|---:|---|
| known_learning_collection_or_validation_history | 6 | 10 | 1.0 (16.7%) | 3.0 (50.0%) | 16.7% | 50.0% | 4c7dc4dd, 6e4f6532, 8e5c0c38, 8f3a5a89, db695cfb, dd6b8c4b |
| no_history_found_in_audited_artifacts | 9 | 13 | 2.0 (22.2%) | 4.5 (50.0%) | 22.2% | 50.0% | aa4ec2a5, 16b78196, 7b3084d4, 2d0172a1, 58490d8a, 981571dc, faa9f03d, 88bcf3b4, a32d8b75 |

The known-history subset contributed 3.0 RLM points and 1.0 original points; the no-history-found subset contributed 4.5 RLM points and 2.0 original points. Since task scores can be half-points for multi-query tasks, these are official task-macro points, not query accuracy percentages.

## Tokens and server counters

Task-record usage is incomplete and lower-bound: original 3,485,416 total (2,517,735 prompt + 967,681 completion), RLM 18,263,902 total (15,143,221 prompt + 3,120,681 completion). For this RLM reference, those prompt/completion totals match the native SQL audit exactly. The corresponding measured totals per completed task are 232,361 and 1,217,593; the receipts still say `exact=false` and `incomplete=true` because helper/provider/final-HTTP accounting is incomplete.

The last identity-bound RLM server snapshot was as-of `2026-09-08T17:28:16.587045+00:00`: 15,460,111 prompt and 3,149,700 generation tokens, with 1 running and 0 waiting. These cumulative server counters include preflight, native compaction, and in-flight work; they are not billed or per-item usage. At terminal, the live probe was unavailable because the container had stopped.

## Per-task completion times and occupancy proxy

Task records contain 23 query rows for 15 tasks. The values below collapse repeated query rows by `task_id`; all repeated rows in this frozen archive had the same task `seconds` value. The service-area figures are sums of task wall durations, useful for diagnosing concurrency and tail behavior, but they are **not measured GPU time or GPU utilization**.

| Arm | Min | P25 | Median | P75 | P90 | Max | Task-service area | Area / configured slot capacity | Implied average active slots* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 764.3s | 1143.4s | 1276.6s | 1451.1s | 1798.7s | 1806.0s | 19,860.3 task-s | 63.04% | 9.45 / 15 |
| RLM | 361.3s | 1304.4s | 2491.1s | 3912.2s | 5551.0s | 7726.4s | 43,680.3 task-s | 37.15% | 5.57 / 15 |

\*This is `sum(task seconds) / startup-inclusive wall`; it is an occupancy **proxy** because the records do not contain task admission intervals, lease occupancy, or GPU utilization. Configured concurrency was 15 for both arms. RLM had 3 tasks at or below 600s, 6 at or below 2400s, 10 at or below 3600s, and 1 above 7200s; the original arm had 4 at or below 1200s and all 15 at or below 2400s.

The RLM tail was task `faa9f03d` at 7726.43s; the next longest was `6e4f6532` at 5701.11s. Their 2025.32s duration gap is 4.64% of RLM task-service area; the longest task itself is 17.69% of that area. This is a useful tail/backfill diagnostic, but it is not an observed 2025.32s wall-clock tail because task start/admission timestamps were not retained. The tail task eventually passed training verification but scored 0.0 top-1/top-2 points, indicating failed generalization, as detailed below.

## Final tail outcome

The slowest/final RLM task was `faa9f03d`. Its terminal record reports `training_ok_final=true`, `training_verified=true`, a validated-watch stop, and a host score of 0.0 points: it eventually passed its training verifier but failed to generalize to the host test. Its record contains one helper timeout stage; helper usage is absent from the token total.
A separate read-only tail SQLite audit (`/home/jcole75/arc2026/eval_out/opencode_rlm_matched_public_pairs_20260908/random15/TAIL_TRAINING_VERIFICATION_SNAPSHOT.json`) was observed 853.3s before terminal. Its last eight `tests.py` commands all reported training failure; the best observed pair matches were pair 0: 143/144, pair 1: 134/144, pair 2: 138/144. This is a diagnostic instability signal from before terminal, not a replacement for the final immutable host score or the final record’s pass marker.

## Limits
- A separate native cost audit is preserved at `/home/jcole75/arc2026/docs/experiments/opencode_rlm_random15_final_native_cost_20260908.json`; its compaction counters are server/message accounting and are not added to task-record tokens or GPU occupancy.

- This is one frozen random15 panel, not the full public evaluation and not Kaggle hidden scoring.
- The six known-exposure IDs describe audited collection/validation history; no-history IDs are not proven untouched.
- The two arms ran sequentially with separate server starts; this is a paired wall-clock comparison, not a replicated cold-host benchmark.
- For this RLM reference, task-record prompt/completion totals include native compaction and match the native SQL audit; helper/provider accounting remains incomplete, and neither source is a billed-token or per-item usage report.
- The tail verifier audit is a diagnostic snapshot before terminal and does not override the final immutable host-side score.

Structured evidence is in [`opencode_matched_random15_final_comparison_20260908.json`](opencode_matched_random15_final_comparison_20260908.json).