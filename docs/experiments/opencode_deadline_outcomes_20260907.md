# Deadline research outcomes — 7 September 2026

Updated 2026-09-07T23:33:30Z. Research is still running; neither the current milestone nor the full goal is achieved.

## Fixed random public-evaluation panel

All rows use the same frozen random sample of 15 tasks / 23 queries from the 105 public-evaluation tasks outside the earlier smallest 15. Generation receives no query labels. Scores are official-equivalent task-macro points, not Kaggle leaderboard scores. All three ran on one GH200 at concurrency15.

| Policy | Top1 | Top2 | Startup-inclusive minutes | Official points/hour | Reported total tokens |
|---|---:|---:|---:|---:|---:|
| Original code, reserved delivery | 1/15 | 1/15 (6.7%) | 18.07 | 3.32 | 2,728,086 |
| Training-data Python inspection | 2/15 | 2/15 (13.3%) | 17.81 | 6.74 | 3,047,857 |
| Visual pseudocode/code | 1/15 | 1/15 (6.7%) | 13.92 | 4.31 | 841,579 |

Training inspection differs from the original control by one solved task. That does not establish a reliable improvement. Visual input finished sooner but scored only 1/15; there is no 40% score at half completion time result. The earlier 8/15 L4 result used public training, so it cannot be substituted for these evaluation rows.

These quick random-panel controls differ from the historical long usual OpenCode reference. The clean historical 43.3% single-run score was on the earlier smallest 15, not this random sample. Panel and runtime differences prevent claiming that the current milestone has been met.

## New training trials and deployment

Native 9B scored 5/15 in 15.16 minutes versus the 27B original at 13/15 in 16.37 minutes on the same public-training panel. The corrected native code-delivery continuation then scored 12/15 in 21.22 minutes. It failed its frozen promotion gate and was not sent to public evaluation.

The bounded RLM training trial finished **15/15 top-1 and top-2 in 18.41 minutes**, versus the original's 13/15 in 16.37 minutes. All 15 records passed the protocol audit. Reported tokens total 2,599,599, a lower bound because one interrupted helper call has no usage receipt. Fourteen tasks used no helper; the one helper timed out with partial reasoning returned. The result supports testing the combined external-context policy, but does not isolate the benefit of recursive calls.

The stricter 982.25-second training promotion screen remains failed. A separately labeled exploratory public run of the unchanged RLM policy is nevertheless queued to test whether the stronger training result transfers to the fixed random 15-task/23-query evaluation sample. The decision and complete policy were frozen before RLM public-eval generation. It waits for the small, already-started helper budget diagnostic to release the GH200. See [RLM protocol and receipts](opencode_rlm_training15_20260907.md).

NVARC is running on the replacement 2×L4 instance 50208893. The finite 45-minute run may finish only part of the panel; completed outputs will be decoded and merged before local scoring, and all 15 tasks remain in the denominator. A 27B TP2 visual run is queued after NVARC releases both GPUs. No score from either is claimed yet.

The original 4×L4 instance 50192591 remains offline/inaccessible. Its disk is preserved and no final native-public score is claimed. The actual Kaggle diagnostic confirmed 4 L4s but no installed vLLM/FlashInfer/OpenCode runtime; it did not run a solver or produce a competition submission.

## Receipts

- `eval_out/opencode_original_random_eval15_control_20260907/RESULT.json` — SHA256 `e33e19baa950517bfae83cd141f2997430faefb73b603ef33c99aa0e0ec958fc`
- `eval_out/opencode_training_inspection_selected_eval15_20260907/RESULT.json` — SHA256 `e8e06b55b0c0825201fc500cbe1c7176f91ed487e8309bf48b0d4cfb25fc85b4`
- `eval_out/opencode_visual_random_eval15_20260907/HOST_SCORE.json` — SHA256 `ff9f313163fb3b270377d0cb50ca2207f77539b0a92fa7e7c1acb85a5e76b884`
