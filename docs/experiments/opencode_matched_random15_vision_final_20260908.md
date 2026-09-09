# Matched random15 vision result

The vision run completed all 15 tasks. Independent host-side scoring of the final submission gives **7/15 official top-1 and top-2 points (46.67%)**, in **9820.391 seconds (163.67 minutes)** including startup. It does not meet the runtime goal.

| Policy | Official top-2 | Startup-inclusive completion | Points/hour |
|---|---:|---:|---:|
| Original OpenCode | 3/15 (20.00%) | 35.01 min | 5.142 |
| Text RLM | 7.5/15 (50.00%) | 130.63 min | 3.445 |
| Text + vision RLM | 7/15 (46.67%) | 163.67 min | 2.566 |

Vision took 25.3% longer than the text RLM and scored half a task-equivalent point less. It took 4.675 times the original OpenCode wall time; the target requires at most 0.5 times that baseline (17.50 minutes) while scoring at least 6 points. In this single paired-seed comparison, vision has not earned a place in the preferred efficiency configuration. This does not prove that images never help other tasks or models.

The last two tasks ended through `validated_watch` after training verification passed. Their native processes report `timed_out=false`, no step-limit stop, and `stopped_after_artifact=true`; return code -15 reflects the host stopping the verified solver. One subsequently raised a `NoneType` error during host-side query execution. That is a solver generalization/runtime failure, not a model-server crash or a task-timeout result. The controller wrote COMPLETED and TERMINAL, and the terminal clock reports generation exit code 0.

Evidence: `eval_out/opencode_rlm_matched_public_vision_random15_20260908/FINAL_SCORE_INDEPENDENT.json`. This receipt binds the final submission, challenge panel, host solution file, terminal clock and markers by SHA-256. Scoring averages query exact matches within each task, then sums across the fixed 15-task panel; top-2 accepts either of the two submitted attempts. Query solutions were used locally for scoring only. The full archive/dashboard reconciliation and final vision token accounting are separate work; neither was assumed complete to establish this score.

The panel is the previously fixed random15 (23 queries), concurrency 15 and seed 20260910. It has six task IDs with known prior learning-collection exposure; this is an exploratory comparison, not untouched held-out confirmation. Refer to the source plans for model, image-admission, hardware and runtime hashes. No scored output was returned to generation or used to alter the live queue.

After vision terminated, the existing queue started the all-9B public-evaluation arm. Root verified 13 active model requests, no waiting requests and no KV preemptions during its initial progress check. No GPU restart was needed to advance the queue.

## Final records reconciliation

The complete native records archive has now been copied and independently matched to the remote SHA-256 `ea777e4d5c1378ca9105eb3c7178432095f8e7262d84e4db3728216263767cd3`: 23 query rows across all 15 tasks. The coherent final submission retains 7/15 points. Completed-task provider usage is **21,473,971 tokens** (17,145,681 prompt and 4,328,290 completion), or 1,431,598 tokens per task. This remains a lower bound pending final HTTP/helper accounting; it is not a claim of exact total GPU work. The dashboard's scoring path was separated from large archive synchronization after repeated rsync timeouts kept it on a stale 13-task view.
