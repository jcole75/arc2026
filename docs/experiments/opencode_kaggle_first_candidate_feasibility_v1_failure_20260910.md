# Four-L4 first-candidate feasibility v1

Actual four-L4 startup succeeded, but the runner exited2 immediately because the frozen parser does not support --proot-rlm-bridge. No solver records or predictions were produced. This is an infrastructure failure with no valid model score. Total pipeline time was 14.90 minutes; model readiness took 13.58 minutes.

This run cannot establish L4 solve rate. It does establish a substantial cold-start cost, which must remain charged to the throughput budget. The chart shows the prior GH200 control only as context; it is not an L4 score or a claimed hardware speedup. The earlier competition submission56135363 is unchanged.

Repair the frozen runner and PRoot/RLM bridge adaptation, then require an executable CPU admission test of the exact generated command before any GPU startup. Preserve the six-step first-candidate solver and host-only labels. The corrected private public-only run will again have a30-minute total cap. The independent GH200 watchdog seed09 experiment continues.

Evidence: eval_out/opencode_kaggle_first_candidate_thinking_repair_feasibility_20260910/PROVIDER_FINAL_RECEIPT.json and RUNNER_FAILURE.log. Original bundle argv-normalization tests did not exercise unsupported adapter flags against the actual frozen CLI; fix that acceptance gap before retrying.
