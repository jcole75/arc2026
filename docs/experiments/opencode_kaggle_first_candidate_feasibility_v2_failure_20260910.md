# Four-L4 first-candidate feasibility v2

Actual four-L4 startup and the PRoot bridge succeeded, but every task failed before inference: the runtime model alias did not match the frozen qwen38-nvfp4 routing identity. The runner exited0 and wrote23 error records, so its public_predictions_banked status was misleading; no valid solver predictions were produced. This is an infrastructure failure with no valid model score. Total pipeline time was 14.21 minutes; model readiness took 12.90 minutes.

This run cannot establish L4 solve rate. It does establish a substantial cold-start cost, which must remain charged to the throughput budget. The chart shows the prior GH200 control only as context; it is not an L4 score or a claimed hardware speedup. The earlier competition submission56135363 is unchanged.

Use the frozen model alias consistently in the model server and solver, and run the actual evaluator workspace initialization on CPU before GPU startup. CLI and bridge tests passed in v2 but did not cover this downstream identity gate. Preserve the six-step first-candidate solver and host-only labels. The corrected private public-only run will again have a30-minute total cap. The independent GH200 medium-reasoning paired experiment continues with its full output allowance.

Evidence: eval_out/opencode_kaggle_first_candidate_thinking_repair_feasibility_v2_20260910/PROVIDER_FINAL_RECEIPT.json and RUNNER_FAILURE.log. The v2 CPU checks covered CLI admission and the real bridge but missed evaluator workspace model-routing initialization. All15 tasks produced the same infrastructure exception, so the run is not a0/15 model-quality result.
