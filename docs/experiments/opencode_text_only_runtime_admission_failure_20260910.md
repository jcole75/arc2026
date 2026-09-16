# Dedicated text-only server admission failure

The dedicated text-only GH200 server loaded and became healthy, but the shared runner then called `vision_preflight`. The image request correctly received HTTP400 from a server configured to disable vision. No solver task started. The run is an infrastructure failure with no valid model score, ending after 242.78seconds including cleanup.

The model occupied21.26GiB versus22.13GiB in the earlier vision-capable runtime; engine initialization logged179.68seconds. These startup observations suggest modest savings, but this failed run does not establish better solves/hour, and its repair/retry cost remains documented. It is not a0/15 solver-quality result.

The known working server is already running the executable-first prompt pilot. It asks for a provisional transform and training test immediately after initial workspace reads while preserving full reasoning, REPL, helper scripts and subsequent repair. Separately we are correcting admission to use a validated text/tool request when language-model-only is enabled, then will rerun the unchanged text-only control. No L4 rental or additional Kaggle run was launched for this repair.

Evidence: eval_out/opencode_rlm27_first_candidate_text_only_runtime_halfbudget_random15_20260910/ADMISSION_FAILURE.log, INFRASTRUCTURE_RESULT.json, LIVE_ADMISSION_RECEIPT.json and archived BUDGET_RESULT.json.
