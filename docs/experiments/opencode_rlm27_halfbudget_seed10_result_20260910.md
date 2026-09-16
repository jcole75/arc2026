# Direct RLM half-budget pilot: 2/15 in 16.56 minutes

`opencode_rlm27_earlycode_recovery_halfbudget_random15_20260910_importfix1` reached its frozen global cutoff with two returned tasks and two query predictions. Exact submitted grids score **2/15 official top-1 and top-2 (13.33%)** on the exposed public random15 panel (23 total queries). Thirteen tasks remained unfinished. They count as zero in this budgeted score; this does not establish that they are unsolvable.

The external supervisor charged **993.7578 seconds (16.5626 minutes)** through cleanup, below the 1049.0468-second half-baseline limit. Top-2 throughput is **7.2452 points/hour**, compared with the strong original seed10 run's 6/15 in 2098.0937 seconds, or 10.2950 points/hour. The goal score threshold is missed. Do not promote this single result to confirmation or L4 testing.

The configuration uses one GH200, Qwen3.8-27B NVFP4/MTP2, concurrency15, text/digits, full262144 context and32768 output allowance, solver-tool-first and terminal artifact recovery, with no teacher. The global990-second cutoff includes model startup; there is no per-task timeout. Before-stop and after-stop submission and records hashes are identical. No active solver files were harvested after cutoff.

Recorded capture usage totals at least **2,865,480 tokens** (2,432,149 prompt;433,331 completion). Of137 captured requests,122 have final usage and15 streams are incomplete. This is a lower bound, not a complete bill. Score observations are host-observed checkpoints, not backdated candidate creation times.

The original unsuffixed pilot failed all workers before task inference due to an import mismatch and is invalid model evidence. A queued seed09 repeat also failed before model startup because the command validator enforced seed10. The new `opencode_rlm27_earlycode_recovery_halfbudget_seed09_random15_20260910_validationfix2` changes that frozen validation constant to seed09, keeping solver behavior/settings unchanged. Its actual generation-command construction and bundle validation passed before dispatch. These setup failures remain separate research overhead, not model results.

Next: finish the paired seed repeat and inspect training-only journals for delayed executable delivery. Existing retrospective evidence does not support hard no-write gates or unvalidated 9B confidence screening. Any new delivery intervention must be compared without query-label feedback and include all overhead. GH200 throughput is not a four-L4 throughput claim.

Authoritative receipts: `eval_out/opencode_rlm27_earlycode_recovery_halfbudget_random15_20260910_importfix1/HOST_FINAL_SCORE.json`, `HOST_SCORE_CURVE.json`, `TOKEN_CAPTURE_AUDIT.json`; remote/local archive `BUDGET_RESULT.json` and immutable cutoff snapshots.
