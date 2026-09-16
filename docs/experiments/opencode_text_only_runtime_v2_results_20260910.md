# Dedicated text-only runtime v2

The corrected dedicated text-only runtime scored 2/15 official top-2 (13.33%) within 16.56 minutes including startup and cleanup. The full denominator is15tasks/23queries. Recorded usage was 9,064,631 total tokens, a lower bound for responses lacking final usage.

Model readiness took 240.95seconds, versus289.58seconds in the same-seed stronger single-sample control: 48.63seconds saved. The control scored5/15 in993.22seconds. Solver source, prompt, seed, full reasoning/output allowances and global budget were preserved; this is a server/admission change. The observed score does not support promotion despite the startup saving. One-seed variation prevents attributing the score difference solely to the runtime change.

This is GH200 runtime evidence, not an L4 speedup. The actual four-L4 notebook already used --language-model-only, so this change can reduce GH200 experiment overhead but is not a new L4 optimization. The prior actual four-L4 test spent13.22minutes reaching model readiness and returned0/15 inside27.85minutes; its dominant avoidable solver waste was unbounded exploratory no-write rescue. The failed first text-only attempt cost an additional242.78seconds of research GPU time and is retained separately as an admission failure, not hidden from the retry history.

The queued rescue-only commitment pilot retains the stronger original initial reasoning and full output allowance. During no-write rescue it offers only native read/write/edit tools, asks for the best current executable hypothesis, and restores ordinary tools and xhigh reasoning before training-based repair. A real OpenCode synthetic-provider test verifies native writing and restricted tool exposure. It tests whether eliminating exploratory rescue loops increases usable programs and official points per hour. No query labels are available to generation or repair.

Evidence: eval_out/opencode_rlm27_first_candidate_text_only_runtime_v2_halfbudget_random15_20260910/HOST_FINAL_SCORE.json,HOST_SCORE_CURVE.json,TOKEN_CAPTURE_AUDIT.json,LIVE_ADMISSION_RECEIPT.json,TEXT_ONLY_PREFLIGHT_RECEIPT.json and frozenPLAN. Cutoffpredictionandrecordhashesverifiedunchanged.
