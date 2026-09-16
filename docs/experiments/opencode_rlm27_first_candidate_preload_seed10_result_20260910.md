# Visible training preload: seed 20260910

The frozen first-candidate/thinking-repair solver with initial visible-training context scored **3/15 official top-1 and top-2 (20%)** in **994.99 seconds**, including startup and cleanup. It returned three tasks and three queries; all 15 tasks and 23 queries remain in the denominator. This is budget-censored public evaluation on GH200, not a Kaggle score.

The matched seed without preload scored **5/15 in 993.22 seconds**. Preload therefore lost two points in this seed, with no meaningful runtime saving. It recorded 5,338,818 tokens (a lower bound when response usage is incomplete), versus 3,649,044 for the matched control. Do not promote preload on this evidence. The seed09 repeat is prepared separately to assess seed variation.

The source delta inserted deterministic visible training pairs and workspace interfaces before the existing test-input prompt. Query outputs were excluded. Repair wire observations retained ordinary reasoning and max_tokens 32000. Cutoff prediction and record hashes matched before and after shutdown.

The next experiment tests whether immutable intermediate programs, including partial training fits, can provide additional top-2 candidates using only training-based selection. Its extra verification and cleanup count against the same global budget. The strict main answers stay separately measurable.

Evidence: eval_out/opencode_rlm27_first_candidate_preload_halfbudget_random15_20260910/HOST_FINAL_SCORE.json, TOKEN_CAPTURE_AUDIT.json, WIRE_PHASE_OBSERVATION.json, and the frozen PLAN.json. Report email: 1a08a084dc8f97e2. The 40% and half-time goal remains unachieved.
