# Visible training preload: paired results

Preload scored **3/15** (seed 20260910, 994.99 s) and **2/15** (seed 20260909, 993.36 s), against the same seeds without preload scoring **5/15** (993.22 s) and **2/15** (993.89 s). These are repeated measurements on the same fixed public evaluation random15 panel, not 30 independent tasks. All 15 tasks and 23 queries remain in each score denominator.

The repeat returned 3 tasks and 4 query records. Both official top-1 and top-2 were 2/15. Recorded tokens were 5,288,638 (4,830,748 prompt plus 457,890 completion); 126 of 148 requests had final usage, so this is a lower bound. Preload seed10 recorded 5,338,818 tokens. No-preload recorded 3,649,044 and 5,680,853. The paired preload total is higher, with no demonstrated score or runtime advantage. Do not promote preload.

The frozen control, label-free challenges, and pre/post-cutoff submission and record hashes were verified before host scoring. The run was budget-censored, not naturally completed; no unfinished item is called unsolvable. The score is public evaluation, not a Kaggle leaderboard result.

The next GH200 experiment requests the first provisional program after three unchanged solver steps, then restores ordinary thinking for repair. It retains the same full reasoning allowance and global budget. A separate actual four-L4 feasibility test uses the stronger no-preload, six-step first-candidate arm and charges cold startup and cleanup within a 60-minute lifecycle cap. Neither is yet a confirmed improvement.

Evidence: `eval_out/opencode_rlm27_first_candidate_preload_halfbudget_seed09_random15_20260910/HOST_FINAL_SCORE.json`, `TOKEN_CAPTURE_AUDIT.json`, `HOST_SCORE_CURVE.json`, and frozen `PLAN.json`; remote cutoff record archived under the corresponding mounted 8T run directory. The 40% plus half-time goal remains unachieved.
