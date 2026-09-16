# Paired nonthinking-rescue result and next decision

On the same exposed public random15 (23 queries), full-phase nonthinking rescue scored **2/15 on seed10 and 0/15 on seed09**, versus **2/15 and 2/15** with reasoning retained in rescue. Each run used a global 990-second cutoff and approximately 994 seconds including startup and cleanup. These are repeated measurements on fifteen tasks, not thirty independent tasks. Neither treatment meets the goal's six-point score target.

The seed09 repeat returned no answers and recorded at least 16,203,500 tokens (15,919,873 prompt plus 283,627 completion): 366 requests, 347 final usage objects, 19 incomplete. Seed10 recorded at least 15,258,848. The counts include repeatedly submitted context and do not establish uncached compute cost. No score-per-hour benefit was demonstrated; indefinite nonthinking rescue is rejected as the default.

The next frozen seed10 pilot is `opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910`. Initial reasoning is unchanged. After six unchanged solver steps, nonthinking rescue stops upon its first stable nonstub source. The captured source is restored, verified against training only, and a failed candidate resumes the same session with ordinary xhigh reasoning, full output allowance, and no new per-task time or step cap. Native and literal-replay paths both stop. The original global 990-second cutoff still applies.

The new run began at 2026-09-10 05:45:09.758 UTC. The approximately 10.3-minute gap after the previous run is research implementation/validation overhead, not model inference. Root deployed only after behavior tests, real native same-session wire checks, full frozen input/parser/worker checks and remote path/hash validation. The runtime patch and receipts are under eval_out and the immutable prepared bundle; no query answers were deployed.

Seed09 completion email: `1a089db815108f65`. Seed10 completion email: `1a089ca24e87f1d5`. Public reports are not hidden Kaggle results; submission56135363 was last checked pending.

The seed09 first-candidate treatment repeat is frozen and queued behind seed10 (dispatcher1673338). It changes only sampling seed and its validator, retaining the identical evaluator/fallback source. Current seed10 controller1669297 and queue process1673338 were both verified live; dashboard current/queue are synchronized.
