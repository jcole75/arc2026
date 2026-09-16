# First-candidate delivery then thinking repair: seed10 result

**5/15 official top-1 and top-2 points (33.33%) in 993.2239608764648 seconds**, including startup and cleanup, or **18.1228 points/hour**. Five tasks returned six queries; ten tasks remained unfinished. All fifteen tasks and twenty-three queries remain in the denominator. The exact before/after cutoff prediction hashes matched. This is visible public evaluation, not a hidden Kaggle score.

The matched thinking-rescue control was 2/15 in 993.58 seconds (7.25 points/hour). The full-phase nonthinking rescue was 2/15 on seed10 and 0/15 on seed09. The new treatment stops nonthinking rescue at the first stable nonstub program, restores exact original configuration, and resumes the same native session with ordinary xhigh reasoning only if training verification fails. Initial reasoning, context/output limits and helpers are unchanged. Native and literal-replay mutation paths are covered. There is no new per-task deadline or tiny repair cap; the whole run retains the frozen 990-second global cutoff plus cleanup.

The usual strong original seed10 scored 6/15 in 2098.09 seconds. This result uses 47.3% of that time but is one solve short of the 40% target. Original seed09 scored only1/15, demonstrating substantial variation. The current seed09 treatment repeat is running; neither independent confirmation nor new four-L4 gains have been demonstrated. No success claim is warranted yet.

Captured usage: 169 requests, 138 with final usage, 31 incomplete (including deliberate first-candidate native interruptions). Recorded token usage is a lower bound: 3,209,538 prompt + 439,506 completion = 3,649,044 total. Provider cache details are unavailable; traffic is not a direct compute-cost measurement.

Live wire observations establish nonthinking delivery followed by restored ordinary repair and max_tokens32000. Synthetic native and production-branch tests establish same-session identity, exact config restoration, source escrow preservation across a simulated concurrent write, training-only verification, and literal-replay stopping. Artifacts and runtime patch are under eval_out/opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910 and its immutable 8T prepared bundle.

The host observed score1 at709.19s, score2 at786.53s and score3 at909.70s. Its final five-point poll arrived late, at1008.81s. The report plots the authoritative993.22s terminal score instead: cutoff hashes prove those exact predictions existed before shutdown. Raw checkpoint times remain unchanged; the report generator omits later observer-sync points only when an explicit hash-verified cutoff receipt supports that treatment (seven tests passed).

Next direction: repeat the result, then add visible-context preloading to this strongest half-budget architecture. Separately, test the existing training-only early-candidate selector as an alternate submission stream rather than discarding every partial-training-fit program. No query correctness enters these decisions within an item.

Email with highlighted timeline sent as Gmail message1a089eee77fb86f0.
