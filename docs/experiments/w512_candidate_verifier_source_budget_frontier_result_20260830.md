# W512 candidate-verifier source-budget frontier

## Result

The expanded 14-source candidate bank is not required.  With the ranking
formula frozen on dev15 (`seed43_input_accuracy_mean`), one additional
independent source preserved four of the five added official points and two
additional sources preserved the entire gain.

| Generation sources | Dev15 points | Confirm15 points | Full30 points | Exact tasks | Query hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gh200a_pre32k` only | 7.3333 | 7.8333 | 15.1667 | 13 | 24/50 |
| plus `gh200b_pre24k` | 8.8333 | 10.3333 | 19.1667 | 17 | 32/50 |
| plus `gh200b_pre24k` and `gh200b_pre32k` | 9.8333 | 10.3333 | 20.1667 | 18 | 33/50 |

The one-extra-source policy therefore adds **4.0 official points, 4 exact
tasks, and 8 query hits** over the primary.  The second extra source adds one
more official point, one more exact task, and one more query hit.  A third
source adds nothing.

Source selection used dev15 scores only.  The disjoint confirm15 scores shown
above were opened only after selecting the best subset at each source budget.
The one-source lift retained on confirmation (+2.5 points over the primary),
so this is not a near-ceiling comparison.

## Runtime implications

- The archived GH200 primary 32K run took 15,101 seconds (4.20 hours).
- The complementary GH200 24K run took 23,402 seconds (6.50 hours).
- The second complementary GH200 32K run took 24,820 seconds (6.89 hours).
- One W512 seed ranked all 177 candidates across 30 tasks in 12.7 seconds on a
  GH200.  Verifier inference is therefore negligible relative to generation.

The Kaggle-feasible target is consequently **two independent TP=2 replicas in
parallel**, not 14 sequential sources: one 32K arm and one 24K arm, followed by
the fixed W512 ranker.  The third generation arm should be omitted unless the
L4 runtime gate proves enough spare time to recover its additional one point.
The historical GH200 wall times do not by themselves prove that the two arms
fit on four L4s; the live actual-L4 MTP/DFlash2 gate must establish that.

## Provenance

- Plan SHA-256: `cdf3b59be54ae36d43aed7cb684f4c19d374c9b09f989ac2646a94c210e40846`
- Analyzer SHA-256: `daa5bfeba0440a58029719fc982dafdea51a31fd692ccfdb3db37993f0efeeac`
- Result SHA-256: `48729b8be1a51899306f2531ed447698dd68e7e1beaedd1b4c49ee2377d73a55`
- Candidate bank SHA-256: `93f943f5efc41a596ba5d0efe95519792e092c0248c8e7111771a4a5b9a45ea4`
- Frozen rankings SHA-256: `8595f5aaffdc13c53b1dd5ef5cc9234d8d02d2aa99f618709690ef4f10ed14fd`
- Ranking receipt SHA-256: `baf6c5664d7504f74814b992cd4b89893cdd2b224f58827349c81b197f8c6d30`
- Frozen split SHA-256: `7adb6cdecc1b71ddf8fe97d4d6c62edc910c3743f3cacb1c1026e2e2273e5bad`

The machine-readable result is
`eval_out/w512_candidate_verifier_source_budget_frontier_20260830.json`.
