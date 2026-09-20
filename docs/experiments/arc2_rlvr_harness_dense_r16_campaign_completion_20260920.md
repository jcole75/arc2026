# Dense r16 campaign completion audit

The fresh dense-r16 campaign completed all 12 verified optimizer updates from
the original zero-effect base adapter.  It finished in 23,159.79 seconds
(6.43 hours) and froze update 12 without making an accuracy-improvement or
promotion claim.

The final pre-update groups were inspected before switching the GH200 to the
task-disjoint checkpoint screen:

- Group 17, task `8886d717`, produced four valid but uniformly unsuccessful
  episodes.  Every episode reached roughly 606 seconds with the untouched
  212-byte solver stub, passed 0/3 training pairs, and failed the host-only
  query.  Rewards ranged from -0.072687 to -0.072614, so the controller
  correctly skipped the group for insufficient dense-reward contrast.
- Group 18, task `f2829549`, produced three independently written, legitimate
  general solvers that passed all 5/5 training pairs and solved the host-only
  query.  They completed in 133.00, 133.11, and 313.79 seconds using 4,712,
  4,726, and 12,270 generated tokens.  The fourth episode wrote a distinct
  solver but passed 0/5 pairs and failed the query after 606.70 seconds.  The
  successful programs detect the all-1 vertical divider and compare the two
  sides cellwise; no task ID, fixed query board, or output lookup is present.

Update 12 passed with rewards `[3.7625549, -0.0244995, 3.7856201,
3.7855774]`, finite gradient norm 0.091786, and 992 changed adapter tensors.
The backend audited all 46,120 rollout tokens, selected 39,780 causally exact
generated-prefix tokens from all 19 requests and all four siblings, and found
mean absolute log-probability drift 0.00806, p99 drift 0.11657, and maximum
absolute drift 0.95636.  No token exceeded absolute drift 1.0 or required the
upper importance-ratio cap.

Frozen final receipts:

- group 17 SHA-256: `a5f4ee911cc993e8acafde2672a489bb0656fba424a9e9999e9620b3abd7766a`
- group 18 SHA-256: `340cadcc8f7a9e5c04089d9023804b91f74e6fbf5f725ab2a609b0f0d0ec8eab`
- update-12 result SHA-256: `1cebec4d8d053ce75f58f12f3843d65d02fc5e434bddd86f737c4147db6838e3`
- final adapter SHA-256: `9838d9f64360dbfb0475e8a49b14f02a88518028decefdc5d19845b35504b7bb`
- final optimizer SHA-256: `27a08a41bf5a78eb917b907510ddee8b6646bdc52863a190c7b68a52e2f7450a`

The campaign establishes a healthy, reproducible RL mechanism and preserves
checkpoints 4, 8, and 12.  It does not establish improved task-disjoint score.
At 2026-09-20 12:26 UTC the prepared base/4/8/12 matched dev8 screen was
dispatched after the campaign became terminal and the GPU was free. That first
launcher failed closed before any model request because of two CLI-interface
mismatches and was preserved as setup evidence. Version 2, with the current
usage proxy and a compatible bounded task timeout, was dispatched at 12:30 UTC
under user unit
`arc-rlvr-harness-dense-r16-dev8-checkpoints-v2-20260920.service`.
