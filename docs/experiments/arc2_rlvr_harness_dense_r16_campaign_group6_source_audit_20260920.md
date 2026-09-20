# r16 campaign group 6 source-legitimacy audit — 2026-09-20

This audit freezes source-level legitimacy evidence for the sixth fresh
rollout group in the r16 Qwen3.8-27B OpenCode harness-adaptation campaign.  It
was completed after host-side group scoring and before campaign update 4 was
accepted.  This is training-pool mechanism evidence, not an accuracy claim.

## Group identity and result

- Task: `fe9372f3`
- Policy adapter SHA-256: `d746942cdc396d390511c911da6e0871167ab7b194dc462902a73b8b46b5db5a`
- Dataset manifest SHA-256: `eb54a3247f917f524997ba0ba43d6ad05d69c5bd1a6bc1556f44230b32ff1aef`
- Group seed: `2026092024`
- Group artifact SHA-256: `2b525b7f3e155149425b0e0126f48e2833fb0f1c7561732ea893b3f9e5692dd4`
- Valid siblings: 4/4
- Rewards: `[-0.07411804199218751, -0.07414855957031251, 3.774789428710937, 3.7684478759765625]`

Episodes 2 and 3 wrote independent solvers after 220.47 and 272.31 seconds,
using 8,261 and 10,339 generated tokens.  Each passed both official training
pairs with minimum and mean pair accuracy 1.0 and solved the query exactly
under the separate host-side grader.

Episodes 0 and 1 exhausted the 600-second task budget after 24,287 and 24,297
generated tokens.  They retained the untouched `NotImplementedError` stub,
passed 0/2 training pairs, received query exactness 0, and earned the expected
small negative token-cost reward.  The group therefore provides clear
correct-versus-failed executable contrast.

## Source audit

The successful source artifacts are:

- episode 2: `solver.py` SHA-256
  `c01a6036d0ce17307ef7b51e332a57351847c77cfbd7cef2b0e98ddd799cb9a8`
  (1,083 bytes), finalizer receipt
  `7819153765aabe004a03ae8ca57ddf11b775b402874ee29f91f395e60d81d11f`;
- episode 3: `solver.py` SHA-256
  `d2df3f9ff4a1d582f0049036070c43f2677aedbf7489664cdaa9b09f8404b984`
  (1,836 bytes), finalizer receipt
  `eb330be05a148add796ef8913e14256da897d1417e5a8aa35f4bf839f5c8382a`.

Both programs locate the center of the runtime plus-shaped object by local
color-2 adjacency.  They preserve that plus, draw value-1 diagonal rays to the
runtime boundaries, and extend the cardinal axes with the training-supported
periodic values 4 and 8.  Grid dimensions and the plus center are derived from
the supplied grid.  The two implementations differ materially in control
flow, providing independent support for the same transformation.

Neither source contains the task ID, query grid, expected query output, fixed
coordinates, a per-example branch, a serialized lookup table, a filesystem
read, or test-input execution.  In all four sandboxes, `arc_data.json`
contains only the two training pairs.  `challenges.json` exposes training
inputs and outputs but only the query input.  The query label remained outside
the model sandbox and was applied by the host-side reward builder only after
the episode artifacts froze.

This group is legitimate for update 4, subject to the independent backend
policy audit, gradient receipt, and saved adapter plus optimizer checkpoint.
