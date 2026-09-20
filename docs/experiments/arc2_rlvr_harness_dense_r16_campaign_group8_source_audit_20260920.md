# r16 campaign group 8 source-legitimacy audit — 2026-09-20

This audit freezes source-level legitimacy evidence for the eighth fresh
rollout group in the r16 Qwen3.8-27B OpenCode harness-adaptation campaign. It
was completed after host-side group scoring and while campaign update 6 was
running. This is training-pool mechanism evidence, not an accuracy claim.

## Group identity and result

- Task: `952a094c`
- Policy adapter SHA-256: `a5041f932cce5108b0ee6747e02abf376f43721d0b85309362f48dd63a0f1fa4`
- Dataset manifest SHA-256: `eb54a3247f917f524997ba0ba43d6ad05d69c5bd1a6bc1556f44230b32ff1aef`
- Input SHA-256: `6dbf2be45631c098cab57dd3e288fc99112b356033cb33b13d53a4fa8ff01b15`
- Group seed: `2026092032`
- Group artifact SHA-256: `5a7ffafabf0c6711eb0a0d1bc555873952a8061aade70db66a8dac224a2c6266`
- Valid siblings: 4/4
- Rewards: `[3.742593383789062, -0.0730133056640625, 3.7794921875, -0.0730438232421875]`

Episodes 0 and 2 independently wrote general solvers, passed all three
official training pairs with minimum and mean pair accuracy 1.0, and solved
the query exactly under the separate host-side grader. Episode 0 completed in
479.88 seconds with 18,811 generated tokens; episode 2 completed in 184.92
seconds with 6,720 generated tokens.

Episodes 1 and 3 exhausted the 600-second task budget after 23,925 and 23,935
generated tokens. Both retained the untouched `NotImplementedError` stub,
passed 0/3 training pairs, received query exactness 0, and earned the expected
small negative token-cost reward. The group therefore provides clear
correct-versus-failed executable contrast.

## Source audit

Episode 0's `solver.py` SHA-256 is
`20ab5432f5e7525946a62c9364720be87983e00d035f76906aa0bb16b2faf5cc`
(1,697 bytes); its finalizer receipt SHA-256 is
`df11ad75a35f31373c3068059dbeed384e70e6dddb6147a471c5e0666b080ff7`.
The solver detects the largest monochrome rectangular frame, clears its
interior, reads the four interior-corner colors, and projects them to the four
corresponding exterior diagonal positions using the training-supported
opposite-corner mapping.

Episode 2's independently generated `solver.py` SHA-256 is
`e3d4966f7f728b492587595afd031fbc94ced176328aa706fe5b48b04da3f899`
(1,714 bytes); its finalizer receipt SHA-256 is
`373f2837ee29f2ab60140c672257eb943d424f2bf4bd96aa6e5992ef1c6d1d01`.
It also detects a monochrome rectangular frame, then moves every nonzero
interior marker to the exterior diagonal position determined by its quadrant.
The two programs express the same general transformation through different
runtime-derived implementations.

Neither source contains a task ID, query grid, expected query output, fixed
coordinates, per-example branch, serialized lookup table, filesystem read, or
test-input execution. In every sandbox, `arc_data.json` contains only the
three training pairs. `challenges.json` exposes training inputs and outputs
but only the query input. The query label remained outside the model sandbox
and was applied by the host-side reward builder only after episode artifacts
froze.

This group is legitimate for update 6, subject to the independent backend
policy audit, gradient receipt, and saved adapter plus optimizer checkpoint.
