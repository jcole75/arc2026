# r16 campaign group 7 source-legitimacy audit — 2026-09-20

This audit freezes source-level legitimacy evidence for the seventh fresh
rollout group in the r16 Qwen3.8-27B OpenCode harness-adaptation campaign.  It
was completed after host-side group scoring and before campaign update 5 was
accepted.  This is training-pool mechanism evidence, not an accuracy claim.

## Group identity and result

- Task: `d2acf2cb`
- Policy adapter SHA-256: `1148c0a2c6ea59666bfddbcb666bf3ca2a6c807ff161e568b7ce437dcea9cd97`
- Dataset manifest SHA-256: `eb54a3247f917f524997ba0ba43d6ad05d69c5bd1a6bc1556f44230b32ff1aef`
- Group seed: `2026092028`
- Group artifact SHA-256: `60ac79db730d1a3a0dc0bf0963f1938a6de4b8566c372e0d90b07bc38db8f04e`
- Valid siblings: 4/4
- Rewards: `[-0.07243957519531251, -0.07244873046875, -0.0725433349609375, 3.7311035156249996]`

Episode 3 wrote a solver after 577.56 seconds and 22,576 generated tokens.  It
passed all three official training pairs with minimum and mean pair accuracy
1.0 and solved the query exactly under the separate host-side grader.

Episodes 0, 1, and 2 exhausted the 600-second task budget after 23,737–23,771
generated tokens.  Each retained the untouched `NotImplementedError` stub,
passed 0/3 training pairs, received query exactness 0, and earned the expected
small negative token-cost reward.  The group therefore provides clear
correct-versus-failed executable contrast.

## Source audit

The successful `solver.py` SHA-256 is
`46e2830764dc690e1ec0e402276e751765c0be7918e4deee5b235352ad553c03`
(766 bytes).  Its finalizer receipt SHA-256 is
`2429a98b20b547ae1cc2cb5e1249467cb9a5633066a8390d5745619213808897`.

The program finds every runtime row whose two boundary cells are color 4 and
every runtime column whose top and bottom boundary cells are color 4.  Within
those marked rows and columns, it applies the training-supported color toggles
`0 <-> 8` and `6 <-> 7`, leaving all other cells unchanged.  Dimensions and
marked lines are derived from the supplied grid.

The source contains no task ID, query grid, expected query output, fixed
coordinates, per-example branch, serialized lookup table, filesystem read, or
test-input execution.  In all four sandboxes, `arc_data.json` contains only
the three training pairs.  `challenges.json` exposes training inputs and
outputs but only the query input.  The query label remained outside the model
sandbox and was applied by the host-side reward builder only after the episode
artifacts froze.

This group is legitimate for update 5, subject to the independent backend
policy audit, gradient receipt, and saved adapter plus optimizer checkpoint.
