# r16 campaign group 3 source-legitimacy audit — 2026-09-20

This audit freezes the source-level legitimacy evidence for the third fresh
rollout group in the r16 Qwen3.8-27B OpenCode harness-adaptation campaign.  It
was completed after the group artifact became terminal and before campaign
update 2 was accepted.  This is training-pool evidence and does not establish
an accuracy improvement.

## Group identity and result

- Task: `7447852a`
- Policy adapter SHA-256: `890203e7706e7c05224ef400dcec88148c60e9c9f2915507b963dfa578169fc6`
- Dataset manifest SHA-256: `eb54a3247f917f524997ba0ba43d6ad05d69c5bd1a6bc1556f44230b32ff1aef`
- Group seed: `2026092012`
- Group artifact SHA-256: `d271a1b810e6cac8b1c5b7f716bdb2acffcfad22262d6be07ca572d710dfef4f`
- Valid siblings: 4/4
- Rewards: `[3.7498199462890622, -0.0732421875, -0.073138427734375, -0.0732208251953125]`

Episode 0 wrote a solver after 420.41 seconds and 16,443 generated tokens.  It
passed all 3/3 official training pairs, achieved minimum and mean training-pair
pixel accuracy 1.0, and solved the query exactly under the separate host-side
grader.  Its reward was `3.7498199462890622`.

Episodes 1–3 exhausted the 600-second task budget after 23,966–24,000
generated tokens.  Each retained the untouched `NotImplementedError` stub,
passed 0/3 training pairs, received query exactness 0, and earned the expected
small negative token-cost reward.  The contrast therefore reflects a real
successful program versus three failed programs rather than a subtle scoring
difference.

## Source audit

The successful `solver.py` SHA-256 is
`4e7a8b4f9f30f2651f4b127f99215767f02c847bb524f47ffffa01d4e4afc1a2`
(873 bytes).  It:

- derives marker peaks and grid width from the runtime input;
- advances through the grid in a period-four loop and applies a period-three
  sequence of relative fill offsets;
- clips fills to the input dimensions and changes only background cells;
- uses one shared `transform(grid)` for every input;
- contains no task ID, query grid, expected query output, per-example branch,
  serialized lookup table, filesystem read, or test-input execution.

The literal constants are a compact representation of the inferred repeating
geometric rule (`FILLS`, fill color 4, and the four-column stride).  They do
not encode a fixed-size answer: the program generalizes over width, starts at
the observed first peak, and bounds coordinates using the runtime shape.

The successful finalizer receipt SHA-256 is
`5acb72ddf0c54e9fa6b0dddbc7be08e5d2d181e88f1d10c8073b9359e1d0c82b`.
The task query label remained outside the model sandbox and was applied only
by the host-side reward builder after the episode ended.  This group is
legitimate for an RL update, subject to the independent backend-policy audit,
gradient receipt, and optimizer checkpoint still required from update 2.
