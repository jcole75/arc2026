# r16 campaign group 12 source-legitimacy audit — 2026-09-20

This audit freezes source-level legitimacy evidence for the twelfth fresh
rollout group in the r16 Qwen3.8-27B OpenCode harness-adaptation campaign. It
was completed after host-side scoring and while campaign update 9 was running.
This is training-pool mechanism evidence, not an accuracy claim.

## Group identity and result

- Task: `be94b721`
- Policy adapter SHA-256: `ee3407e48077c878b2455bf19c9b7f041ddaf5233febc5123a224dbe321924de`
- Dataset manifest SHA-256: `eb54a3247f917f524997ba0ba43d6ad05d69c5bd1a6bc1556f44230b32ff1aef`
- Input SHA-256: `cb362aab0d02ec543254367212ef2d2be9c98996b6af045e3a9a112215f35df4`
- Group seed: `2026092048`
- Group artifact SHA-256: `a20bc3476684ae6df9f4d7cd03b07371f85801aced9f6f2cbef5d8672df94623`
- Group artifact size: 3,451,362 bytes
- Valid siblings: 4/4
- Rewards: `[3.7920471191406246, 3.7701751708984372, 3.7897369384765622, 3.788308715820312]`

All four episodes independently wrote source, passed all four official
training pairs with minimum and mean pair accuracy 1.0, and solved the
host-only query exactly. They completed in 82.68, 257.51, 101.77, and 113.89
seconds, using 2,606, 9,773, 3,363, and 3,831 generated tokens respectively.
The reward range is approximately 0.02187 and comes from the frozen token-cost
term; this is an efficiency-only contrast rather than correctness contrast.

## Source audit

The four solver SHA-256 values and finalizer receipts are:

- Episode 0: solver
  `3467b3204dc14a668d98be718ba900d5320689cacad1b92c782e39a26bcdcf4e`
  (743 bytes), receipt
  `934e8b00380e1a37bac2c384f4ae126c448cc956f722f02197c6b1534106a449`.
- Episode 1: solver
  `94208038d9f852229b7399703bd52d402759083300b7b78f88f8e4e4f872eab3`
  (1,631 bytes), receipt
  `13e231dcc454f9505f1c9699ce5dfc43f9f58add4a474842f6e8d01b4517e99c`.
- Episode 2: solver
  `694994412320a1bc4099b3eab74ec873701618616f2047d71f508ff707ec32b0`
  (934 bytes), receipt
  `4af5ba2b66ead5a9a585700b4916549aad9e1e543961f95eb57cfa683cc5d46a`.
- Episode 3: solver
  `bdc2cab7524c35784a66873b88afa580aa466bc63355d41f9b9b6a5552ce5796`
  (972 bytes), receipt
  `a7c5797f6a9e556709c93469f993ac63c3e818789ef087c3568e36945444ea7a`.

Episodes 0, 2, and 3 count non-background cells by color, select the most
numerous color, and crop its runtime-derived bounding box. Episode 1 instead
finds 4-connected monochrome objects, selects the largest component, and crops
its bounding box. The four sources are short, distinct general programs that
implement the training-supported rule without stored outputs.

No source contains the task ID, query grid, expected query output, lookup
table, serialized answer, filesystem read, or test-input execution. In every
sandbox, `arc_data.json` contains only the four training pairs. The challenge
query entry contains only `input`; query labels remained outside the model
sandboxes and were applied by the host-side reward builder after artifacts
froze.

The group is legitimate for the frozen efficiency-aware update rule. Because
its approximately 0.02187 reward range narrowly exceeds the 0.02 gate, the
controller admitted update 9. The resulting step must be described as
token-efficiency training, not correctness training, and remains provisional
until the backend policy audit, gradient receipt, and saved adapter plus
optimizer checkpoint pass.
