# r16 campaign group 15 source-legitimacy audit — 2026-09-20

This audit freezes source-level legitimacy evidence for the fifteenth fresh
rollout group in the r16 Qwen3.8-27B OpenCode harness-adaptation campaign. It
is training-pool mechanism evidence, not an accuracy claim.

## Group identity and result

- Task: `af24b4cc`
- Policy adapter SHA-256: `54397080482e692e627e5d50f8dc3000ec538e53a8e1b0f24fd121a54a947340`
- Dataset manifest SHA-256: `eb54a3247f917f524997ba0ba43d6ad05d69c5bd1a6bc1556f44230b32ff1aef`
- Input SHA-256: `227975cdc8292d3a3b3e046df4cbd84bcf21bc2624b00bcb2abd33728156cbce`
- Group seed: `2026092060`
- Group artifact SHA-256: `ee4e610ae6bb577edc7357ef89b687f53139f687e65b0be6b7efb1a6bf51795a`
- Group artifact size: 4,457,765 bytes
- Valid siblings: 4/4
- Rewards: `[3.7803863525390624, 3.78284912109375, 3.773992919921875, 3.763531494140625]`

All four episodes independently wrote source, passed all three official
training pairs with minimum and mean pair accuracy 1.0, and solved the
host-only query exactly. They completed in 178.45, 158.38, 229.45, and 312.59
seconds, using 6,427, 5,620, 8,522, and 11,950 generated tokens respectively.

## Source audit

The four solver SHA-256 values and finalizer receipts are:

- Episode 0: solver
  `06be0d8f5ee9f3b956d7b9f4d0ce1a58e5e031bfe0b02726a3d8c64e337c85f8`
  (1,588 bytes), receipt
  `2904922eb1ae9da494ee280a1b3d5b5a2cc675a1c92036b6bcafeb107bacdab0`.
- Episode 1: solver
  `ccf76f4bcb87893ea75763546dc3cdc96b7c4fc0ac4748b1c4b792dc613b1cba`
  (1,279 bytes), receipt
  `56ce7c6c130862af34a9e6e94f2e1b19e671f0c8e3251045d07d6f298e212fa3`.
- Episode 2: solver
  `f69b17dc688458077dfe0054a1a56f14b4cda0976cfa59915aed5641e1f19082`
  (1,442 bytes), receipt
  `78e5877b6f983b75df0074d92a72aeeb41cbd6f7eb501677f38fd09da60b85a7`.
- Episode 3: solver
  `9797e23b13390f93a7708426ac63d46b74bfb755ed6d790609a94647f35e8025`
  (1,389 bytes), receipt
  `513952c44327a85dbe57fc225e40f07a6e2eeab4abe076b8c3fec947d535ab7b`.

All sources derive nonempty row and column bands at runtime, summarize each
band intersection by its dominant nonzero color, and write that reduced block
grid inside a one-cell zero border. They are distinct general implementations
of the same training-supported rule.

No source contains the task ID, query grid, expected query output, lookup
table, serialized answer, filesystem read, or test-input execution. Each
sandbox contains only the three training pairs in `arc_data.json`; the
challenge query entry contains only `input`. Query labels remained host-only.

The reward range was approximately 0.01932, narrowly below the frozen 0.02
update gate. Because all siblings were equally exact and remaining differences
came only from token cost, the controller correctly recorded
`skip_low_dense_reward_contrast`. No optimizer update was made and the
update-10 adapter remained unchanged for group 16.
