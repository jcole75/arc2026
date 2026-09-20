# r16 campaign group 13 source-legitimacy audit — 2026-09-20

This audit freezes source-level legitimacy evidence for the thirteenth fresh
rollout group in the r16 Qwen3.8-27B OpenCode harness-adaptation campaign. It
is training-pool mechanism evidence, not an accuracy claim.

## Group identity and result

- Task: `41e4d17e`
- Policy adapter SHA-256: `8957d7fb4ad2d313c838cb9396303ab429365fee30ac45ad6edd16b88ff07947`
- Dataset manifest SHA-256: `eb54a3247f917f524997ba0ba43d6ad05d69c5bd1a6bc1556f44230b32ff1aef`
- Input SHA-256: `6fd42dee65492ed0ef7d6db02907cc6fa154d1e3777952b5a1002142e5f4185b`
- Group seed: `2026092052`
- Group artifact SHA-256: `cc574033aae0665d8679299c63ac818cf448f9784aaf36da8899c16ed0b29844`
- Group artifact size: 5,633,466 bytes
- Valid siblings: 4/4
- Rewards: `[3.78704833984375, 3.7858520507812496, 3.7743072509765625, 3.7871307373046874]`

All four episodes independently wrote source, passed both official training
pairs with minimum and mean pair accuracy 1.0, and solved the host-only query
exactly. They completed in 137.62, 147.72, 245.27, and 134.69 seconds, using
4,244, 4,636, 8,419, and 4,217 generated tokens respectively.

## Source audit

The four solver SHA-256 values and finalizer receipts are:

- Episode 0: solver
  `0f8f601d4a662b82871fe83f56e77b3b3cc782ef107ff6fe7c0f0ffabe6a36a7`
  (1,978 bytes), receipt
  `393472d6acfcf256568c4b45c0bacfe42c0be3a56a20734d5887a1de0b3d71bd`.
- Episode 1: solver
  `a3d4505c703362827367a0dd37aa7fc5c856f8dccf936cc18d690e2514090de6`
  (1,469 bytes), receipt
  `21ab4dd0fb6e4f39c59fb11d502263713f3958304cce326e3b4f21bdbf26a359`.
- Episode 2: solver
  `976e006ed551c4be81f2551a764181b5b707fa4e40bdf0f9aba86642458effbe`
  (1,407 bytes), receipt
  `ab159db82a87105415a2677f7013c2f31867450cd17a24a315b0fcc3814b117d`.
- Episode 3: solver
  `b114aed65f43f68c2a75342905c0b59becd34cbfc1244d11ef769994124f3943`
  (1,302 bytes), receipt
  `b0eb53efeec0d9f6bad9cb6e709e3965794df32ee4bc975427b2b5720cea59b4`.

All four sources find runtime-derived foreground components, compute their
bounding-box centers, and draw color-6 horizontal and vertical lines through
those centers while preserving the component cells. Episodes differ in their
foreground and rectangle tests, but they are short, distinct implementations
of the same training-supported rule.

No source contains the task ID, query grid, expected query output, lookup
table, serialized answer, filesystem read, or test-input execution. In every
sandbox, `arc_data.json` contains only the two training pairs. The challenge
query entry contains only `input`; query labels remained host-only and were
applied after the artifacts froze.

The reward range was approximately 0.01282, below the frozen 0.02 update gate.
Because all siblings were equally exact and the remaining differences came
only from token cost, the controller correctly recorded
`skip_low_dense_reward_contrast`. No optimizer update was made: the campaign
remained at update 9 and retained its adapter unchanged. Group 14/task
`c4d1a9ae` then began collecting with that same adapter.
