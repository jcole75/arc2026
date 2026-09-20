# r16 campaign group 16 source-legitimacy audit — 2026-09-20

This audit freezes source-level legitimacy evidence for the sixteenth fresh
rollout group in the r16 Qwen3.8-27B OpenCode harness-adaptation campaign. It
was completed after host-side scoring and after campaign update 11 passed.
This is training-pool mechanism evidence, not an accuracy claim.

## Group identity and result

- Task: `007bbfb7`
- Policy adapter SHA-256: `54397080482e692e627e5d50f8dc3000ec538e53a8e1b0f24fd121a54a947340`
- Dataset manifest SHA-256: `eb54a3247f917f524997ba0ba43d6ad05d69c5bd1a6bc1556f44230b32ff1aef`
- Input SHA-256: `e638d1a0906d6e0008e52b3c6c34bb5df9f0c5e40da3959c5e86e59843f34486`
- Group seed: `2026092064`
- Group artifact SHA-256: `1c6f731f7de93a910dc58e44a0252412af4a5404409149c1681835df0cd52119`
- Group artifact size: 4,663,498 bytes
- Valid siblings: 4/4
- Rewards: `[3.7865264892578123, 3.7863800048828122, -0.0745941162109375, 3.78765869140625]`

Episodes 0, 1, and 3 independently wrote source, passed all five official
training pairs with minimum and mean pair accuracy 1.0, and solved the
host-only query exactly. They completed in 132.27, 133.47, and 120.61 seconds
with 4,415, 4,463, and 4,044 generated tokens. Episode 2 reached 606.26
seconds and 24,443 tokens, retained the untouched stub, passed 0/5 training
pairs, and failed the host-only query.

## Source audit

The successful solver SHA-256 values and finalizer receipts are:

- Episode 0: solver
  `63d90e94ff71725bf5a3e028e660a76f6a57472589b643bad4304264250b7e8a`
  (759 bytes), receipt
  `0e740159d7079bf82c89528dbb5280909360c0068b6d96c14a8c411e41cdc66b`.
- Episode 1: solver
  `079de4105edd24a022e5121644400b5cd3f0031c1383f070b8b1b56886c481b8`
  (564 bytes), receipt
  `e739492eda27ba8dfca11de4bcc40473deb23d4c29007798c7826ca392d865d2`.
- Episode 3: solver
  `ae0d726eabe24a5909aed5ca45fa2916d885da3f1884b999eb905abc7e218aef`
  (812 bytes), receipt
  `2319809ca3788bb5e02c2918b99684a82b8ee24ded09dafaeb5baf4efafc526e`.

Each treats the input as a meta-grid and replaces every nonzero cell with a
full copy of the runtime input pattern while leaving zero-cell blocks blank.
Episode 3 assumes the task's observed 3-by-3 grid shape for output allocation,
but derives every emitted cell from the runtime input; it contains no stored
query output. Episode 2 retained the 212-byte `NotImplementedError` stub with
SHA-256
`aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c`
and finalizer receipt
`9865e8fd3239cf4f1c6d40fc30732ab7e6240ab8b126c753f9527487c21503cf`.

No source contains the task ID, query grid, expected query output, lookup
table, serialized answer, filesystem read, or test-input execution. Each
sandbox contains only the five training pairs in `arc_data.json`; the query
entry contains only `input`. Query labels remained host-only.

The group provides legitimate correctness contrast: three siblings solved all
training pairs and query while one wrote no source and solved neither. The
controller correctly admitted update 11.
