# r16 campaign group 10 source-legitimacy audit — 2026-09-20

This audit freezes source-level legitimacy evidence for the tenth fresh
rollout group in the r16 Qwen3.8-27B OpenCode harness-adaptation campaign. It
was completed after host-side group scoring and while campaign update 8 was
running. This is training-pool mechanism evidence, not an accuracy claim.

## Group identity and result

- Task: `48d8fb45`
- Policy adapter SHA-256: `c5426cae430bcafab09af72ebf515a931b404696eab3997ecdfaf9c1f91e3506`
- Dataset manifest SHA-256: `eb54a3247f917f524997ba0ba43d6ad05d69c5bd1a6bc1556f44230b32ff1aef`
- Input SHA-256: `107aa02eb11e020b27574b4fca8a8c6f6c8c59b41278d30fb52d3ca1effe9040`
- Group seed: `2026092040`
- Group artifact SHA-256: `46d1ac6176c0c46cdd8c7c7ef8564c2bb98454d1cd67069f6559f39f8af2b550`
- Valid siblings: 4/4
- Rewards: `[3.7619354248046872, 3.7818786621093747, 3.7317382812499997, 3.7718719482421874]`

All four episodes independently wrote source, passed all three official
training pairs with minimum and mean pair accuracy 1.0, and solved the
host-only query exactly. They completed in 165.32–561.17 seconds with
5,938–22,368 generated tokens. The reward range is about 0.05014 and is
entirely attributable to token cost; it is efficiency contrast rather than
correctness contrast.

## Source audit

The four solver SHA-256 values are:

- Episode 0: `cfde398d909a0bfda49495cc93d0a11ca3bfe55a0d89b11617de92e086b1950e`
  (512 bytes), receipt
  `bdb0011b0358c9547c29cf17b86f4620893517b61eb27fbd9f70296925621ce8`.
- Episode 1: `6ebc210f7efa02ba2850e8e494dfaea3f3abfe7420bb0c3417c9ce75baea3a3b`
  (1,859 bytes), receipt
  `80f552532ff9be66d1dca15931e9235628cf3554acc923c749698ece74175572`.
- Episode 2: `8917b06bdae404f869e935101dd69a4a0ac2f44a2fb5c687d4462934b5a7ee10`
  (2,092 bytes), receipt
  `aa8d69d572a37c830e185cc6bff1a44295570e9f45e99347cef53b298c03927e`.
- Episode 3: `20f7c55cb6996ebfe70925edfc6ce5d201d156277a460717a7174e10b90c5895`
  (1,531 bytes), receipt
  `b656ca1667ee742ef2210719e35b5f4b3e85c4600f94c58794af05b79536633b`.

Episode 0 finds the color-5 marker and extracts the adjacent 3x3 region below
it. Episodes 1–3 independently identify connected non-marker foreground
components, choose the component nearest the unique marker, and crop its
runtime-derived bounding box. These are distinct implementations of the same
training-supported selection rule.

No source contains a task ID, query grid, expected query output, per-example
lookup, serialized output table, filesystem read, or test-input execution. In
every sandbox, `arc_data.json` contains only the three training pairs. Each
`challenges.json` entry exposes training inputs and outputs but its query
`test` entry has only `input`. Query labels remained outside the model
sandboxes and were applied by the host-side reward builder only after episode
artifacts froze.

The group is legitimate for the frozen efficiency-aware update rule. The
controller skips only when reward range is below 0.02; this group's roughly
0.05014 range therefore admits update 8 even though all siblings are equally
exact. The resulting optimizer step must be described as token-efficiency
training, not correctness training, and remains subject to the backend policy
audit, gradient receipt, and saved adapter plus optimizer checkpoint.
