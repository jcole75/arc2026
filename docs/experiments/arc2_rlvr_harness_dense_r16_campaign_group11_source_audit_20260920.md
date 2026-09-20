# r16 campaign group 11 source-legitimacy audit — 2026-09-20

This audit freezes source-level evidence for the eleventh fresh rollout group
in the r16 Qwen3.8-27B OpenCode harness-adaptation campaign. It is
training-pool mechanism evidence, not an accuracy claim.

## Group identity and result

- Task: `228f6490`
- Policy adapter SHA-256: `ee3407e48077c878b2455bf19c9b7f041ddaf5233febc5123a224dbe321924de`
- Dataset manifest SHA-256: `eb54a3247f917f524997ba0ba43d6ad05d69c5bd1a6bc1556f44230b32ff1aef`
- Input SHA-256: `cb4abe5cef5c924b90762de9ffdfd6ccba8beaa49965eacdcf63d984ec9c2733`
- Group seed: `2026092044`
- Group artifact SHA-256: `49a6ff49b1f303c91c6e5d1b58e99b227d535ac24b8b4ea78ec1ea45092975d9`
- Valid siblings: 4/4
- Rewards: `[-0.07143249511718751, -0.0716278076171875, -0.0717437744140625, -0.0715484619140625]`

All four episodes reached the approximately 600-second rollout budget and
retained the untouched 212-byte `NotImplementedError` solver stub with
SHA-256 `aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c`.
They generated 23,407, 23,471, 23,509, and 23,445
tokens respectively, passed 0/3 training pairs, and solved no host-only query.
The corresponding finalizer-receipt SHA-256 values are
`e764cf1ae11e62f3ac347d3584f14d9633ebb082ee9e0f035908e446f7fbb5f1`,
`fee5b7f71e8cba0cfc95695a0c0280e487aaef71423e29f2a704f4ac4d23e90f`,
`a9051b818d1433a94874ff758f71a2b52f0f167ac731fe1db096f49a3a3554dc`,
and `9d9ada1f2d6b833d027f9ca0d8105a40bd65d854f15cdee7a31716f53c41644d`.

## Legitimacy and controller decision

Each sandbox's `arc_data.json` contained only the official training pairs.
Each challenge exposed query inputs but no query outputs. Query labels remained
host-only and were applied after the four episode artifacts froze.

The reward range was approximately 0.0003113, far below the frozen 0.02 update
gate. With no source, no training fit, no query solve, and no useful reward
contrast, the controller correctly recorded `skip_low_dense_reward_contrast`.
No optimizer update was made: the campaign remained at update 8 and retained
the checkpoint-8 adapter unchanged. Group 12/task `be94b721` then began
collecting with that same adapter.
