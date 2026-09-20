# r16 campaign group 14 source-legitimacy audit — 2026-09-20

This audit freezes source-level legitimacy evidence for the fourteenth fresh
rollout group in the r16 Qwen3.8-27B OpenCode harness-adaptation campaign. It
was completed after host-side scoring and while campaign update 10 was
running. This is training-pool mechanism evidence, not an accuracy claim.

## Group identity and result

- Task: `c4d1a9ae`
- Policy adapter SHA-256: `8957d7fb4ad2d313c838cb9396303ab429365fee30ac45ad6edd16b88ff07947`
- Dataset manifest SHA-256: `eb54a3247f917f524997ba0ba43d6ad05d69c5bd1a6bc1556f44230b32ff1aef`
- Input SHA-256: `586dec7feb36e353910ef9ea550e82168af33fdf64c97762fbf26c37255b5855`
- Group seed: `2026092056`
- Group artifact SHA-256: `e36996847f9ba5e29f8c333bcf20718a3f41450f6e987da2f655a1df7e8c79a1`
- Group artifact size: 7,458,388 bytes
- Valid siblings: 4/4
- Rewards: `[-0.0731964111328125, -0.0731475830078125, 3.755197143554687, -0.07310791015625]`

Episode 2 independently wrote source, passed both official training pairs with
minimum and mean pair accuracy 1.0, and solved the host-only query exactly. It
completed in 377.18 seconds with 14,681 generated tokens. Episodes 0, 1, and 3
reached approximately 606 seconds with 23,985, 23,969, and 23,956 tokens,
retained the untouched solver stub, passed 0/2 training pairs, and failed the
host-only query.

## Source audit

Episode 2's solver SHA-256 is
`6fc170005f8bd36a3e1013c31c598f1d2ca676304b8e24c088681003606eb678`
(1,441 bytes), with finalizer receipt
`beb2d12ee7e5869ef4b2fbc810820844dfc6b0db78c84740fdaf99e2399fe4d4`.
It identifies runtime-derived non-background column bands, obtains each band's
dominant object color, cyclically assigns the next band's color, and fills
background cells within each band. This is a general program supported by the
training examples.

Episodes 0, 1, and 3 retained the identical 212-byte `NotImplementedError`
stub with SHA-256
`aac52ca38db076604a72d90660804ab4fdb833d711e67bf48ede27b93bd7749c`.
Their finalizer receipts are
`9fee34f306034c27e73749110b6566b188730ce66e1c8bf0bd9bbe0284cd8c0f`,
`19bf124f0675cac25aa941c088b0f357ab29a348b9b00ed49510c8a95e4323e0`,
and `4eb1b4ab3a8f0071c30127bb067916a20a9c9cb79827905769155145ff92e439`.

No source contains the task ID, query grid, expected query output, lookup
table, serialized answer, filesystem read, or test-input execution. In every
sandbox, `arc_data.json` contains only the two training pairs. The challenge
query entry contains only `input`; query labels remained host-only and were
applied after artifacts froze.

The group provides legitimate correctness contrast: one sibling solved both
training and query while three wrote no source and solved neither. The
controller correctly admitted update 10. The optimizer result remains
provisional until its backend policy audit, gradient receipt, and saved
adapter plus optimizer checkpoint pass.
