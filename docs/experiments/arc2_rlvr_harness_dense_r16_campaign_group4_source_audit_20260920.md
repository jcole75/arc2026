# r16 campaign group 4 source-legitimacy audit — 2026-09-20

This audit freezes source-level legitimacy evidence for the fourth fresh
rollout group in the r16 Qwen3.8-27B OpenCode harness-adaptation campaign.  It
was completed after host-side group scoring and before campaign update 3 was
accepted.  This is training-pool mechanism evidence, not an accuracy claim.

## Group identity and result

- Task: `d9f24cd1`
- Policy adapter SHA-256: `b5ee39d17920d45a879d8d310cc9865c6b2837143f20a05dc0a0d66675e7b20c`
- Dataset manifest SHA-256: `eb54a3247f917f524997ba0ba43d6ad05d69c5bd1a6bc1556f44230b32ff1aef`
- Group seed: `2026092016`
- Group artifact SHA-256: `49feaaa0b156c2e3baecc234d13fb25d5ad4265de7a0ebbd827166f744c68222`
- Valid siblings: 4/4
- Rewards: `[-0.073028564453125, -0.072930908203125, 3.7516052246093747, -0.07276611328125]`

Episode 2 wrote a solver after 408.87 seconds and 15,858 generated tokens.  It
passed both official training pairs, achieved minimum and mean training-pair
pixel accuracy 1.0, and solved the query exactly under the separate host-side
grader.  Its reward was `3.7516052246093747`.

Episodes 0, 1, and 3 exhausted the 600-second task budget after 23,844–23,930
generated tokens.  Each wrote no source, passed 0/2 training pairs, received
query exactness 0, and earned the expected small negative token-cost reward.
The contrast is therefore a successful executable program versus three failed
programs rather than an artifact of a marginal dense score.

## Source audit

The successful `solver.py` SHA-256 is
`01b8552f87e60bed9348c5ad252385a4dfbe6c4530f5497625c5027c8b62426b`
(1,684 bytes).  It:

- finds every runtime cell of the bend color rather than using fixed seed
  coordinates;
- extends beams through the runtime grid until a barrier or boundary and bends
  around barriers using local occupancy;
- derives row and column limits from the supplied grid;
- uses one shared `transform(grid)` for every input;
- contains no task ID, query grid, expected query output, per-example branch,
  serialized lookup table, filesystem read, or test-input execution.

The color constants and local right-then-left bend preference encode a general
object-and-barrier rule.  They do not encode a fixed output or input size.  The
successful finalizer receipt SHA-256 is
`08ce1b34da10e5562b2531f9b1c3ad2736ed616d4763ad4d4018b431c488dc84`.
The query label remained outside the model sandbox and was applied only by the
host-side reward builder after all episode artifacts froze.

This group is legitimate for update 3, subject to the independent backend
policy audit, gradient receipt, and saved adapter plus optimizer checkpoint.
