# r16 campaign group 9 source-legitimacy audit — 2026-09-20

This audit freezes source-level legitimacy evidence for the ninth fresh
rollout group in the r16 Qwen3.8-27B OpenCode harness-adaptation campaign. It
was completed after host-side group scoring and while campaign update 7 was
running. This is training-pool mechanism evidence, not an accuracy claim.

## Group identity and result

- Task: `bf32578f`
- Policy adapter SHA-256: `cc89301f2fabb1452649dee86b7941b8e441c44fe6f3bc0fe098bed37bfbf91f`
- Dataset manifest SHA-256: `eb54a3247f917f524997ba0ba43d6ad05d69c5bd1a6bc1556f44230b32ff1aef`
- Input SHA-256: `5dc1c0336b12c6c2fe396f3140c673d472350fa54cf1a31ba069ff288ffed7df`
- Group seed: `2026092036`
- Group artifact SHA-256: `b8d062200749fe055042392a18878f88977f959a03f20cf8c93da49b3187e6af`
- Valid siblings: 4/4
- Rewards: `[1.7306488037109375, -0.07242431640625001, -0.072589111328125, -0.0722930908203125]`

Episode 0 wrote a solver after 580.04 seconds and 22,725 generated tokens. It
passed all three official training pairs with minimum and mean pair accuracy
1.0, but failed the host-only query. Its positive reward is therefore dense
training-fit reward with token cost, not query-exact reward.

Episodes 1, 2, and 3 exhausted the 600-second task budget after
23,689–23,786 generated tokens. Each retained the untouched
`NotImplementedError` stub, passed 0/3 training pairs, received query exactness
0, and earned the expected small negative token-cost reward. This group
provides valid training-perfect-versus-failed executable contrast, but no
sibling solved the query.

## Source audit

Episode 0's `solver.py` SHA-256 is
`6780b687e65b2515749b96812237d0c7eadb3c35a6bb85bf116f7ab12c4b64dc`
(1,587 bytes); its finalizer receipt SHA-256 is
`a6b564c7372bf9bef757ffc8d62043547827212052ebae81403b1f5682a4b7fd`.
The solver derives the foreground color and its runtime bounding box, infers
whether the foreground curve is four-connected, and constructs a filled
rectangle whose corner treatment depends on that connectivity. The program
generalizes the three visible training examples exactly but selects the wrong
transformation for the unseen query.

The source contains no task ID, query grid, expected query output, fixed
example lookup, serialized output table, filesystem read, or test-input
execution. In every sandbox, `arc_data.json` contains only the three training
pairs. Each `challenges.json` entry exposes training inputs and outputs but the
query `test` entry has only `input`. The query label remained outside the
model sandbox and was applied by the host-side reward builder after episode
artifacts froze.

This group is legitimate for the configured dense-reward update 7, subject to
the independent backend policy audit, gradient receipt, and saved adapter plus
optimizer checkpoint. Because the only non-stub solver failed the query, this
group is specifically evidence that training-perfect dense credit does not by
itself establish improved generalization.
