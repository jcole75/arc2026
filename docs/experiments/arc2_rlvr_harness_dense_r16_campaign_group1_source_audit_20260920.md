# r16 campaign group 1 source audit — 2026-09-20

This is a pre-update legitimacy audit of the first reward-contrast group used by
the fresh r16 harness-adaptation campaign.  It records source evidence only; it
does not claim that the pending policy update improves accuracy.

## Identity and outcome

- Task: `bf45cf4b`
- Frozen policy adapter SHA-256:
  `5f40b85194af16becc2913b7751b0ef8d62cf6ce0eacaf7dfbf4ae946452a033`
- Dataset manifest SHA-256:
  `eb54a3247f917f524997ba0ba43d6ad05d69c5bd1a6bc1556f44230b32ff1aef`
- Input SHA-256:
  `43e680a342cc915542fc948a9abe9e1e0a21f56e84a38c681d18a1b47ab586dd`
- Group size: 4 valid siblings
- Seeds: 2026092004 through 2026092007
- Rewards: `[-0.07244263, -0.07252197, 3.76652527, 3.74526367]`
- Generated tokens: `[23738, 23764, 10969, 17936]`

Siblings 0 and 1 timed out without writing source, passed zero of three
training pairs, and returned no exact query output.  Siblings 2 and 3 wrote
source, passed all three training pairs exactly, and each returned the exact
query output.  This creates useful reward contrast without relying on a soft
or ambiguous grader.

## Source review

Both high-reward siblings independently inferred the same general rule: one
input component is a sparse single-color bitmap, the other is a multicolor
stamp, and the output replaces every marked bitmap cell with a copy of the
stamp.  Their implementations identify the background and connected
components, determine the stamp from its color structure, and construct the
output from component bounding boxes.  Neither implementation contains the
task ID, a query board, a lookup table, or a hardcoded expected output.

| sibling | final source SHA-256 | source bytes | training pairs | query exact |
|---|---|---:|---:|---:|
| 2 | `cc49f465aca2e808b6250eae045b0b7682c61bbdfaa3ec50538f5298af0e90fb` | 3127 | 3/3 | yes |
| 3 | `86d4f753f88eba4bb9c9be4880b27f8c9ddc08955d57638fcece5cc1b2068916` | 2149 | 3/3 | yes |

The episode audits report isolated networking, no host or label access, no
solver-output inspection attempts, no protected-fixture mutation, and a shared
solver executed host-side against the prompt-only query input.  The two exact
siblings produced the same frozen submission hash:
`71d73aa6de1589b9d3172c90e3dafa792fa641ecc5b5d509e50078e40469c6e1`.

## Decision

The group is legitimate verifier signal and may be used for the pending r16
update.  The update still has to pass the full backend identity audit, save a
finite changed adapter plus optimizer state, and later improve a matched
task-disjoint evaluation before it can support any performance claim.

