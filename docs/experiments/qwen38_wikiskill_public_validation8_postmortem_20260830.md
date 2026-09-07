# WikiSkill public-validation8 postmortem

## Outcome

The matched control and WikiSkill treatment each solved 7 of 8 tasks. The
treatment added no official points, no exact tasks, and no query hits. Its
worker-time ratio was 0.925, short of the preregistered 20% speed gate.

This result validates that the treatment can pass the harness and protocol, but
it is not a useful coverage comparison. With a 7/8 control, only one task could
show positive additive coverage, so the panel had inadequate headroom.

## Decision

Close the WikiSkill branch. Do not cite this run as evidence that the treatment
improves ARC coverage or generalization.

## Panel rule for future treatment comparisons

1. A coverage-development panel must have a frozen baseline exact-task rate in
   the 25% to 60% range, or be constructed from previously observed baseline
   misses without consulting treatment outputs.
2. A panel whose baseline exceeds 75% exact is eligible only for speed,
   regression-safety, or harness-validation claims; it cannot promote a
   coverage treatment.
3. Promotion requires additive official task-macro points without losing exact
   baseline solves, followed by a frozen, disjoint, label-free confirmation
   panel.
4. Report official points, exact tasks, query hits, wall time, and worker time.
   Do not let a high control score masquerade as useful treatment evidence.

The immutable source archive is
`/media/jcole75/8T/arc2026-runs/qwen38_wikiskill_public_validation8_ab_gh200b_20260830`.
