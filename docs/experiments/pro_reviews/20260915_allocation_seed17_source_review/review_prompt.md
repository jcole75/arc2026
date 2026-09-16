# Source-first review request

Audit this bounded six-task comparison sample without using host scores or query labels.
Read every available unique trace file fully, including the exact task prompt,
chronological reasoning/tool calls/tool outputs, source versions, and training-verifier
feedback. Inspect the included caller and harness sources where needed.

For each actionable finding report: exact evidence; frequency and denominator in the
available selected traces; observed fact versus mechanism hypothesis; plausible
alternatives; measured cost or explicit unknown; smallest general intervention; and a
falsifying experiment. Pay particular attention to wasted repeated observations,
unnecessary verifier reruns, rescue-stage behavior, loop/stall signatures, context use,
and whether ordering changes which task types return inside the fixed clock. Declare
all missing/censored arm-task trajectories. Do not infer solve correctness or recommend
a policy from the withheld outcomes. Prioritize at most three changes likely to improve
official correct outputs per startup-through-cleanup hour.
