# Response-limit delivery failures in the 27B control

At September 10 01:34:13 UTC, 12 tasks had returned. Nine still had the original
solver stub, and each final raw `step_finish` event reported `reason=length`
with exactly 32,000 output tokens. OpenCode nevertheless returned exit zero.
These are **response-budget-censored deliveries**, not natural completions of
the model's reasoning and not per-task timeouts. Their missing predictions
remain zero in the official full-panel denominator.

The current frozen control continues unchanged. The unlaunched tool-first
queue was paused before any inference. The existing opt-in terminal artifact
recovery is now the priority for the next comparison: resume the original
native session once to save and training-test its best current program, under
the same overall 60-minute coder budget. This avoids forcing an early stop
during reasoning. The fallback's internal task and scheduler deadlines remain
disabled; the outer controller owns the explicit global budget.

This is a pending experimental change, not a demonstrated fix or score gain.
It must retain the original stage and charge all recovery time and tokens.
The response-limit audit read no query solutions or score labels. Its task
IDs, record hash, and classification are recorded in
`eval_out/opencode_teacher_analysis_to_27b_random15_20260909/RESPONSE_LIMIT_AUDIT.json`.

The separate network-audit false-positive fix is excluded from the matched
frozen recovery bundle, so it cannot be silently combined with this factor.
