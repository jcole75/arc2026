# GPT-6 Pro rescue-feedback review reconciliation

The source-first review completed in the verified `6 Pro` conversation at
<https://chatgpt.com/c/6aa8f5c2-ab1c-83ea-8a97-828845679360>. The preserved
response is
`docs/experiments/pro_reviews/20260915_rescue_feedback_handoff_source_review/gpt6_pro_response.md`.

## Decision

Prepare the candidate-bound training-verifier receipt and its local tests, but
do not dispatch a GH200 comparison yet. The review agrees that 19/19 observed
repair entries had an already-completed host check and 0/19 retained its
diagnostic text, while 15/19 first model-directed actions invoked `tests.py`.
That establishes a frequent missing-information boundary. It does not establish
that all 15 responses are removable model turns or that the repeated execution
was equivalent to the host execution.

The smallest treatment retains a structured provenance envelope and at most
4,096 bytes of deterministic head/tail diagnostic text from the existing host
check. It binds the result to the candidate source hash, protected fixture/test
context, execution status, return code, timeout status, stream completeness and
truncation. It changes only the repair-entry prompt and does not run another
verifier, block later tests, alter repair eligibility or modify stopping and
export behavior.

Before dispatch, classify the 19 entries label-blind: test-only versus mixed
productive response, source mutation before testing, execution-context match,
and unknowns. Run local fixtures for boundary isolation, invocation parity,
candidate/context binding, diagnostic fidelity and bounds, training-only
containment, prompt consistency, and malformed/stale receipt fallback. Decline
the arm if usable receipts are rare, repeated tests are usually mixed productive
work, host/workspace contexts commonly differ, the avoidable serial work is
small, or the earlier broad inline-feedback arm already delivered substantively
the same boundary behavior.

This finding does not displace the repair-enabled versus repair-disabled paired
replication. If repair remains useful and the local gates show meaningful
avoidable model interaction, freeze one receipt-enabled versus reference pair.

