# Verifier-feedback handoff: revised measured resource decision

Decision: **prepare the candidate-bound receipt and keep it behind a disabled
flag; do not displace the frozen GH200 queue yet.** The earlier decision to park
the mechanism relied on request-duration matching before message boundaries and
complete token costs had been recovered. The later label-blind audit changes
that preparation decision.

Across 19 unique repair entries in two sealed rescue-ON runs, 15 began by
rerunning `tests.py`. All 15/15 corresponding event logs show that the rerun was
the sole tool/action in its model response, with no same-response edit, write,
or explanatory text. Those feedback-acquisition responses used 385,462 input
and 16,202 output tokens, 8.33% of all model-reported repair tokens in the
audited entries. One response accounts for 15,219 output tokens, so the result
is concentrated and should be reported both with and without that case in any
future experiment design.

Exact call-ID matching recovered complete HTTP durations for 13 of those 15
requests: 1.149-8.067 seconds each and 42.281 request-seconds in total. The
requests overlapped other work, so these durations are not additive panel wall
time. The token evidence establishes meaningful serving work, not a predicted
score or elapsed-time gain.

The host verifier used the same candidate source hash in 19/19 entries. A
remote filesystem audit also found the two files actually consumed by this
training verifier, `tests.py` and `arc_data.json`, hash-identical between the
protected host fixture and retained task workspace in 19/19 entries. Both paths
used the frozen isolated execution setup and `/usr/bin/python3`; full historical
runtime equivalence remains an inference because the model-directed rerun was
not instrumented as the host invocation at execution time.

The prepared base retains at most 4,096 bytes of verbatim stdout/stderr from the
existing host check and binds it to the candidate source plus relevant training
fixture and execution identity. It does not add another verifier invocation,
does not suppress later tests, and changes the repair prompt only when the
receipt is valid. Disabled, missing, stale, changed-context, passing, timeout,
and unavailable cases fall back to the existing behavior or explicitly allow a
normal rerun. Local integration gates pass; no model inference has been run.

Next decision: after the already-dispatched transfer and task-allocation queue,
freeze one receipt-enabled versus receipt-disabled paired comparison if the
rescued policy remains the selected reference. Reject the mechanism if it does
not reduce feedback-only requests and whole-panel charged work without reducing
official top-2 correct outputs per charged hour.

Evidence: `opencode_rescue_event_boundary_audit_20260915.json`,
`opencode_rescue_feedback_request_cost_20260915.json`,
`opencode_first_candidate_receipt_base_preparation_20260915.json`,
`opencode_first_candidate_receipt_base_verification_20260915.json`, and
`gpt6_pro_rescue_feedback_handoff_reconciliation_20260915.md`.
