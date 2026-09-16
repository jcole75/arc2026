# Verifier-feedback handoff: measured resource decision

Decision: **park the standalone GPU arm**. Preserve the information-handoff
finding as a lower-priority engineering candidate. This follows the Pro review's
explicit resource-value gate rather than interpreting frequent retesting as a
large speed opportunity.

The first-step event audit identified 13 test-only response steps among 19
repair entries across two sealed runs. Exact tool-call IDs matched all 13 to
captured HTTP response bodies. Requests took 1.149–8.067 seconds, summing to
42.281 seconds across the two runs. The corresponding tools took 0.499 seconds
in total. These are request and tool intervals, not net wall-time savings:
requests overlap and feedback delivery could move reasoning to a different
response. Summing or dividing by concurrency would not establish a speedup.

The scan encountered 19 neighboring incomplete captures without response.body;
those errors are retained. All 13 target requests nevertheless have explicit
call-ID matches. The evidence establishes the measured cost of these requests,
not complete capture coverage for either run.

The host verifier also executes in a fresh directory populated from protected
fixtures, whereas the model's test runs in its task workspace. A matching
solver-source hash alone therefore cannot establish identical dependencies,
files or environment. This gate remains unpassed. Given the small measured
direct opportunity, do not spend a full GPU arm or a large implementation effort
proving equivalence solely for this cleanup.

Possible benefits from earlier information beyond the avoided request remain
unmeasured. They do not justify a score forecast. The broad inline-feedback
screen's earlier tie also provides no positive reason to prioritize another
feedback experiment now.

Next: finish the already-frozen repair replication, obtain its planned Pro
results adjudication, and select a mechanism with a stronger expected impact on
correct outputs per charged hour. No live solver settings changed for this audit.

Evidence: `opencode_rescue_feedback_request_cost_20260915.json`,
`opencode_rescue_first_response_audit_20260915.json`, and
`gpt6_pro_rescue_feedback_handoff_reconciliation_20260915.md`.
