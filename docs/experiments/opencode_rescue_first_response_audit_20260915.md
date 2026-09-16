# Repair-entry response audit

The previous command-text audit was useful progress but did not identify model
response boundaries. This audit retrieved the first completed step from each of
19 sealed repair-stage event logs on GH200, preserving event prefixes and their
SHA-256 hashes. No query outcomes were used for classification.

Thirteen of 19 first completed steps contain exactly one tool action, a training
test invocation, with matching tool and step-finish message IDs. Twelve commands
are plain `python3 tests.py`; one pipes the diagnostic through `head -100`.
Two other test-first tool traces have an earlier completed step with no tool
action. Thus the original 15/19 first-tool count overstates immediate first-step
exposure. The four remaining entries begin with other activity.

The 13 immediate test tools took 33–49 ms each according to tool start/end
timestamps. Avoiding Python execution alone is too small a gain to justify a
standalone GPU comparison. The plausible opportunity is eliminating the model
request that asks for already-computed feedback. Event-reported input/output
token sums are preserved in the JSON summary, but input processing may be cached
and some reasoning may move into the next response. These are not measured net
token or wall-time savings.

Next gate: verify host/workspace test-context equivalence and measure the
corresponding request intervals from HTTP captures before dispatch. Continue
preparing the bounded receipt only if these checks support meaningful avoided
serial work. The frozen rescue replication retains priority.

Evidence: `opencode_rescue_first_response_audit_20260915.json` and
`pro_reviews/20260915_rescue_feedback_handoff_source_review/first_response_events.json`.
