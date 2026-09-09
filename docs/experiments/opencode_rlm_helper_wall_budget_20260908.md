# Configurable helper wall budget

Implemented for future experiments; no active or queued frozen solver uses
this change. The completed public random15 reference's four helper calls all
hit the 90-second deadline without final content. This motivates testing
delivery, not claiming that a longer call improves ARC score.

`--rlm-helper-wall-seconds` defaults to `90`, accepts a positive duration, and
accepts `none`/`uncapped` to remove the helper-specific wall deadline. A finite
task deadline still takes precedence. The helper retains its 8,192-token
output cap, two-call allowance and 24,000-character selected-context limit.
Receipts distinguish wall deadline expiry from transport-idle timeout and
record first SSE, reasoning, final content, finish reason and usage.

The initial patch introduced an incorrect 30-second idle cap. Review caught
and removed it before deployment. The transport connect/read ceiling is now
1,800 seconds, clipped to the remaining helper/task wall budget when finite.
The default call therefore retains roughly 90 seconds to receive headers or
data. No claim is made that 1,800 seconds represents useful model computation.

The persistent REPL's execution and client allowances scale with the helper
setting, avoiding the old 100/110-second guard masking a longer call. Every
cell in an RLM workspace uses this allowance (100 seconds by default).
Non-RLM workspaces retain the ordinary 10-second cell guard. With both helper
and task wall deadlines absent, the RLM cell guard is also absent: this is an
explicit experiment setting, not a new default. Native Bash/OpenCode stage
limits remain enclosing limits and must be checked in an actual delivery
test. This knob cannot override them.

A clean ablation must freeze one new runtime and compare its 90-second
control with the longer/uncapped treatment, holding the prompt, model,
panel, seed, context, output allowance and serving concurrency fixed.
The historical 50% score in 130.6 minutes is not a matched control for all
new telemetry and prompt plumbing. First measure final-answer delivery on
a small training-only smoke; use public eval for substantive score/runtime
comparison. A length exit with no final content remains a failed delivery,
even if the wall deadline was removed.

Validation reported by the implementation agent: 31 focused tests, plus
175 passed and one skipped in the broader RLM suite. Root independently
reviewed the finite/idle interaction and surrounding REPL guards and required
the corrections above. No real-model delivery result or speed gain is claimed.
