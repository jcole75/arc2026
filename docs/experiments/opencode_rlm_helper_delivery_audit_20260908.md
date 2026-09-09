# Helper delivery in the uncapped full120 reference

The interim journal audit contains ten observed helper calls: nine hit the
90-second helper deadline, while one completed in 5.38 seconds. Each timeout
had zero final-content characters but 6,047–14,457 characters of partial reasoning.
The completed response contained 140 final-content characters. The JSON companion
records task identities, timestamps and source journal hashes without query labels.

This extends the earlier random15 helper audit in
`opencode_rlm_helper_delivery_20260908.json`, which found three reasoning-only
8,192-token length exits and one timeout. It is further evidence of the known
delivery problem, not a newly discovered benefit from recursive calls.

This is a real delivery limitation, not evidence of an idle server: timed-out
streams had produced reasoning. The helper implementation enforces an absolute
90-second deadline even while SSE tokens are arriving. Uncapping the root task
does not uncap helpers; the surrounding REPL also has a 100-second cell limit.
Increasing only the helper deadline would therefore leave a second cutoff.

The helper returns partial reasoning alongside its error, so these observations
do not prove that the nine calls were useless to their parents. Parent use would
need a separate trajectory audit. Their usage receipts are empty, making reported
token totals lower bounds rather than evidence of zero helper cost. Observed
helper-call wall times sum to about 815 seconds; this is not additive run latency
because tasks execute concurrently.

Preserve the ongoing reference and already frozen matched pairs. For a future
training-panel experiment, measure helper answer delivery explicitly before
attributing gains to recursion. Compare the frozen policy against a policy that
permits the existing 8,192-token generation to finish, with a compatible REPL
execution guard. Keep the root model, prompt, seed, output allowance and panel
unchanged. Record actual completed answers, partial reasoning returned, parent
use, request time, cancellation and token accounting. A faster 9B helper is a
separate factor, not a substitute for checking the deadline interaction.

Removing the wall deadline alone may still end at the 8,192-token limit without
final content, as the earlier random15 audit demonstrated. Treat that outcome as
an explicit failure of the tested policy; evaluate a supported reasoning/final
answer budget separately rather than silently reducing the root's reasoning.
The queued compaction-policy comparison remains the higher-priority efficiency
test because the prior native-context audit measured much larger summary costs.

No active generation, sandbox, prompt or model configuration was changed by this
audit. These data establish an implementation issue to test, not a score gain.
