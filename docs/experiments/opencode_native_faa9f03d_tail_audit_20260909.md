# Native-control long-tail observation

On September 9 around 13:40 UTC, the active native-control task faa9f03d
had emitted 133 step starts, 74 native reads, 66 Bash calls, and one native
write. Bash can also edit files, so this is not a count of all source changes.
The trace was updating at observation time; it was not evidence of a crash.

The last observed compaction summary described an incomplete solver, identified
a self-avoidance bug and faulty rule identification, and listed writing the
corrected implementation followed by training verification as its next steps.
It nevertheless ended with an invitation to ask for clarification if uncertain.
This is relevant to the already queued native-continuation treatment, which
tests resumption behavior. It does not establish that the treatment works.

The immutable in-flight trace and hash are preserved under
`/media/jcole75/8T/arc2026-runs/opencode_native_faa9f03d_tail_audit_20260909`.
No hidden solutions were read and no running settings or task files changed.
The task was still active; no terminal runtime, accuracy, or comparative claim
is made from this observation. The control remains frozen.

## Cost diagnosis

`TRACE_USAGE.json` sums 133 completed step records from that saved trace:
2,498,440 input tokens and 897,279 output tokens. Finish reasons are 90 tool
calls, 25 stops, and 18 length limits. The largest recorded output is 32,000
tokens. Thus an uncapped task wall does not mean every model response is
uncapped. These are completed-step counters, not complete provider billing or
final task totals.

A subsequent live `/metrics` observation is preserved in `SERVER_METRICS.json`.
It showed roughly 57% prefix-cache hits and about 97% of aggregate prefill-plus-
decode request time spent in decode. These server-wide request-duration sums
include concurrency, all control tasks and preflight; they are not additive
wall-clock durations or an isolated attribution to this task. One request was
running and none queued at observation. Prefix caching is therefore active;
the trace supports reducing repeated long generations and delayed executable
work as priorities. It does not quantify a speedup for a proposed treatment.
