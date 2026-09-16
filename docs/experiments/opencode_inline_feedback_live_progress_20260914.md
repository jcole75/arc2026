# Inline training-feedback comparison: live audit

The frozen 30-task, 43-output GH200 control sealed under
`arc-c15-inline-feedback-control-20260914-v1.service` at 8/43 official top-1
and top-2 outputs, with 11/30 task groups returned, 3,604.429 charged seconds
and zero feedback events. The terminal analyzer independently matched its
plan, budget receipt, host score and stable pre/post-stop submission hashes.
The predecessor-gated treatment then acquired its `STARTED` marker and began
inference. Its [bounded first-request audit](opencode_inline_feedback_initial_payload_20260914.json)
matched all 15 first-wave tasks by first-user-message hash, irrespective of
arrival order, and found identical non-tool payloads and tool names/schemas
between the feedback control and treatment. This checks the initial model
conditions, not the later history or score. Both host-only scoring observers
are installed.
The control and treatment each have a 3,600-second startup-through-cleanup
budget after their own `STARTED` marker. These are exposed public-evaluation
development diagnostics, not Kaggle submissions.

The [first-request audit](opencode_inline_feedback_control_live_initial_payload_20260914.json)
matched tasks by the exact first user-message hash, rather than by arrival
order. In the first 120 HTTP capture folders per arm, 15 distinct initial
requests from the sealed passive-prompt reference matched 15 from the feedback
control. All eight forwarded JSON fields matched exactly on every shared
request: `max_tokens`, `messages`, `model`, `seed`, `stream`, `stream_options`,
`tool_choice`, and `tools`. The control had one additional distinct initial
request by that observation. This shows another task was prompted; it does not
by itself prove task completion, equal later continuations, or a score gain.
No query labels were used in this audit.

The sealed passive-prompt reference's `records.json` (SHA-256
`c860d88b2698285b21b912237601c635b3b808f71246981c2f41313e39cd48c1`)
contains 12 returned task groups. Eleven used at least one OpenCode `write`,
`edit`, `patch`, or `apply_patch` tool, for 24 such calls in total. Seven task
groups had at least one mutation followed by another tool event in that stage
or a later stage; 11 of the 24 calls were terminal by this coarse trace test.
Those seven are **potential feedback-consumption opportunities**, not verified
model observations: another tool may belong to the same assistant response,
and a later stage may start a separate context. The treatment's chronological
HTTP requests must show the source-hashed feedback in a subsequent natural
model request before an effect can be attributed. Bash-based file mutations
are outside this pair's mutation-tool set.

Source inspection of the **frozen pair preparation** shows this treatment
uses `LocalModelRelay._inject_inline_training_feedback`, not the separate
native JavaScript feedback plugin. On a naturally arriving model request, the
relay reads `solver.py`, requires a new source hash and an eligible preceding
`write`/`edit`/`patch`/`apply_patch` tool result, performs a training-only
check, and rewrites that pending request's tool response. It records both
original and forwarded request hashes. This distinction matters: latency is
inserted before the next request is forwarded, and a tool call without a
subsequent request has no model-facing feedback opportunity. The frozen pair
was not modified by this audit.

The same 12-group reference trace includes 12 explicit `python3 tests.py`
calls, 10 of them occurring after an eligible mutation in seven task groups.
This is an ordering count from persisted tool traces, not proof that the model
read a particular diagnostic before deciding its next action. It does show
that the baseline already obtains detailed training feedback on some paths;
the inline hook must provide earlier or materially different actionable
information, or change the net charged work, to earn replication.

The [local mechanism receipt](opencode_inline_feedback_local_cost_20260914.json)
measured six training-only fixture checks at about 0.04 seconds each on the
workstation. That does not estimate GH200 end-to-end feedback cost. The
prepared [terminal analyzer](../../scripts/analyze_opencode_inline_feedback_pair_20260914.py)
will refuse unsealed outputs and report actual charged seconds, host-scored
top-1/top-2 outputs, task contributions, score curves, distinct feedback
events, verifier seconds, and feedback characters. It has not yet produced a
terminal result. One paired seed will remain diagnostic even if favorable.

The [post-seal wire auditor](../../scripts/audit_opencode_inline_feedback_wire_20260914.py)
now checks both the request received by the capture proxy and the body it
actually forwarded upstream, validates their hashes against the capture
result, and counts first source-bound diagnostic exposures only on completed
HTTP 200 requests. It also reports incomplete/non-200 captures separately and
checks that the diagnostic is attached to an eligible mutation tool response.
Its six targeted local HTTP/audit tests passed. **It has not yet been run on
the live treatment**, so the current event counter is not an exposure count.
The terminal preflight found that the capture proxy omits a separate forwarded
hash for ordinary unrewritten requests. The auditor was corrected and tested
against that actual receipt shape before use; the corrected source was copied
to GH200 `/tmp` with a matching SHA-256. A sealed-only collector now checks
both budget services are inactive and terminal before it scans the archive,
then runs the paired score and session/call-ID exposure join. Its live-run
preflight correctly refused to proceed while treatment remained active.

To make the later Pro source-first comparison auditable, a
[bounded control-side trace sample](opencode_inline_feedback_trace_review_selection_20260914.json)
was frozen **before the treatment returned any task**. It selects the three
longest summed-stage control task groups, the shortest single-stage group, and
two hash-ranked draws from the remaining groups (six of 11 unique completed
control tasks). Selection used control task IDs, stage names and durations only;
it did not use scores or query labels. The targeted four are explicitly risk
cases, while the two draws are the outcome-independent coverage check. Raw
trace review and paired analysis remain pending. The selected six control
cases, their full persisted stage reasoning/tool traces, training-only host
feedback, actual initial system/tool contract and frozen implementation hashes
are now in the [source-first packet](pro_reviews/20260914_inline_feedback_source_batch/manifest.json).
It explicitly excludes host scores and query labels. Raw HTTP/SQLite
chronology and the treatment side still need to be joined before a complete
paired review; packet preparation alone is not semantic review.

The Pro website remains signed in and the existing review conversation shows
`6 Pro`, but the preferred browser connection rejected control during this
turn. No new packet was uploaded or submitted, and no Pro response is claimed
for this pair. Review stays pending while local evidence work continues.
An independent browser control attempt could read the existing Pro thread and
open its **Add photos & files** menu, but the resulting computer file chooser
was not exposed to that browser-control surface. It still did not attach the
packet. The model label was verified before the attempt; no prompt was sent.

The local native-continuation plugin smoke passed in an isolated sandbox with
zero GPU calls, but the local OpenCode version was 1.18.21 versus GH200's
1.18.23. It remains only a prepared alternative to the feedback follow-up,
with a remote version-matched smoke required before dispatch. A post-seal
provenance join is now prepared in
[`join_opencode_inline_feedback_exposures_20260914.py`](../../scripts/join_opencode_inline_feedback_exposures_20260914.py):
it maps completed diagnostic-bearing forwarded requests by session/call ID
to persisted task/stage traces, keeping unmatched or conflicting calls
explicit. It cannot infer model use from a later tool event.

An initial **control-side chronology check**, not a full semantic review,
found a useful caution in selected case `80a900e0`: `no_write_rescue` tool
calls 10–15 had identical command and output hashes, yet a later `write` at
call 25 produced a source recorded as immediately training-verified. A blind
six-repeat stop at that point would censor a later valid program in this
trajectory. Whether the program answered the query correctly is intentionally
withheld from this source-first finding. The case should be read in full and
compared to treatment before choosing any loop policy.

**Interim, not a score attribution:** the first two treatment task groups to
return (`38007db0` and `80a900e0`) each recorded one source-hashed `pass`
feedback event in `no_write_rescue`, but the event log alone does not prove a
completed model-facing request. Their solver stages already diverged from the
control before any feedback: matching leading native tool name+argument calls
were 2 of 6/8 and 0 of 10/9, respectively (control/treatment tool counts).
For `80a900e0`, control's rescue lasted about 1,356 seconds with 26 native
tool calls; treatment's lasted about 230 seconds with four. That timing
difference precedes the treatment's final rescue `write` and cannot be assigned
to its subsequent feedback event. The live local records are a provisional
checkpoint, not sealed evidence; the full wire and source-version join remains
necessary after cutoff.

A targeted GPT-6 Pro results adjudication is archived at
`docs/experiments/pro_reviews/20260914_passive_results_followup/response.md`.
Pro rejects attributing the passive-capture arm's +3 output difference to the
capture bank, which filled zero final slots, and recommends at most one more
mechanism-focused capture seed before shelving that policy if it again fills
none. For the frozen inline-feedback pair, Pro identifies the next natural
forwarded request containing a source-relevant diagnostic as the key exposure
boundary; mutation counts and later tool events alone cannot establish it.
The response is advisory and must be reconciled with the raw receipts.

## Sealed one-hour pair, 2026-09-14

Both arms reached their external 3,600-second cutoff and passed stable
pre/post submission and records hash checks. The control scored **8/43**
official-equivalent top-1 and top-2 outputs, with 11/30 task groups returned,
in 3,604.43 charged seconds. The inline-feedback treatment also scored
**8/43** top-1 and top-2, with 13/30 returned, in 3,603.89 seconds. Thus
the paired top-2 gain was zero; treatment returned two additional groups but
fully solved five tasks versus six for control. This one exposed seed cannot
establish equivalence or a benefit. See the [paired terminal score and task
deltas](opencode_inline_feedback_pair_terminal_20260914.json).

The treatment recorded 25 distinct verifier events on 13 task groups (14
failures, 11 passes), totaling 2.83 seconds of local verifier work and 10,547
feedback characters before model tokenization. The sealed [forwarded-request
wire audit](opencode_inline_feedback_wire_terminal_20260914.json) found nine
distinct failure diagnostics in completed upstream HTTP-200 requests, all
linked to eligible solver-source write/edit calls; repeated context copies
account for 32 diagnostic occurrences. The [record join](opencode_inline_feedback_exposure_join_terminal_20260914.json)
matched six exposures to persisted task/stage traces and left three unmatched
because unfinished task groups may lack records. The six matched exposures
belonged to three task groups; none contributed a treatment-only correct
output. Forwarding proves model exposure, not that it used the diagnostic.

**Decision:** do not promote inline feedback or attribute task-level changes
to it. The zero aggregate gain and low model-facing exposure make immediate
multi-seed replication lower priority than the prepared native-continuation
interface comparison. Retain all raw treatment evidence for later Pro
source-first review; that review has not occurred for this pair.

A bounded **results-only** follow-up was submitted to the displayed `6 Pro`
model in the existing [ChatGPT audit conversation](https://chatgpt.com/c/6aa80876-6e20-832d-b059-bba56d75819a)
at approximately 2026-09-14 21:24 UTC. It included the sealed pair totals,
exposure counts, limitations, and native-continuation gate. The new 4.4 MB
source-first trace packet could not be attached through the available browser
file picker, so Pro was explicitly told that it had **not** read those new
trajectories. This was not the full source-first audit.

The results-only Pro response finished after approximately 3m35s of displayed
work. It agreed that the 8/43 tie at essentially equal charged time does not
earn immediate feedback replication and endorsed the frozen continuation pair
as the next controlled screen. Its smallest suggested follow-up was to check
the source-version/request chronology on both wins and losses, including pass
feedback. The [full response](pro_reviews/20260914_inline_feedback_results_followup/response.md)
and [capture receipt](pro_reviews/20260914_inline_feedback_results_followup/receipt.json)
are archived locally. It did not inspect the new individual traces. This recommendation is consistent
with, but independent from, the primary's sealed score decision.

For the pass-feedback check, all **11 unique pass events** in the sealed
returned-task records had `stop_reason=validated_watch` and
`stopped_after_artifact=true` in their stage model result. None appeared in a
later completed forwarded request. That is consistent with the frozen
`--stop-on-training-pass` path: the host exited the stage after a valid
source, so a model-facing pass report would require an extra model turn. This
check covers persisted returned groups and does not resolve the three
unmatched failure exposures. It supplies no reason to restart feedback now.

The bounded discordance check also disfavors a direct feedback explanation
for the treatment's wins. Its four treatment-only correct outputs came from
`a395ee82` (one), `62593bfd` (one), and `269e22fb` (two); none of these
returned task groups has a linked failure receipt in a completed forwarded
request. The three task groups with linked failure exposures were `d35bdbdc`
(no arm-only correct output), `53fb4810`, and `7b5033c1` (the latter two
were control-only correct outputs). This is a source/request linkage check,
not a causal test: the three unlinked exposed sessions belonged to unreturned
groups, and a scheduling-mediated effect remains possible. Combined with the
terminal pass-event check above, the existing evidence does not show Pro's
proposed feedback-to-repair-to-eligible-correct-output chain. A further
feedback seed is deferred while the frozen continuation pair runs.

The [deduplicated completed-step counters](opencode_inline_feedback_completed_step_usage_terminal_20260914.json)
show 2,451,810 input and 485,031 output tokens over 11 returned control
groups, versus 4,975,617 input and 857,327 output tokens over 13 returned
treatment groups. These are **partial OpenCode event counters**, not total
provider usage: unfinished groups and interrupted turns are absent, input
counts repeated context, and reasoning tokens were not separately reported.
The larger treatment counters are consistent with more downstream work but
do not identify feedback as its cause or establish a higher charged cost.
