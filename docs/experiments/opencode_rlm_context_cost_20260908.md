# RLM native context-cost audit — 8 September 2026

The finished uncapped random15 run spends a substantial share of its recorded model work summarizing its own context. Native OpenCode databases contain **111 automatic compaction events** across 15 tasks. Summarization accounts for **1,033,851 output tokens (28.73% of recorded root output)** and **27.31% of summed model-message wall time**. This identifies an optimization target; it does not demonstrate a 27% end-to-end speedup.

| Native request role | Messages | Input tokens | Output tokens | Summed message wall time |
| --- | ---: | ---: | ---: | ---: |
| Solver | 484 | 9,591,520 | 2,565,243 | 32,766.155 s |
| Context compaction | 111 | 3,076,572 | 1,033,851 | 12,310.938 s |

Eleven solver messages and four compaction messages have missing token counters. These are lower bounds, and helper requests are accounted separately in their journals. The native `reasoning` token field is zero; this does **not** imply reasoning was disabled. The persisted parts contain 7,873,368 reasoning characters. The audit retains the input/output fields as recorded rather than inferring a new tokenizer count.

The longest task (`7b3084d4`, 8,552.34 seconds) has 25 compaction events, 325,493 summarization output tokens and 2,977.3 seconds of measured summarization request time. It re-reads `solver.py` ten times, `tests.py` seven times and `arc_data.json` four times. The next-longest task has 23 compactions. Repeated reads and summaries show recurring context reconstruction; they do not by themselves prove every repetition is unnecessary.

This diagnosis uses recorded task timing, native request roles, token fields and tool metadata. It does not use query correctness or output labels to select a policy. All records for the same task are deduplicated, and database reads are restricted to session IDs recorded in that task's execution. The source records SHA256 is included in the [machine-readable audit](/home/jcole75/arc2026/docs/experiments/opencode_rlm_context_cost_20260908.json). The reproducible reader is [audit_rlm_context_cost.py](/home/jcole75/arc2026/scripts/audit_rlm_context_cost.py). A regression test verifies multi-query deduplication, unrelated-session exclusion, timing and incomplete-token accounting.

## Next experiment

First verify, with native OpenCode and a synthetic HTTP model, that the compaction agent can use a different model configuration without altering the main solver's xhigh reasoning or 32,768-token output allowance. OpenCode documents a configurable hidden compaction agent and provider-specific agent options, but actual provider payload behavior must be measured in our installed binary: [official agent configuration](https://opencode.ai/docs/agents/#additional).

Then compare the current summarizer against a concise, non-reasoning summarizer on the same 27B model, using a matched public-training panel and seed. Preserve the actual reasoning, REPL state and training verification in the solver. Report summary fidelity failures, final official-equivalent scores, immutable score-versus-time checkpoints, solver and summary token totals, startup time and generation time. Only after that comparison consider a 9B summarizer or a larger context window, one factor at a time. The current full120 and queued text/vision comparison retain their frozen summarizer policy.

The same audit exposed a concrete visual-treatment bug: after compaction removes the original task prompt, the initial image marker may be gone. That wiring issue was fixed before vision inference, independently of this proposed efficiency treatment. The corrected relay preserves the supplied images across summaries while excluding helper calls. See the [vision comparison amendment](/home/jcole75/arc2026/docs/experiments/opencode_rlm_vision_pair_20260908.md).

## Interpretation limits

Summed message time overlaps across concurrent tasks and includes serving wait. It is not the run's 143.94-minute wall clock or GPU compute time. Removing summaries entirely would also change context behavior and can create overflow; it is not a valid baseline. Even eliminating all measured summarization time from the longest task would not by itself establish the half-time goal. The proposed change still needs an actual matched run and a separate public-evaluation confirmation.

## Helper delivery audit

The same completed random15 reference used four optional helper calls across three tasks. **None delivered final content**: three exhausted 8,192 output tokens with `finish_reason=length`, while one timed out at 90.008 seconds. All four returned partial reasoning, which the root could read; therefore they were not necessarily devoid of useful information. The three metered calls consumed 24,576 completion tokens; the timed-out call has no complete usage receipt. These calls should not be treated as successful helper answers or evidence for an effective 27B-helper architecture.

The fixed reference is unchanged. Before evaluating 9B helpers, validate answer delivery under the helper allowance, record both partial reasoning and delivered answers, and compare helper policy changes separately from model-size changes. Increasing helper time would also require changing the current 100-second REPL cell limit; changing only the HTTP timeout would still truncate the call. A reasoning budget that reserves final-answer room is another explicit treatment, already exposed by the helper configuration, but needs actual server-level verification.

The query-correctness-free audit and content hashes are in `opencode_rlm_helper_delivery_20260908.json`, generated by `scripts/audit_rlm_helper_delivery.py`. Two tests cover multi-query deduplication, incomplete usage and conflicting evidence. Root/compaction overhead is much larger than this small helper sample, so cheaper context summaries remain the first efficiency treatment.

## Native transport and server admission

A direct inspection of frozen random15 HTTP captures588–599 shows native solver and compaction requests with `max_tokens=32000`, despite their configured32,768model output limit. Those native requests have no explicit`reasoning_effort` field. The saved teacher chat template resolves an omitted effort to`xhigh` when thinking is enabled or unspecified; the template SHA256 is`12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce`. Thus the current solver uses the model template's default reasoning policy, and the summary treatment explicitly disables thinking only for compaction.

The scoped native SQLite audit found45of111compaction messages with input counts above32,768(max56,647), and32of484solver messages above that threshold(max47,858). A server admission context of65,536 is not sufficient for all observed prompt-plus-requested-output combinations. The original reference server admitted262,144tokens even though OpenCode's working context was65,536. Before either queued comparison began inference, their server admission limits were restored to262,144; the root working context, prompts and output configuration were unchanged. This preserves room for occasional native context overshoot and visual tokens rather than silently reducing requested reasoning output.

## Candidate timing and exploratory-code qualification

A separate training-watch audit of the completed random15 reference found that all 15 tasks stopped through `validated_watch`. The largest task-duration-minus-first-training-pass interval was 2.576 seconds; because the task clock begins before the stage clock, this is an upper bound including setup overhead, not an exact publication latency. Termination after a detected training pass is already prompt.

The median first non-stub `solver.py` validation occurred at 1,981.634 seconds (33.03 minutes). The median per-task fraction of elapsed time before that event was 99.69%; eight tasks had only one non-stub source version validated. On the two longest tasks, the canonical solver did not appear until 8,550.328 and 6,550.258 seconds. These are training-validator observation times, not exact write times or publicly available query prediction times.

**This does not mean there was no earlier executable reasoning.** Direct inspection of the longest task (`7b3084d4`, selected by duration without consulting query correctness) found 107 tool calls, including many standalone Python experiments. Its persistent REPL journal contains seven cells; its native run has one segment, so the evidence does not show REPL loss caused by a process restart. Several later shell experiments rebuild the same object extraction and repeatedly inspect the training-data schema. Observed mistakes include treating training-pair dictionaries as tuples, an incorrect two-dimensional slice in an early quadrant diagnostic, and a helper call missing its required context argument. These are candidate targets for better retained state and summary fidelity, not evidence that all pre-code computation was wasted.

The source-timing reader is `scripts/audit_rlm_candidate_timing.py`; its hash-bound output is `opencode_rlm_candidate_timing_20260908.json`. Two tests cover multi-query deduplication, exclusion of the exact seeded stub, and missing-pass accounting. The existing early-source collector cannot create early query answers for a program that has not yet been written. A future treatment should test an earlier reusable hypothesis or pseudocode-to-code handoff and preserve verified observations separately from unverified hypotheses. It must retain training-only feedback and avoid silently forcing a small reasoning ceiling.

A small helper-interface correction is implemented for future bundles: `llm_query(question)` now accepts a self-contained question, with optional separate context, instead of raising a missing-argument error. This directly addresses tool call 87 in the inspected long trajectory. Input-size checks, endpoint restrictions, host/helper call budgets, timing, and journal capture remain in force; 26 helper/integration tests passed. The active full120 and already-frozen vision/summary bundles retain their original helper code so their comparison settings do not change.

## Future helper stream integrity (2026-09-08)

The workspace helper implementation now rejects an EOF that lacks either the
SSE terminal marker or a finish reason. Previously such a partial stream could
return `error=None`. Partial text/reasoning is still retained and the call still
consumes its slot; the receipt marks response and usage completeness separately.
A normal `length` finish remains a complete transport response but is not a
complete delivered answer. `complete_answer_delivered` requires a normal stop
and nonempty final content. These changes alter no sampling or token allowance.

The helper and RLM integration tests pass (29 tests), including missing marker,
missing finish reason, and reasoning-only token exhaustion. This is future
workspace code only: the active full120 and the frozen vision/summary bundles
retain their original helper code for comparison integrity.
