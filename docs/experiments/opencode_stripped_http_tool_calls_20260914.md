# Stripped-prompt HTTP tool-call coverage

The [reproducible receipt](opencode_stripped_http_tool_calls_20260914.json)
scans every saved SSE response stream in the terminal stripped-prompt repeat
`opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1`. It
reconstructs streamed tool-call names and arguments, maps root sessions using
the archived task event logs, and links a helper only when its first forwarded
user message exactly matches a root `task` call's prompt. It reads no query
output labels and does not estimate a counterfactual score.

All **1,612** captured request directories were visited. Result receipts
identify 1,542 complete responses, 59 result-backed partial responses, and
11 requests lacking terminal result metadata; the latter 70 have saved partial
bodies. The event archives identify 28 root task sessions. Exact prompt
matching links two helper sessions to task `135a2760`. Together, those sessions
account for 1,608 requests: 1,585 root and 23 helper. Four requests (sequences
105, 114, 245, 307) have no session ID and remain task-unassigned. Two of the
30 panel tasks have no archived scratch/session evidence. This is request/tool
**structural** coverage, not full unique-content review of each conversation.

| Streamed tool name | Observed calls |
| --- | ---: |
| `bash` | 1,451 |
| `read` | 186 |
| `write` | 37 |
| `edit` | 12 |
| `glob` | 6 |
| `task` | 2 |
| `skill`, `grep`, `todowrite` | 0 each |

Both observed `task` calls came from root session `135a2760`, at HTTP
sequences 224 and 473. Their complete tool-call responses ended with
`finish_reason=tool_calls`, and independent first-helper requests at sequences
235 and 481 matched the respective 1,276- and 1,534-character prompts. The
copied event log shows only the first call because its tail is unclosed. The
[task-specific audit](opencode_stripped_task135_http_audit_20260914.md)
documents the failed artifact and the unusually long helper reasoning.

The event-derived 1,613 completed-tool count in the earlier receipt is a
different observation boundary: HTTP streams include calls absent from saved
stage events, while a streamed call can fail or never finish after a partial
response. These counts must not be mixed as execution totals. Zero observed
calls to `skill`, `grep`, and `todowrite` supports a **single-factor visibility
ablation** of those three tools; it does not prove zero potential value, and
common schemas may be prefix-cached. The two `task` calls show a high-cost
failure in one censored task, but the first helper found useful training
structure, so hiding `task` belongs in a separate prospective comparison.
The actionable gate remains correct outputs per charged hour, with candidate
delivery, tool latency, tokens, and lost useful helpers inspected under the
same fixed panel/model/seed/order/concurrency/clock.
