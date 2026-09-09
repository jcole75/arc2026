# Nonthinking random15 token-accounting audit

This read-only audit was generated at **2026-09-09 10:41:13.588 UTC** from
the completed text arm of
`opencode_rlm_nonthinking_summary_random15_20260908`. It reads usage and
structural metadata only; it does not read query labels or solutions.

The reported **4,909,266 completion tokens is correct for its stated basis**.
The archive contains 23 query rows but 15 unique task IDs. Eight task IDs
have a second query row, and the task-level usage is repeated on those rows.
Summing the first row for each task produces:

| basis | rows used | prompt | completion | total |
|---|---:|---:|---:|---:|
| first row per unique task | 15 | 23,392,483 | 4,909,266 | 28,301,749 |
| all query rows | 23 | 42,120,674 | 8,740,404 | 50,861,078 |

The second line is an invalid cost sum because it repeats task-level model
usage. The existing `reported_task_tokens()` implementation in
`scripts/observe_opencode_eval15_pair.py` explicitly deduplicates by
`task_id`, and reproducing that function returns the first line exactly.

The independent native SQLite cross-check covers 15 task databases. The
`session` token columns sum to the same 23,392,483 input, 4,909,266 output,
and 28,301,749 total tokens. Message metadata splits the totals as follows:

| native agent | messages | input | completion | total |
|---|---:|---:|---:|---:|
| build | 1,316 | 18,000,923 | 4,595,233 | 22,596,156 |
| compaction | 166 | 5,391,560 | 314,033 | 5,705,593 |
| **all persisted native messages** | **1,482** | **23,392,483** | **4,909,266** | **28,301,749** |

Therefore native compaction is included once in the 4,909,266 number, rather
than being added a second time. There are 166 compaction parts: 163 have a
`stop` finish and three have no finish. The three unfinished parts contribute
no recorded token fields. The records also declare
`interrupted_generation_tokens_included=false`, so interrupted or unreported
provider work remains outside this persisted total. The per-stage wrapper field
`context_compaction.enabled=false` does not establish that native compaction
was absent: the native SQLite message metadata separately records the 166
`agent=compaction` messages used in this split.

The helper path is an omission rather than a double count. The records have
two identical `rlm_helper_1` stage copies for task `4c7dc4dd`, one per query
row. They collapse to one helper request by task/name/start timestamp. Its
wall duration is 90.007 seconds, `max_tokens=8192`, usage is empty, final
content is empty, and the request is marked incomplete/error. The raw
`rlm_calls.jsonl` has two lifecycle events with the same start timestamp, so
they must not be counted as two independent helper calls. No helper tokens can
be recovered from this receipt; the reported total correctly leaves them out
and remains a lower bound.

The completion-only arithmetic used for the capacity thought experiment is
also correct:

| assumed completion rate | seconds for 4,909,266 tokens | hours |
|---:|---:|---:|
| 277 tokens/s | 17,722.982 | 4.9231 |
| 150 tokens/s | 32,728.440 | 9.0912 |
| 100 tokens/s | 49,092.660 | 13.6369 |

Thus the rounded **4.9 h / 9.1 h / 13.6 h** figures are arithmetically sound
for completion tokens only. They are not a measured L4 throughput result.
Do not divide the combined prompt-plus-completion total by a decode rate:
prefill has different throughput, and cached prefixes may avoid repeated
processing. An end-to-end projection needs separately measured prefill/cache,
decode, tool execution and scheduling costs.

The source records are
`/media/jcole75/8T/arc2026-runs/opencode_rlm_nonthinking_summary_random15_20260908/text/pilot/records.json`
(`915ea31797317aa370562674e6350fd5e0b055e5a2494b46dc2acf7d52f527d4`) and
the 15 SQLite files at
`.../text/pilot/scratch/scratch_*/.local/share/opencode/opencode.db`. The
machine-readable companion records the exact sums, agent split, helper
omission, and arithmetic.
