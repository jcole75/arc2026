# Native continuation: pre-seal bounded Pro review selection

Frozen while control was running and treatment remained queued on
2026-09-14. This is a selection rule, not a completed semantic review.
The fixed public30/43 panel challenge SHA-256 is
`c7a1b2cf1fd892f1005de789a5e36a2e902f3314cb886fb37f2400b3fc8e14f2`;
the control `PLAN.json` SHA-256 is
`f844a9dd0842530b3d7ec884be1d31651fbb76a51876717a227bfcdf94cd2931`.

The two outcome-independent task IDs are the two lowest SHA-256 ranks of
`native-continue-pro-audit-20260914-v1:<task_id>` over the frozen 30 IDs:
`269e22fb` and `7b0280bc`, in that order. Examine the same task in both
arms. These IDs were selected without reading this pair's scores or traces;
they belong to an exposed panel and are not an independent validation set.
If an ID has no complete trajectory, record the missing or censored evidence
instead of silently replacing it. Additional complete cases may be labeled
supplements rather than calling them part of the random draw.

After both runs seal, select approximately four mechanism/risk cases by
predeclared rules: (1) the first task with an exact treatment replacement
linked to a persisted marked part, paired to control; (2) the task with the
longest post-replacement occupation, or if no replacement, the longest
unmodified-source occupation; (3) the task with the largest absolute paired
top-2 output difference, ties by task ID; and (4) one task with a capture,
process, verification, or publication error, ties by earliest event time.
Deduplicate overlaps transparently and use the next eligible case by the
same rule. If no eligible case exists, report the gap rather than inventing
one. Outcome-aware case (3) is for mechanism/risk analysis, not an unbiased
effect estimate.

For each selected case, inventory run/task/stage/root/helper requests,
errors and incomplete tails; preserve exact duplicate mappings. Review
actual prompts and tools, chronological raw content, source versions,
verifier evidence, hook journal, persisted SQLite part and forwarded request.
The first Pro submission should withhold prior reviewer narratives and
aggregate outcome interpretation. The results adjudication follows only
after the source-first response, with measured score-time and full-clock
data. Save packet, hashes, displayed `6 Pro` model, conversation URL,
response and known usage. If the pair has no real hook exposure or a result
that could change allocation, a full semantic review may be deferred with
that reason recorded; the structural wire/storage audit remains mandatory.
