# Stripped-prompt long-response census

The [reproducible host-only receipt](opencode_stripped_long_responses_20260914.json)
joins all 1,612 saved HTTP response metrics from the terminal stripped-prompt
repeat with its local `HOST_SCORE.json`. The generator is
[`scripts/report_opencode_stripped_long_responses_20260914.py`](../../scripts/report_opencode_stripped_long_responses_20260914.py).
Query labels never entered the solver, and this retrospective receipt must not
be used to train or drive a prospective task scheduler.

There were **28 responses with `finish_reason=length` across 19 tasks**. Their
recorded request durations sum to 19,863.615 seconds. This is about 40% of the
49,666.816 seconds summed over all saved request durations, but requests
overlap under concurrency: neither sum is GH200 wall time or time that a cutoff
would recover. Another 34 responses lack a terminal finish reason; partial
tails are audit gaps.

| Retrospective group | Panel tasks | Returned tasks | Correct top-2 outputs |
| --- | ---: | ---: | ---: |
| At least one length response | 19 | 8 | 5 |
| No observed length response | 11 | 4 | 3 |

The second group includes tasks with no archived requests and censored tasks,
so these rows are **not** a comparison of task difficulty or estimated cutoff
benefit. Four correct-output tasks had a length response **before a later
completed `solver.py` write** in their copied event archives:

| Task | Length HTTP sequence; response ended (Unix seconds) | First subsequent completed write (Unix seconds) | Correct top-2 outputs |
| --- | --- | --- | ---: |
| `38007db0` | 59; 1789354132.481 | 1789356525.219 | 2 |
| `136b0064` | 39; 1789354146.087 | 1789354290.868 | 1 |
| `247ef758` | 74; 1789354230.251 | 1789354329.694 | 1 |
| `d35bdbdc` | 68; 1789354193.171 | 1789354524.764 | 1 |

The event evidence is under the sealed archive's `scratch_first15` trees; the
HTTP sequences and durations are in the linked JSON receipt. The archived
`solver.py` and host score confirm a returned solution, but these observations
do **not** prove the length response was necessary. They do show that a rule
which abandons every task at its first length response would discard paths
that later yielded five correct outputs in this run.

The strongest negative signal is repeated length responses in censored tasks:
`7666fa5d`, `62593bfd`, and `135a2760` each had three, totaling 2,298,
2,284, and 2,107 overlapping-request seconds per task. The [task 135 audit](opencode_stripped_task135_http_audit_20260914.md)
found two read-only helpers and no useful final artifact. The next bounded
experiment should target **repeated no-write/no-candidate cycles**, preserving
the first long reasoning response and any verified candidate. Compare that
policy prospectively with the frozen control under the same 30-task panel,
model, serving engine, seed/order, c15 concurrency and startup-inclusive clock.
Measure score-time, candidate delivery, lost late writes, and helper costs.
Do not promote a cap from this retrospective census alone.
