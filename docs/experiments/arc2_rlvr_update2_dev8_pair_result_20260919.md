# Qwen3.8-27B RLVR update-2 matched dev8 result

The two-update adapter **failed its preregistered promotion gate**.  On the
task-disjoint eight-task/eight-output development panel, frozen base solved
**3/8** top-2 outputs and update-2 solved
**2/8**.  Task-macro official-equivalent points are the
same values because every task has one test output.

| arm | top-2 outputs | official top-2 | arm wall | outputs/hour | verified programs | no candidate |
|---|---:|---:|---:|---:|---:|---:|
| base | 3/8 | 3.0/8 | 1023.58s | 10.55 | 4/8 | 4/8 |
| update-2 | 2/8 | 2.0/8 | 1111.16s | 6.48 | 3/8 | 5/8 |

Update-2 lost one solve, took
**87.58s** more
arm wall time, and made 76 tool calls versus
72 for base.  Both arms used no-write rescue on six tasks and
entered first-candidate thinking repair on those six.  Base committed four
training-verified candidates; update-2 committed three.

Routing checks passed: the server exposed `base` and a `policy` LoRA whose
parent was `base`; every base record names `base`, and every update record
names `policy`.  A fresh host-side rescore exactly matched both saved score
files.  Generation challenges contained test inputs only.  Token totals are
unavailable for this run because native record usage objects are empty and the
server access log does not include per-request tokens.

The full launch-to-result clock was **1804s**.  After both arms
had written their records, cleanup hung because the launcher signaled a
nonexistent server process group.  Terminating only the owned vLLM API PID let
the original scorer finish; no generation artifact was altered.  Both RLVR
launchers now start vLLM with `setsid`, so their existing group cleanup is
valid.

**Decision:** freeze update-2 unpromoted.  The GH200 has moved to the prepared
16-task/17-output first-candidate thinking-repair ON/OFF comparison.
