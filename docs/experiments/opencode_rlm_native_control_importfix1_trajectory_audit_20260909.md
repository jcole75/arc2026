# Native-control trajectory audit

As of 2026-09-09T11:34:39.993719Z, I audited two completed task streams from the GH200 run
opencode_rlm_27b_native_continue_control_random15_20260909_importfix1:

- db695cfb
- 8e5c0c38

The remote records snapshot was
/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_27b_native_continue_control_random15_20260909_importfix1/text/pilot/records.json,
SHA-256 120016bf240f0a0700ac38f5d50303ea7626f910e9740da1783412f343ed89b3.
It contained 13 rows for 9 unique tasks. All 9 unique tasks had source_written=true,
training_ok_final=true, stopped_after_artifact=true, stop_reason=validated_watch,
and timed_out=false. The -15 model return code therefore accompanies the
validated-watch artifact stop; it is not treated as an external timeout.

Only metadata, source hashes/sizes, verifier snapshot flags/timestamps, tool names,
usage counters, and event timestamps were read. Query inputs/outputs, host scores,
raw model text, raw source, verifier stdout, and capture-module files were excluded.

## Timing evidence

For db695cfb (one record row, 409.99-second stage), the first explicit
solver.py write tool event was tool 9 at 395.202 seconds. The first training-only
passing snapshot was at 409.777 seconds, 14.575 seconds later. The preceding
snapshot at 1.133 seconds was not training-only and did not pass. The task used
5 bash, 3 read, and 1 write tool calls, with 124,735 reported tokens and no helper
calls.

For 8e5c0c38 (two duplicate record rows for one task, 1,642.56-second stage),
the first explicit solver.py write was tool 28 at 1,614.151 seconds (98.27% of
stage time). A non-passing verifier snapshot occurred at 1,629.452 seconds, and
the first training-only passing snapshot occurred at 1,642.312 seconds, 28.161
seconds after the first write. It used 18 bash, 10 read, 1 write, and 1 edit call,
with 577,693 reported tokens and no helper calls.

The second task also has two model-step intervals with no tool_use event:
335.991–913.680 seconds (577.689 seconds) and 965.916–1,454.368 seconds
(488.452 seconds). Together they account for 1,066.141 seconds, 64.91% of the
stage. This is a timing signal only; reported reasoning tokens are zero and no
raw model text was inspected, so it cannot establish what the model was doing.

Both selected tasks have identical initial/final solver-source hashes within their
records. The event evidence supports “late explicit source write followed quickly
by verifier pass,” especially for 8e5c0c38; it does not prove that no earlier
hypothesis existed, because the source snapshot journal is empty and the initial
source field may reflect harness state rather than the first model write. The
safe next test is an early-runnable-artifact intervention with the same panel and
budgets, scored host-side only; this audit does not establish a score or causal
effect.
