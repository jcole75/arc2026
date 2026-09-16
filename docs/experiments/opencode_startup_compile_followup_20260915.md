# Startup compilation follow-up

During the final frozen repair-disabled replication, the live server
`arc-c15-onoff-s16-b` loaded model weights in 6.743 seconds and reported
`torch.compile took 143.90 s in total` at 2026-09-15 11:30:22 UTC. Its graph
compile range was (1, 32768). Logs then showed saved compiled artifacts.

This is evidence of compilation cost in this particular startup, not evidence
that the whole duration can be eliminated or that Kaggle has the same cost.
The startup clock already charges it. Preserve the current run and frozen
configuration; do not introduce cache reuse mid-comparison.

After the replication, inspect container mount/cache persistence and compare
matching server identities across prior startups. If compatible cache artifacts
can be included in the offline deployment, test a cold versus prepared-cache
startup using identical model, engine build, hardware and shape settings. Charge
cache loading, disk size, preparation where applicable, and cleanup. Kernel
compatibility and portability to four L4s require direct evidence. Do not use
GH200 compiled artifacts as presumed portable L4 artifacts.

This is a bounded deployment candidate motivated by measured startup overhead.
It is not a promoted speedup and does not replace the upcoming Pro adjudication.

## Four-container follow-up

All four frozen replication containers repeat compilation. Engine summaries
report 154.06, 152.19, 153.04 and 154.78 seconds of compilation, with total engine
initialization 204.54, 202.62, 203.37 and 205.19 seconds. Docker mount inspection
shows only the read-only model directory in every container; no shared compiler
cache mount is present. These data are preserved in
`opencode_replication_compile_cost_20260915.json`.

Even eliminating all 154.78 seconds of the largest observed compilation would
recover only 4.30% of a one-hour budget or 0.36% of a 12-hour budget with one
startup. Actual cache reuse retains loading/validation overhead and may not
remove all compilation. Prioritize this for iteration convenience after the
frozen pair, not as a primary route to the competition score goal.
