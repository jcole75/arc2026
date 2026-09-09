# Recovery coder comparison: final results

Both coder stages terminated normally on September 9. The same saved 27B
teacher handoffs were supplied to 14 eligible tasks; the excluded task counts
as zero on the original 15-task public-evaluation denominator.

| Coder | Official-equivalent top-2 | Teacher + coder completion | Points/hour |
|---|---:|---:|---:|
| 27B | 6.5/15 (43.3%) | 199.97 minutes | 1.95 |
| 9B | 2/15 (13.3%) | 109.79 minutes | 1.09 |

The 9B coder alone took 43.71 minutes. Its full teacher-inclusive pipeline
was 1.82 times faster than the matched 27B coder pipeline, but the loss in
accuracy reduced points per hour. Neither meets the joint goal.

The independently captured 9B candidates retain 3/15 top-1 and top-2, versus
2/15 in the final canonical submission. The third point was first available
9.60 minutes after coder start, or 75.69 minutes including the reused
teacher. The final capture watcher completed with zero infrastructure
failures. Candidate selection used only training fit and fixed provenance;
query scoring remained host-only. This supports preserving early candidates,
not promoting the present 9B pipeline or claiming a short full-pipeline run.

The panel has six disclosed prior collection/validation exposure IDs and is
not the untouched confirmation panel. Sidecar capture was added during this
recovery experiment and has a separate implementation receipt; it is not a
pre-registered model-only comparison. Full teacher cost is charged to both
arms even though the physical teacher run was shared. Exact artifact hashes,
terminal status and times are in the adjacent JSON.

The GH200 queue advanced automatically to the frozen 27B native-compaction
control after recovery termination. No generation settings were changed.
