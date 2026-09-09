# NVARC teacher/proposal six-way batching probe

Started 2026-09-09 on the local RTX3090 after the c1 graph probe ended successfully. The c1 graph-configured comparison showed only 1.023648x generation speedup; this follow-up checks whether throughput and proposal width change the conclusion.

The same frozen BF16 NVARC4B checkpoint, trained rank64 support-only teacher, rank8 diffusion proposal and six prompt variants are used. No evaluation query output is read. These are six simultaneous support-context/color variants of one task with one shared teacher adapter; this does not emulate six independent task-specific TTT adapters.

Widths 1, 2, 4 each receive one unmeasured full batch warmup, then two measured batches in order 1,2,4,4,2,1. All widths run in the same resident engine. Graph shapes cover batches 1 through 6 and widths 1,2,4. KV block pages are disjoint per sequence. Complete output arrays, EOS/cap status, per-sequence forward counts, per-generation wall time, graph hits and misses are retained. A capped or non-EOS output is inconclusive. Exactness is compared against the first same-batch AR output, not labels. Runtime source remains unchanged.

Run: `/media/jcole75/8T/arc2026-runs/nvarc_uno_teacher_proposal_batch_probe_20260909`.
Script: `scripts/run_nvarc_uno_teacher_proposal_batch_probe_20260909.py`.
Unit: `arc-nvarc-uno-teacher-proposal-batch-probe-20260909.service`.

This is a generation component diagnostic. It cannot establish ARC score, original HF probability equivalence, actual threshold-DFS compatibility, TTT/rescoring speed, end-to-end NVARC benefit or four-L4 competition throughput. A 1.024x improvement confined to decoding, at the previously profiled 44.6% decode share, would imply only about 1.01x total speed under those specific timings; it is not a measured pipeline result.

## Completed result

All 36 measured sequences match the same-batch AR reference exactly through EOS (598 tokens), with no cap hits. All 2928 measured graph calls hit; none fell back.

| Width | Total measured generation seconds (two batches) | AR time / treatment time |
|---|---:|---:|
| 1 | 27.660691 | 1.000000x |
| 2 | 31.102719 | 0.889334x |
| 4 | 23.954272 | 1.154729x |

Width4 is worth retaining for an actual DFS integration test; width2 does not improve throughput. This remains three distinct outputs from six variants of one teacher task. The same engine and reference output are reused across repetitions; no independent accuracy estimate or end-to-end speedup is implied.
