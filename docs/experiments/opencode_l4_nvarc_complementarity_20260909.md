# OpenCode L4 plus NVARC complementarity audit

**Audit date:** 2026-09-09  
**Scope:** host-side scoring of frozen prediction artifacts; no GPU or remote
process changes. Query solutions were read only by the scorer and no answer
grid is included in this report.

The L4 artifact adds useful complementary hits to the saved NVARC output on
the same 15-task/23-query panel. With the fixed two-slot policy
`NVARC attempt_1 + L4 attempt_1`, top-2 task-macro points rise from **3.5/15
(23.33%)** for NVARC's saved top two to **5.5/15 (36.67%)**, a **+2.0-point**
diagnostic delta. This is a partial same-panel comparison, not a complete
competition or solves-per-hour result.

## Frozen panel and provenance

The NVARC panel
[`eval_out/nvarc_random_eval15_20260907/challenges.json`](/home/jcole75/arc2026/eval_out/nvarc_random_eval15_20260907/challenges.json)
and the L4 archive's `public_challenges.json` are byte-identical. Both contain
15 tasks and 23 test queries with challenge SHA-256
`d4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0`.
The panel is historically exposed and is not an independent confirmation
panel.

NVARC is Qwen3-4B step 93000 on two independent Vast L4 workers. Its partial
merge has 18/23 prediction-ready queries. The L4 diagnostic is Qwen3.8-27B
NVFP4 on four Kaggle L4s. Its submission has all schema rows, but only 7/23
queries have independently verified solver records (`final_code`,
`training_verified`, and no record error). The other L4 rows are placeholders
and were treated as unavailable in this comparison.

## Scores

Scores use the official-equivalent task macro: each task contributes the
fraction of its test queries solved, and top-2 is the union of the two fixed
slots. Missing candidates score zero against the full 15-task denominator.

| Fixed candidate policy | Top-1 points / rate | Top-2 points / rate | Query hits top-1 / top-2 | Exact tasks top-1 / top-2 | Actual candidate queries |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVARC attempt 1 | 1.5 / 10.00% | 1.5 / 10.00% | 2/23 / 2/23 | 1 / 1 | 18/23 |
| NVARC saved top 2 | 1.5 / 10.00% | 3.5 / 23.33% | 2/23 / 4/23 | 1 / 3 | 18/23 |
| L4 attempt 1, recorded queries only | 5.5 / 36.67% | 5.5 / 36.67% | 6/23 / 6/23 | 5 / 5 | 7/23 |
| **NVARC attempt 1 + L4 attempt 1** | **1.5 / 10.00%** | **5.5 / 36.67%** | **2/23 / 6/23** | **1 / 5** | **18/23** |
| NVARC fill-only plus L4 on a proven empty NVARC slot | 1.5 / 10.00% | 3.5 / 23.33% | 2/23 / 4/23 | 1 / 3 | 18/23 |

The fill-only row is valid because provenance distinguishes NVARC's empty
merged rows from actual candidates, and the L4 record index distinguishes its
real outputs from its `[[0]]` placeholders. It makes no change here: all seven
recorded L4 queries already have both NVARC slots occupied, so the fixed
fill-only rule never inserts an L4 candidate.

## Overlap and runtime

NVARC's saved top-2 exact tasks are `aa4ec2a5`, `8f3a5a89`, and `981571dc`.
The recorded L4 attempt-1 exact tasks are `58490d8a`, `aa4ec2a5`, `db695cfb`,
`8f3a5a89`, and `981571dc`. The exact-task overlap is three tasks; query-level
top-2 overlap is 4 hits, and the descriptive union is 6 hits. These overlap
counts are an upper-bound description of the frozen candidates, not a
per-query gold-based routing rule.

NVARC took 2,601.869 seconds on two Vast L4s and scored 3.5 top-2 points,
which is 4.84 partial-panel points/hour. The L4 run took 5,871.352
startup-inclusive seconds on four Kaggle L4s and scored 5.5 points, or 3.37
partial-panel points/hour. The hardware, models, concurrency, startup costs,
coverage, and stopping conditions differ, so these rates are descriptive and
cannot be combined into a deployment throughput claim.

The reproducible machine-readable audit is
[`opencode_l4_nvarc_complementarity_20260909.json`](/home/jcole75/arc2026/docs/experiments/opencode_l4_nvarc_complementarity_20260909.json).
It records the archived L4 tarball and receipt hashes, the NVARC partial
submission and rank provenance, the panel hash, the host solution hash, and
the exact fixed-slot policies. The computation can be rerun with
[`audit_opencode_l4_nvarc_complementarity_20260909.py`](/home/jcole75/arc2026/scripts/audit_opencode_l4_nvarc_complementarity_20260909.py).

The result supports testing a complete matched NVARC-plus-L4 run. It does not
establish a full-panel L4 gain, a competition leaderboard gain, or a combined
solves-per-hour figure until both arms produce complete records under a
frozen deployment schedule.
