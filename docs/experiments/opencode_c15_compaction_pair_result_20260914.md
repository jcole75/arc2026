# Isolated default-compaction comparison

| Arm | Returned | Top-2 outputs | Official points | Charged seconds | Outputs/hour |
|---|---:|---:|---:|---:|---:|
| default | 19/30 | 13 | 10.000 | 3604.1 | 12.99 |
| matched | 14/30 | 9 | 6.500 | 3603.3 | 8.99 |

Default minus matched: **+4 correct outputs**, **+3.500 official points**.

Decision: `reject_matched_combined_route_retain_default_baseline`.

The observed combined route is rejected after losing on score, coverage, and correct outputs/hour. A future compactor-only mechanism would require a newly frozen route that does not alter resumed root decoding.
