# CodeT5-large per-task TTT on nine bank-miss tasks

Status: **complete; do not promote**.

Nine holdout tasks with no correct candidate in the frozen 177-candidate 27B
bank were adapted with 800 label-safe train-pair updates each, then decoded
from test inputs only.

| Metric | Value |
|---|---:|
| Official top-2 points | 0.0 / 9 |
| Fully solved tasks | 0 |
| Query hits | 0 / 16 |
| Wall seconds | 1318 |

This thin TTT loop is not a replacement for the full CodeT5 AIRV notebook
pipeline. It does not justify more 800-step repeats on the same nine tasks.
A different generator family (Giotto LongT5, then LLaDA once the copy
finishes) is the next coverage bet.
