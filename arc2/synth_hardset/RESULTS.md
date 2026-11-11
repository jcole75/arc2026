<!--
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: Results note for the hard-set synthetic families (plan: arc-explainer
  docs/2026-10-19-arc2-hard-set-synthetic-data-plan.md, section 5 item 3). Per family and per seed,
  the ruler's two numbers and a keep / scale / drop call. Updated as runs land; nothing here is
  estimated - an empty cell means the run has not finished.
SRP/DRY check: Pass - numbers come from results/*.json written by ruler.py on the Spark.
-->

# Hard-set synthetic families: results

## The ruler (fixed before any run)

`ruler.py`: NVARC's 4B grid model (`sorokin/qwen3_4b_grids15_sft139`), with or without a LoRA adapter,
on all 120 public-eval tasks. Each test input is decoded greedily twice, as given (attempt 1) and
transposed then mapped back (attempt 2); official two-attempt union scoring. No test-time training,
so it reads what the training data put into the weights. (First written with eight views and voting;
changed before any number was recorded because eight views took about two hours per pass on the GB10,
which would have capped the loop at a handful of arms a day.)

Reported as task scores summed: **hard 18** (the hard-set puzzles; never trained on), **other 102**
(regression guard), **Jack's 4** (his atlas extras, inside the 102), plus an in-family check on 150
held-out generated tasks (50 per family in wave 1) so "learned nothing" and "learned the family but
did not transfer" can be told apart.

Arms. **Control**: LoRA (rank 256, lr 1e-4, length 8192, 8 rows a step) for 120 steps on the official
ARC-AGI-2 training replay (1,004 rows from 988 tasks after the leakage check drops 12): one pass.
**Family arms**: the same replay plus exactly 960 generated rows, for 120 + 120 = 240 steps, so they
also make one pass over the replay and one over the generated rows. Replay exposure is therefore the
same in every arm; the family arms get the extra steps their extra rows need, which is part of what
they add. (A first queue ran every arm at equal steps, which would have starved the family arms of
replay; it was stopped before any arm finished.)

Seeds: three per arm. A seed changes training order, LoRA initialisation and which rows the mixer
draws; the generated sets themselves are fixed, so the spread is run-to-run, not data-to-data. With
eighteen hard puzzles and a zero base, a one-task move counts only if all three seeds show it.

Attempts: the two views often decode to the same grid, in which case that test case really had one
attempt. Each result records how many test cases had two distinct attempts; it is reported below.

## Hypotheses, written before the runs

The findings page says the hard set fails on execution, not on finding the rule. If that is right:

- **Marble maze, spiral, onion rooms, corridors, repair lines, spill**: exact long execution of a
  stated rule. Training on many verified instances should raise in-family accuracy sharply; transfer
  to the real puzzle needs the 4B to have learned the physics, not the look. Expect in-family gains
  first; any hard-18 movement would be on 88e364bc, da515329, 13e47133, 9bbf930d, 7b80bb43.
- **Torn picture, jigsaw**: the secret spans all examples (one master; pieces fit together). Without
  test-time training the 4B reads each example; these test whether training teaches cross-example
  reading. Lowest prior of the set.
- **Other 102**: should not drop. A drop means the family rows crowd out general skill at this mix.

## Wave 1 (19-Oct-2026): control vs three checked families (hs_v1, 320 rows per family)

| Arm | Seed | Hard 18 | Other 102 | Jack's 4 | In-family (mm / tp / or of 50) |
|---|---|---|---|---|---|
| base (no fine-tune) | - | 0 | 10 | 0 | not run (no adapter) |

Two-distinct-attempt count for the base model: re-run queued after wave 1 (the first base pass predates the counter).
| control | 1 | | | | |
| control | 2 | | | | |
| control | 3 | | | | |
| all three | 1 | | | | |
| all three | 2 | | | | |
| all three | 3 | | | | |

## Wave 2 (queued behind wave 1): control vs all eight families (hs_v2 + hs_v3 + hs_v4, 120 rows each)

Same control as wave 1. In-family check: 20 held-out tasks per family.

| Arm | Seed | Hard 18 | Other 102 | Jack's 4 | In-family (of 20 each) |
|---|---|---|---|---|---|
| all eight | 1 | | | | |
| all eight | 2 | | | | |
| all eight | 3 | | | | |

## Wave 3 (queued behind wave 2): one family at a time (960 rows each), three seeds

The five long-execution families. Reordered or cut once waves 1 and 2 have read.

| Arm | Seed | Hard 18 | Other 102 | Jack's 4 | In-family (of 20 each) |
|---|---|---|---|---|---|
| marble maze only | 1 | | | | |
| marble maze only | 2 | | | | |
| marble maze only | 3 | | | | |
| spiral only | 1 | | | | |
| spiral only | 2 | | | | |
| spiral only | 3 | | | | |
| onion rooms only | 1 | | | | |
| onion rooms only | 2 | | | | |
| onion rooms only | 3 | | | | |
| corridors only | 1 | | | | |
| corridors only | 2 | | | | |
| corridors only | 3 | | | | |
| repair lines only | 1 | | | | |
| repair lines only | 2 | | | | |
| repair lines only | 3 | | | | |

## Generated sets on the SSD

`/Volumes/Samsung 9100 SSD/kaggle/arc2-synth/` (manifest.json and leakage_report.json in each):

| Set | Families | Tasks kept | Leakage rejects |
|---|---|---|---|
| hs_v1 | marble maze, torn picture, onion rooms | 8,617 | 7 |
| hs_v2 | the same three plus spiral | 10,567 | 29 |
| hs_v3 | repair lines, jigsaw | 5,379 | 8 |
| hs_v4 | corridors, spill | 5,984 | 14 |

## Decisions

None yet; each family gets keep / scale / drop after three seeds.
