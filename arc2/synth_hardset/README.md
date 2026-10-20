<!--
Author: Claude Opus 5.5 Medium
Date: 19-October-2026
PURPOSE: How to use arc2/synth_hardset, the synthetic task generators modelled on the ARC-AGI-2
  public-eval "hard set" (arc.markbarney.net/arc2/hard-set). Carries out
  arc-explainer docs/2026-10-19-arc2-hard-set-synthetic-data-plan.md (written by Claude Fable 5.1).
SRP/DRY check: Pass - points at the modules; results live in RESULTS.md.
-->

# Hard-set synthetic tasks (ARC-AGI-2)

Generators for task families modelled on the public-eval puzzles that no logged model attempt has
solved, or only one or two have. Each family has a solver, and the solver must reproduce every train
and test pair of the real puzzle before the family may generate anything (the gate). Nothing in the
public eval is ever trained on; every generated task is screened against it.

## Families

| Family | Modelled on | Gate | Trap dial |
|---|---|---|---|
| `marble_maze` | 88e364bc | all 5 pairs | corner-squeeze physics on in half the tasks, off in the other half; a train pair always shows which, and every test pair depends on it |
| `torn_picture` | 269e22fb | all 7 pairs | `novel_view`: the test answer is in a turn/flip no train output used; the answer is never a copy of a train output |
| `spiral` | da515329 | all 4 pairs | `novel_k`: the test plus has an arm length no train pair shows, as in the real test |
| `repair_lines` | 7b80bb43 | all 3 pairs | decoys: open gaps with no piece, pieces hanging from unbroken line, loose pieces; "fill every gap" is always wrong somewhere |
| `jigsaw` | 446ef5d2 | all 4 pairs | `multi_fit`: the frame alone admits several assemblies of the test picture; only continuing its lines decides |
| `corridors` | 9bbf930d | all 4 pairs | a released marble always turns somewhere, so "roll to the row's end" fails; the stop-in-a-closed-corridor clause is shown in train whenever the test needs it |
| `spill` | b9e38dc0 (Jack's atlas) | all 4 pairs | shadows from stray objects, and nozzle slopes where a 45-degree cone is wrong; whichever the test needs, a train pair shows |
| `onion_rooms` | 13e47133 | all 5 pairs | `late_tell`: the first train pair cannot tell "restart the colour list" from "deepest colour to the middle"; a later pair does |

What the gate settled that the plain-language notes left open:

- **Marble maze:** a slanted marble stops when *either* side-step is a wall (not only when both are);
  only walls count for that squeeze, not other marbles. Only one of the five real pairs separates
  "either" from "both". The room a marble is in is the single wall colour around its region.
- **Onion rooms:** ring depth is the king-move distance to the nearest cell outside the room
  (counting corners); four-neighbour distance fails three pairs. "Clamp" fails every pair.
- **Spiral** (note was only 'read'; now coded): four clockwise arms; after the first turn each corner is
  a long run (2, 6, 10, ...), a jog of k-2 cells outward, then k cells on; k = 1 is the one exception.
  Generated only for k = 1..4, the sizes the real puzzle confirms.
- **Repair the lines** (note was only 'read'; now coded): a three-cell gap is mended only when a two-cell
  slanted piece hangs from the cell at one end of the gap and leans toward it; all loose pieces are swept.
  A short stub sticking out of a line is still line when the line carries on past a gap. Only the
  three-cell size the real puzzle shows is generated.
- **Jigsaw** (note was only 'read'; now coded): the marked piece stays put; the picture's outer ring is all
  the frame colour (the commonest colour on piece edges); touching pieces split into the fewest
  rectangles; among frame-valid assemblies the answer is the smoothest (fewest colour breaks between
  neighbours). The second real test admits six frame-valid assemblies; smoothest picks the right one.
- **Marble corridors** (note was only 'read'; now coded): a marble whose corridor sits between two bars of
  one colour rolls right, turns to the one open side when blocked, and stops at the edge, at a fork or
  dead end, or when blocked while running up or down inside a corridor that was not released.
- **Spill** (one of Jack's four never-solved; no note existed): the colour floods its container, pours out of
  the open side and fans out with edges that continue the mouth's wall slope; stray objects shadow
  everything straight downstream of them; walls block but cast no shadow.
- **Torn picture:** the master is read from the first train output; every piece has exactly one
  placement over the eight views and the two colour assignments.

Waiting list (no generator until a solver passes the gate; `partial` notes never drive one):
`families/__init__.py` `WAITING`.

## Use

```bash
python3 -m arc2.synth_hardset.gate                      # gate table; exit 1 if any family fails
python3 -m arc2.synth_hardset.leakage                   # eval index self-check
python3 -m arc2.synth_hardset.build --name hs_v1 --per-family 3000 --seed 1
python3 -m arc2.synth_hardset.mix --set hs_v1 --families marble_maze --per-family 1500 --seed 1 --label mm_s1
bash arc2/synth_hardset/run_arm.sh mm_s1 1              # on the Spark: fine-tune, then the ruler
```

Generated sets go to `/Volumes/Samsung 9100 SSD/kaggle/arc2-synth/<set>/`; the build refuses any
other location and stops if the SSD is not mounted. Layout (mirrors Jack's rebuilt NVARC corpus):
`tasks/<family>/*.json`, `tasks/tasks.jsonl.gz`, `nvarc_chat/rows.jsonl.gz` (`puzzle_name`,
`messages`; eight safe augmentations per test pair), `metadata/provenance.jsonl.gz`,
`sft/{train,val}.jsonl`, `manifest.json`, `leakage_report.json`.

## Leakage check

Every grid of every generated task is compared with every grid of the 120 public-eval tasks:
exact match under any turn/flip and colour relabelling; near match (same shape under a turn/flip,
drawn cells overlapping at least 90%); and the plan's task-level test (same multiset of grid shapes and
colour counts). Any hit rejects the task; counts per family are in each manifest.

## The ruler

`ruler.py`: the 4B grid model (optionally with an adapter) on all 120 eval tasks, eight turn/flip views
decoded greedily, the two most-voted answers as the two attempts, official two-attempt union scoring.
Reported as the 18 hard-set puzzles, the other 102, and Jack's four atlas extras. No test-time
training, so it measures what the data put into the weights. Three seeds per arm; see RESULTS.md.
