# BARC induction AIRV8 on ARC 1.5 hard10

This follow-up tests the user's two changes: geometric AIRV in place of temperature sampling, and retaining partially verified programs for the two output slots. It uses the same pinned BARC Potpourri 8B model, challenge files, ten task IDs, upstream prompt format, and sandbox as the [64-sample baseline](barc_arc15_hard10_20260912.md).

The later [AIRV64 experiment](barc_airv64_arc15_hard10_20260912.md) matches the baseline's 64 candidates per task by adding color permutations. Use that result for a candidate-count-matched comparison; this eight-candidate pilot is a throughput and validity check.

The eight views are the repository's `GEOM_TRANSFORMS` in declared order: identity, 90/180/270-degree rotations, horizontal/vertical mirrors, and the two diagonal mirrors. Each view transforms the entire task: all training inputs, all training outputs, and the unlabeled test input. The model produces one program per view with greedy decoding (`temperature=0`), capped at 1,536 new tokens. This yields eight model outputs per task versus 64 for the temperature-sampling baseline. It is a test of output efficiency, not an equal-output-budget accuracy comparison. No color permutation is included.

Programs execute in the same isolated BARC sandbox against the *transformed* training pairs. A valid test prediction is inverse-transformed to original coordinates. Distinct predictions are ranked by exact training-pair count, correct training-output shapes, sum of per-pair cell accuracy, number of supporting views at the same best training rank, and declared view order. Programs with partial training performance can fill the top two slots. A program must return a valid test grid and at least one valid training grid.

Generation and selection use challenge inputs only. The separate score mode opens labels after all eight views for all ten tasks are complete. Per-view raw text, code, execution verdicts, inverted predictions, and final rankings are saved to `/media/jcole75/8T/arc2026-runs/barc/arc15_hard10_airv8_greedy_partial_20260912` with pinned source, model, challenge, and runtime hashes.

```bash
cd /home/jcole75/arc2026
bash scripts/run_barc_airv8_arc15_hard10.sh
```

Preflight checks passed for all eight forward/inverse transforms on rectangular inputs and differently shaped outputs, full-verification priority over partial candidates, abstention, Python compilation, and shell syntax.

## Completed result

All 80 views completed and the unchanged protocol scored **0/10 top-1 and 0/10 top-2**. It generated 42,083 output tokens in 1,161.1 seconds summed over views, plus model startup. Seventy-nine outputs contained parsable `transform` functions, 66 returned valid test grids, and none matched a complete training example. The unmodified top-1 selections matched 2,220/3,100 test pixels (**71.61% pooled**), with wrong shapes scored as zero.

The model often emitted `Color.PURPLE`, but the upstream helper library calls numeric color 8 `Color.TEAL`, although the released model's prompts call it Purple. `scripts/eval_barc_color_alias_compat.py` re-executes the *saved* programs with `Color.PURPLE = Color.TEAL` and `Color.BROWN = Color.MAROON`; it changes neither model output nor training/test grids. The same alias mapping was applied to the 64-sample baseline. Both original evaluations remain intact, and the compatibility replay has separate receipts. A sandbox check verified the numeric equivalence on a synthetic program.

| Selection, with color aliases | Outputs per task | Valid test grids | Exact top-1/top-2 | Pooled test-pixel accuracy |
|---|---:|---:|---:|---:|
| Temperature baseline | 64 | 122/640 | 0/10, 0/10 | 2,611/3,100 = **84.23%** |
| Greedy identity only | 1 | 8/10 | 0/10, no second choice | 1,878/3,100 = **60.58%** |
| Greedy AIRV8 | 8 | 73/80 | 0/10, 0/10 | 2,424/3,100 = **78.19%** |

The AIRV8 run yielded far more parsable code per model output (79/80 versus 172/640) and improved substantially over its own greedy identity control. It did not improve exact-task accuracy or test-pixel accuracy over the temperature baseline on this fixed panel. AIRV8 used one eighth as many outputs, but sequential decoding took roughly 19.4 minutes versus the baseline's 22.1 minutes of generation plus execution, excluding model startup. The comparison therefore supports output efficiency, with only a modest wall-time saving in this implementation. The new run changes both decoding and view count; the embedded identity control helps separate those effects.

Final artifacts: `score.json` for the unchanged AIRV8 run; `color_alias_partial/comparison_score.json` for alias-compatible baseline, identity, and AIRV8 results; each per-view raw program and execution record is in the run directory. Test labels were opened only after all selections were frozen. This ten-task local panel and budget do not reproduce the paper's 20,000-program result.
