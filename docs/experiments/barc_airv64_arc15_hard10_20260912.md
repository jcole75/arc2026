# BARC matched-candidate AIRV64 on ARC 1.5 hard10

This is the equal-candidate follow-up to the [AIRV8 pilot](barc_airv8_arc15_hard10_20260912.md). The comparator is the **existing** 64-temperature-sample baseline; it is not generated again. Both sides have 64 programs per task, a 1,536-new-token limit per program, the same fixed ten challenge tasks, the same BARC Potpourri 8B model, the same color-alias-compatible sandbox, partial training verification, and the same ranking of distinct test predictions. Ranking never opens test labels. A separate score invocation reads labels after all 640 AIRV candidates and selections are complete.

AIRV64 uses eight geometric transforms (identity, three rotations, four mirrors) crossed with eight cyclic permutations of nonbackground colors. Color 0 stays fixed, and colors 1–9 are relabeled by shifts 0–7 modulo 9. Each transformation applies to every training input/output and the unlabeled test input. The program executes in transformed coordinates; its test output is inverse-recolored and inverse-geometrically transformed before cross-view grouping. All 64 transformation definitions were checked for round-trip inversion on rectangular inputs and differently shaped outputs.

The eight shift-0 geometric candidates per task are reused from the completed AIRV8 pilot, including its later color-alias-compatible execution. All 80 reused prompts were verified byte-identical. The remaining 560 candidates are generated once with greedy decoding (`temperature=0`), so the AIRV64 side contains 640 distinct augmented prompts rather than 640 temperature samples. The baseline side reuses its saved 640 temperature samples (`temperature=0.8`) and their color-alias-compatible execution. Both use `Color.PURPLE = Color.TEAL` and `Color.BROWN = Color.MAROON` to reconcile prompt color names with the upstream helper library.

The comparison matches **candidate count and per-candidate maximum output tokens**, not actual generated token count or GPU time. It compares the full deterministic-augmentation method to the temperature-sampling method. Because decoding and prompts still differ, it cannot by itself isolate which component causes any difference. Actual output tokens, validity, exact tasks, top-two coverage, and pixel accuracy are recorded separately.

Run and receipts:

```bash
cd /home/jcole75/arc2026
bash scripts/run_barc_airv64_arc15_hard10.sh
```

Run directory: `/media/jcole75/8T/arc2026-runs/barc/arc15_hard10_airv64_greedy_partial_20260912`. The run contains the protocol, prompt token counts, one raw-code and sandbox-verdict record per candidate, frozen top-two selections, the generation-complete receipt, and `matched_comparison_score.json` after scoring.

## Completed result

All 640 AIRV candidate records and ten frozen top-two selections were saved before test labels were opened. The wrapper exited successfully and wrote `matched_comparison_score.json`.

| Method | Candidates/task | Parsable programs | Valid test grids | Top-1/top-2 exact tasks | Pooled test pixels | Mean task-pixel accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Saved temperature baseline | 64 | 172/640 | 122/640 | 0/10, 0/10 | 2,611/3,100 = **84.23%** | **74.51%** |
| Geometric × color AIRV64 | 64 | 638/640 | 594/640 | 0/10, 0/10 | 2,661/3,100 = **85.84%** | **73.89%** |

No candidate in either method exactly matched even one full training pair; ranking was based on shape and partial cell accuracy. AIRV64 improved pooled pixel accuracy by 50/3,100 cells (+1.61 percentage points) but was 0.62 percentage points lower on the equal-weighted task mean. It improved three tasks, tied three, and declined on four. Neither produced an exact task in its top two. This panel therefore supports greater program validity from AIRV64, but not a clear accuracy improvement.

AIRV64 generated 334,149 output tokens (including 42,083 from the reused shift-0 candidates) versus 467,888 for the temperature baseline. The 560 new AIRV completions and their sandbox executions took 2,013.4 seconds summed over batches, in addition to the 1,161.1 seconds from the previously completed shift-0 pilot. The baseline's original 640-sample run took 1,323.1 seconds. AIRV64's distinct prompts lost the baseline's extensive same-prompt cache sharing, so equal candidate count did **not** make the two runs equal in elapsed compute. Both methods had the same maximum of 1,536 generated tokens per candidate.

Per-task scores, validity, token counts, source hashes, and the test-label hash are in `matched_comparison_score.json`. The exact-task result is the primary ARC outcome; pooled pixel accuracy is diagnostic and can be dominated by large grids.
