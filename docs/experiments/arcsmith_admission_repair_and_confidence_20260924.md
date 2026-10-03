# ARCsmith admission repair and NVARC confidence audit

## Delivered repair

[NVARC + ARCsmith L4x4](https://www.kaggle.com/code/jcole75/nvarc-arcsmith-l4x4)
version 4 was uploaded with QUICK_SAVE. No GPU execution or competition
submission started. Downloaded source matches the local candidate, with
private/offline settings and NvidiaL4/nvidiaL4 preserved.

The handoff used occurrence artifacts and `preserve_all_valid_candidates=True`,
but omitted `--slot-report` when launching the runner. Reclassification then
used different rules. Valid input copies and genuine decoded `[[0]]` grids
could lose retained status, triggering restoration of the entire NVARC-only
submission and discarding ARCsmith additions.

The runner now receives `/kaggle/working/nvarc_slot_report.json`. Explicitly
supplied missing, malformed, or unreadable reports cannot silently fall back
to reclassification. Existing baseline-grid validation remains. The builder
and finalizer preserve the fix on regeneration. Only notebook introduction,
manifest, report loader, and runner command changed; no model, sampling,
timing, or confidence-routing default changed.

**26 CPU tests passed**, including actual embedded admission and merge code,
genuine zero grids, retained input copies, multi-test grouping, second-slot
fill, missing/corrupt reports, baseline mismatch, and existing notebook checks.
The notebook verifier also passed compilation, hashes, and actual runner
argument parsing. Version 4 has no fresh GPU acceptance; version 3's physical
L4 integration evidence is separate.

Evidence: `work/arcsmith-admission-audit-20260924/`, including
`handoff_tests.xml`, `notebook.patch`, and `uploaded_v4_receipt.json`.
Notebook SHA-256:
`2b6e0dd953ab42f41d5544a235fce21ddced2c65e2fa031447a27d6a7f30187a`.

## Native confidence signals

The active selection function, `score_kgmon`, groups identical decoded grids
and ranks each group by:

`occurrences - mean(per-occurrence mean(score_aug))`

Under the current `both` setting, `score_aug` combines augmented rescoring and
inference losses. `beam_score` is the original generation loss. Lower loss and
higher KGMON are preferred. The alternative `score_full_probmul_3` exists but
is not selected.

Rescoring loss sums negative log probabilities over output tokens. It is not
length-normalized or a calibrated probability of correctness. The audit uses
loss per output cell as a length-control diagnostic, not exact per-token
normalization. Raw votes depend on sample coverage; vote share among successful
decodes can hide failed decodes and consistently wrong guesses. Coverage must
accompany confidence. A z-score is a monotonic rescaling when variance is
positive: taking its bottom tenth gives the same ranking as the original
measure. Zero variance and ties require explicit handling.

## Retrospective check

`scripts/analyze_nvarc_admission_confidence_20260924.py` reads saved ARC-1.5
dev10 and hard11 four-pass artifacts at 5e-5 and 2.5e-5. It freezes features and
selections without solutions, verifies that KGMON reproduces the saved top
answer, then opens solutions for host scoring. No new inference or training ran.

The incremental-routing pool contains only rows with both real NVARC attempts;
holes already qualify for admission. Bottom 10% means `ceil(0.1 * pool size)`,
one row per arm here, with stable task/index tie-breaking. This is a rank budget,
not a Gaussian z-score cutoff.

| Historical arm | Eligible rows | Both wrong in pool | Lowest vote share | Lowest KGMON | Smallest KGMON gap | Highest loss/cell |
| --- | ---: | ---: | --- | --- | --- | --- |
| Dev10, 5e-5 | 7 | 0 | Solved | Solved | Solved by attempt 2 | Solved |
| Hard11, 5e-5 | 6 | 3 | Solved | Both wrong | Both wrong | Both wrong |
| Hard11, 2.5e-5 | 5 | 2 | Solved | Both wrong | Solved | Both wrong |
| Dev10, 2.5e-5 | 8 | 1 | Solved | Both wrong | Solved | Both wrong |

These are small, reused, overlapping development/stress panels. Four selected
rows are not independent confirmations. There are no matched ARCsmith outputs
to establish added solves or solves/hour. Native scores and loss are more
promising leads than vote share alone here; neither the signal nor threshold
is validated. Full features and scored results are in the evidence directory's
`confidence/` subdirectory.

## Requested replacement policy for the next experiment

Keep NVARC attempt 1. For a confidence-selected test input, replace only attempt
2 with ARCsmith's distinct prediction from a clean solver passing the training
examples. If none is available, retain NVARC's original attempt 2. Report added
and lost official top-2 solves: a wrong top-1 can already have a correct top-2.

Select test rows with inference-only confidence and group them into whole-task
jobs sharing one solver. Leave unselected sibling rows untouched. Replacement
permission must be separate from emptiness, so the original second guess stays
available until ARCsmith succeeds.

Next gate: compare native KGMON and a properly length-adjusted loss signal on
a larger disjoint development panel, then measure the selected policy at a
matched total runtime. Preserve both original NVARC guesses in receipts.
**Confidence rerouting is not enabled in uploaded version 4.**
