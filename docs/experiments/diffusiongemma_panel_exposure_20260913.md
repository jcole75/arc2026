# Direct-SFT panel exposure and prospective holdout30 split

The four-epoch direct-grid DiffusionGemma SFT uses 2,232 staged NVARC rows from 1,116 source IDs (2,052 fit its actual tokenizer/canvas). The exact staged corpus has SHA-256 `65f74ebd053b4beb65b3d8ecb574bad06d442a1c3cd32fa121ce101e1d3575a7`, matching its frozen training plan. A source-ID comparison against the previously used public-evaluation panels found:

The host also preserved the source-only [ID count receipt](</media/jcole75/8T/arc2026-runs/diffusiongemma-holdout30-split-20260913/SOURCE_ID_COUNTS.json>) (SHA-256 `2b91224f908ce50527c3b697f99ce9d6e745d1c62c6d1149018ba86fa7bf4a19`), so these intersections remain reproducible without carrying the training targets into an evaluation bundle.

| Historical panel | Tasks whose source IDs occur in direct SFT | Staged rows from those sources |
| --- | ---: | ---: |
| random15 | 10/15 | 20 |
| confirmation15 | 15/15 | 30 |
| seed-1846 public30 | 21/30 | 42 |

Those panels remain valid historical tests of unadapted OpenCode policies, but they cannot establish held-out generalization for this trained direct adapter. In particular, the historical confirmation15 must not be presented as an independent DiffusionGemma confirmation. Source-ID exposure does not prove the adapter memorized the query answers; it removes the basis for calling those outcomes unexposed validation.

Before any evaluation of the corrected direct checkpoint, `scripts/freeze_diffusiongemma_clean_holdout30_split.py` froze a random 15/15 partition of the reserved ARC-2 public-evaluation holdout30. Its [immutable manifest](</media/jcole75/8T/arc2026-runs/diffusiongemma-holdout30-split-20260913/MANIFEST.json>) has SHA-256 `241cc4e41d4152b69a7559471b8634569b3d8f748587a9ad3219a947bf754428`. The seed is 20260913: sort the 30 task IDs, shuffle with Python `Random(seed)`, use the first 15 for development and the rest for confirmation. The development panel has 23 queries; the confirmation panel has 27. Both are prompt-only challenge files with no query answers, and their union is exactly the reserved 30-task set. The complete 30 also serves as a source-disjoint candidate for the requested work-conserving scheduling diagnostic; no such new run is claimed here.

The SFT excludes all 30 source IDs. Its prior exact-grid screen found zero rows matching two visible grids from the same holdout task. That screen does not rule out D4/palette-transformed duplicates, semantic paraphrases, or prior research exposure. The new confirmation15 is held out from *this* SFT and from future tuning by protocol, not claimed to be historically pristine. The code SFT has a different corpus and requires its own overlap audit before using this split. A strong OpenCode baseline must be timed on the same new panel before any half-time claim; historical random15 clocks are not a matched baseline for the new split.
