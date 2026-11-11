<!--
Author: Claude Opus 5.5 (Bubba sub-agent, score-son-336g-mask)
Date: 01-October-2026
PURPOSE: Scores Son Pham's new per-layer pruning mask for Flash-Next ("giant336g": a different number of
routed experts kept in each layer, 336 on average) against our ARC-3 expert-usage measurements from the full
512-expert model, the same way his prune384 mask was scored on 28/29-Sep. Recovers his exact kept list from
the two Kaggle datasets by router-row matching, reports router weight lost and contribution lost per layer
versus his 384 mask and our ARC keep-384 / keep-320 lists, checks protected experts and heavily used cut
experts, compares his per-layer allocation with where our data says cuts cost most, computes the ARC-optimal
allocation at the same total for headroom, and uses the domain probe to see whether digit / grid / coordinate
experts were hit harder than by the 384 cut. Measurement and lists only: no model built, no GPU used, Son's
datasets read-only.
SRP/DRY check: Pass - extends docs/2026-09-28-arc-expert-usage.md (method, counters, protected experts) and
docs/2026-09-29-what-the-idle-experts-do.md (domain probe); reuses their counters and definitions unchanged.
New code is only tools/recover_son336g.py (kept-list recovery from Kaggle) and tools/score_son336g.py.
-->

# Son's per-layer 336 mask, scored on our ARC counters — 01-Oct-2026

## Plain summary

**Son's new cut is a good one by our measurements, and there is very little left to gain from re-choosing it.**

1. **It costs about twice what his 384 cut cost, and less than any even 336 cut could.** On our game
   transcripts the experts he removed would have received **2.6%** of the full model's router weight
   (**2.1%** counting how much each expert actually contributes). His 384 cut was 1.4% (1.2%). The best
   possible *even* cut to 336 in every layer, chosen from our own ARC data, would lose 2.9% (2.3%) — so his
   uneven cut beats the best even one, with over a third more experts removed than at 384.
2. **The loss is spread flat.** No layer loses more than 3.9% of router weight (layer 15). An even cut to
   336 would take 7.4% out of the first layer. His 384 cut's worst layer was also the first, at 3.5%; that
   layer now loses only 1.5%, because he put back 39 experts there that the 384 cut had removed.
3. **His per-layer allocation matches what our data would choose, almost layer for layer.** The
   ARC-optimal allocation at the same total (same number of experts kept overall, free to choose how many
   per layer) loses **1.8%** contribution against his 2.1%. Its per-layer counts track his closely (rank
   correlation 0.96). Nearly all of that small gap is *which* experts, not *how many* per layer: keeping his
   exact counts but our ARC-ranked experts gives 1.9%.
4. **Where we differ, a little:** our data would keep somewhat more in the middle of the model (layers 9,
   13–14 and 24–30 — about 15–30 more each in the biggest cases) and pay for it from the last eight or so
   layers, above all the very last one, where he keeps 315 and our data says about 260 is enough. His
   costliest layers are 14–16 and 25–27.
5. **Protected experts: he keeps 97 of 128.** The 31 he cuts are all experts routed at the fixed
   "attention-sink" prompt positions in layers 4, 10, 14, 16, 24, 26 and 30. Twenty-four of those were
   already cut at 384 (and that model plays well); seven more are new, in layers 16, 24, 26 and 30. The one
   clear outsized expert (last layer) and every layer's most-used expert are kept.
6. **Nothing ARC leans on was cut.** No cut expert reaches an average expert's usage. Eleven of the 8,448 cut
   experts are used at half-average or more (four at 384); the most-used is at nine-tenths of average
   (layer 35).
7. **Digit rows, grids and coordinates are more exposed than at 384, and the cut now reaches number and
   grid experts our games do touch.** The share of routing that lands on cut experts: dense rows of varied
   digits 18% → **29%**, number tables 14% → 22%, coordinate lists 7% → 13%, spatial sentences 5% → 9%,
   spaced digit grids 5% → 8%. That growth is in line with what happened to everything the model reads —
   our own game turns grew by the same factor from a tiny base — so grids were not singled out. What did
   change in kind: cut experts whose home is numbers or grids went from 266 to 420 (1.6 times as many,
   against 1.4 times as many experts cut overall), and two-thirds of the newly cut ones are used by our
   games at a tenth of an average expert's rate or more — at 384 only a fifth were. None reaches half.

**What it means.** The mask itself is close to as good as our counters can make it; a re-cut from our list
would recover roughly a third of a point of contribution, which is unlikely to show up in scores. The two
things worth Son's attention are the seven newly cut sink-position experts (cheap to force back in) and the
digit/grid exposure, which is now large enough that a game with busy many-coloured boards, or an agent that
prints long varied number arrays, leans on experts this model no longer has. These are routing measurements,
not quality results — his repair net and fine-tuned draft are not captured here, and his own scores are the
real test.

## 1. Son's kept list, recovered exactly

Datasets: `sonphamorg/arc3-flashnext-prune336g-a-v1` and `-b-v1` (Kaggle, read with the Boss's login on the
Mini, read-only). Only the small files and the router rows were fetched: the manifest, receipt and config,
then each router tensor by safetensors header and byte range through Kaggle's signed download link — about
200 MB in total for both sides, none of the expert weights.

- **Manifest** (`prune336g-manifest.json`): base model RadixArk/Qwen3.8-Flash-Next-NVFP4 at the same
  revision as before; mask named `freq_keep336g_mtp.pt`; per-layer flag on; per-layer counts listed;
  draft-token layer cut to 336. The receipt and `config.json` carry the same per-layer counts.
- **Recovery:** every row of the 48 pruned routers and the draft-layer router was matched byte for byte
  against the original routers (fetched by byte range from Hugging Face). **Every row matched exactly one
  original row, in every layer, no duplicates, original order preserved, and the per-layer counts equal the
  manifest's.** Total kept 16,128 = 48 × 336. Result: `son_prune336g_kept.json`.
- Not reproduced: the manifest's `kept_per_layer_sha` digest (its serialisation is not documented; a few
  obvious guesses did not match). The three checks above do not depend on it.
- **Not a subset of his 384.** 90 experts kept now were cut at 384: 39 in layer 0, 22 in layer 2, 10 in
  layer 22, 9 in layer 18, 6 in layer 1, 3 in layer 7, 1 in layer 6. So this is a fresh mask, not a trim of
  the old one. The draft-layer list *is* a subset of his 384 draft list.
- **Draft-token layer: not scored** — it has never been measured here (served without draft tokens).

Kept per layer: 423, 390, 406, 367, 362, 371, 385, 387, 374, 346, 374, 355, 378, 382, 335, 243, 280, 333,
393, 331, 352, 381, 394, 359, 343, 285, 327, 301, 361, 350, 309, 233, 266, 328, 382, 322, 300, 331, 351,
291, 294, 292, 311, 286, 278, 282, 289, 315 (layers 0–47). Smallest: layer 31 (233) and layer 15 (243).

## 2. Scores

Same counters and definitions as §8 of the 28-Sep doc: the full 512-expert model on 7.07 million tokens of
training-game transcripts (held-out games fenced out), two passes combined. "Weight lost" = share of the full
router's top-10 weight on ARC that lands on cut experts. "Contribution lost" = the same for router weight ×
the expert's output size. Means are over the 48 layers.

| Mask | Experts kept (mean per layer) | Weight lost, mean (worst layer) | Contribution lost, mean (worst layer) | Protected cut | Cut experts at half-average use or more |
|---|---|---|---|---|---|
| Son prune384 | 384 | 1.4% (3.5%, layer 0) | 1.2% (2.8%, layer 0) | 24 | 4 |
| ARC keep-384 | 384 | 1.3% (3.7%, layer 0) | 1.0% (2.1%, layer 2) | 0 | 3 |
| **Son 336g (per-layer)** | **336** | **2.6% (3.9%, layer 15)** | **2.1% (3.3%, layer 27)** | **31** | **11** |
| ARC-best experts at Son's per-layer counts | 336 | 2.4% (3.6%, layer 15) | 1.9% (2.9%, layer 15) | 0 | 0 |
| **ARC-optimal allocation, same total** (`arc_alloc336_full.json`) | 336 | 2.4% (4.9%, layer 47) | **1.8%** (2.8%, layer 15) | 0 | 0 |
| ARC-best even cut, 336 in every layer | 336 | 2.9% (7.4%, layer 0) | 2.3% (4.6%, layer 2) | 0 | 15 |
| ARC keep-320 (even) | 320 | 3.6% (9.0%, layer 0) | 2.9% (5.8%, layer 0) | 0 | 32 |

- **Stability:** Son's 336g loses 2.4% of weight on pass 1 alone and 2.9% on pass 2 alone (his 384: 1.3% and
  1.7%). Same direction as before: pass 2 is a little less kind to any mask.
- **Headroom, split:** from 2.14% to 1.87% by re-choosing experts inside his own counts; from 1.87% to
  1.84% by also re-choosing the counts. The allocation is essentially already optimal on our data.
- **How the ARC-optimal allocation is built:** every expert is scored by its share of its *own layer's*
  contribution on ARC (so layers with bigger outputs don't win by scale), the 128 protected experts are
  forced in, and the top 16,128 are taken across all layers. That exactly minimises the mean per-layer
  contribution lost at that total. It is an optimum of routing mass, **not of game quality**, and is
  untested in play. A variant ranked on router weight alone gives 2.35% weight / 1.91% contribution.
- **Overlap:** Son's list shares 220–409 experts per layer with the ARC-best list at his own counts —
  typically all but 10 to 20 (worst: 27 different in layer 30).

## 3. Allocation: where he cut versus where our data says cuts cost

"Where cuts cost" = how much contribution an even cut removes in that layer (early layers spread their
routing over more experts, so they lose most; the deep layers concentrate it).

- Rank correlation between Son's per-layer count and the ARC-optimal count: **0.96**; between his count and
  the cost of an even cut in that layer: 0.93. He protected the layers our data says are expensive.
- By band (mean experts kept per layer, Son / ARC-optimal): layers 0–3 **397 / 389**; 4–15 358 / 364;
  16–31 333 / 339; 32–41 316 / 312; 42–47 **294 / 276**.
- By band, contribution lost (Son 336g / his 384 / ARC-optimal): layers 0–3 **1.6% / 2.1%** / 1.5%;
  4–15 2.3% / 1.6% / 1.8%; 16–31 2.5% / 1.3% / 2.0%; 32–41 2.0% / 0.7% / 1.8%; 42–47 1.6% / 0.4% / 1.9%.
  **The first four layers now lose less than they did at 384**; everything deeper loses more, most in the
  middle.
- Largest disagreements (Son's count minus ARC-optimal): layer 26 −29, layer 27 −20, layers 13 and 14 −18,
  layer 25 −15, layers 9, 29, 30 −13; and layer 47 **+52**, layer 41 +20, layer 39 +18, layer 0 +17,
  layers 44 and 46 +15. Our counters have no view of how sensitive the *output* is to the last layers, so
  his extra experts there may be deliberate; the middle-layer shortfall is where our data would spend them.
- Both agree on the two deepest cuts: layer 15 (243 vs 248) and layer 31 (233 vs 229).

## 4. Protected experts

128 protected in total (`protected_experts_full.json`): each layer's most-used expert, the experts routed at
the fixed outlier ("attention-sink") positions in nine layers, and one outsized expert in the last layer.

- Son 336g keeps **97**, cuts **31**; his 384 kept 104, cut 24. None of the 24 came back; 7 more went.
- All 31 are sink-position experts. Kept / total by layer — layer 4: 7 of 10; 6: 10 of 10; 10: 7 of 10;
  14: 4 of 5; 16: **3 of 6** (was 5); 24: **3 of 10** (was 4); 26: **2 of 8** (was 3); 30: **2 of 10**
  (was 5); 47: 10 of 10.
- The outsized last-layer expert (143) is kept. Every layer's most-used expert is kept. No expert our games
  never route to is kept.
- Reading: the 384 model already lacked 24 of these and plays well, so they are not individually
  catastrophic, and they carry little total weight. But layers 24, 26 and 30 now route their fixed sink
  positions mostly to experts that are gone. If any of this cut's regressions look position-specific, these
  seven (and the 24) are the first thing to force back in. The cut ones are listed under
  `summary.son336g.protected_cut` in `son336g_score.json`.

## 5. Cut experts ARC uses

Usage relative to an average expert in the layer (1.0 = average).

- At average or more: **none** (384: none).
- At half-average or more: **11** (384: 4). They are: layer 35 expert 252 (0.91), layer 0 expert 55 (0.85),
  layer 37 expert 461 (0.80), layer 32 expert 62 (0.77), layer 2 expert 362 (0.72), layer 36 expert 345
  (0.61), layer 35 expert 228 (0.55), and four at about 0.51 (layer 12 expert 139, layer 29 expert 211,
  layer 32 expert 432, layer 14 expert 396).
- For comparison, an ARC-chosen list at his counts cuts none at half-average; an even 336 cut would cut 15,
  two of them above average.

## 6. Digit rows, grids and coordinates (domain probe)

Share of the full model's routing on each probe that lands on cut experts (mean over layers; worst layer),
from the 29-Sep probe.

| Probe | Son 384 | Son 336g | Ratio | Worst layer, 336g |
|---|---|---|---|---|
| Dense rows of varied digits | 18.0% | **28.8%** | 1.60 | 73% (layer 29) |
| Coordinate lists | 7.3% | 12.9% | 1.76 | 35% (layer 13) |
| Spatial sentences | 5.1% | 9.5% | 1.86 | 30% (layer 19) |
| Spaced digit grids | 5.1% | 8.2% | 1.61 | 26% (layer 13) |
| Grids/coordinates probe (all four) | 8.3% | 14.1% | 1.70 | 34% (layer 29) |
| Number tables | 14.2% | 22.3% | 1.57 | **52% (layer 15)** |
| Math / LaTeX | 10.3% | 18.7% | 1.81 | 45% (layer 16) |
| Python code | 16.8% | 25.2% | 1.49 | 49% (layer 15) |
| English Wikipedia | 22.9% | 33.8% | 1.48 | 63% (layer 15) |
| Chinese Wikipedia | 33.7% | 45.8% | 1.36 | 77% (layer 45) |
| Photos | 17.4% | 26.3% | 1.51 | 56% (layer 15) |
| *ARC game turns (control)* | *1.4%* | *2.6%* | *1.81* | *3.9% (layer 15)* |

- **More exposed than at 384, but not singled out.** Every probe's share on the cut grew by 1.4 to 1.9
  times, and ARC's own game turns grew by 1.8 times (from a tiny base). Grid-like and number text sits in
  the same range, so the share ratios do not show the deeper cut targeting it. What matters is the absolute
  level it has reached (dense digit rows near 30%, number tables over a fifth, layer 29 above 70% for dense
  digits) and the change in which experts went — next two bullets.
- **Specialists** (cut experts whose "home" is the grids or number-tables probe, same evidence rule as
  29-Sep; that rule reproduces the 266 found then): **420** now (148 grids, 272 numbers) against 266 (78,
  188) — 1.6 times as many, against 1.375 times as many experts cut overall. 157 are newly cut, 3 were put back. The newly cut ones sit mostly in layers 14–17, 24–27, 30–32 and
  40–43.
- **ARC's own use of them:** none of the 157 new ones reaches half an average expert's rate on our games.
  But 104 of the 157 are used at a tenth of average or more; among the 266 cut at 384 only 55 were. The
  strongest new ones: layer 9 expert 510 and layer 32 expert 381 (number tables, each ~27–30 times average
  there, ~0.13 on ARC), layer 32 expert 487 (grids, 28 times, 0.07 on ARC), layer 15 expert 172 (numbers).
- **Layer 15 is the new weak spot for everything that is not a game turn**: with only 243 experts left it
  loses half or more of the routing for number tables, English, code and photos. On our games that layer
  loses 3.9%, the highest of any layer but still small.
- Same caution as on 29-Sep, now stronger: our boards are long runs of the same colour letter and use the
  kept experts; a board with many colours changing cell to cell, an agent printing long varied number
  arrays, or a harness change to numeric grid text would land on experts this model has lost. Check such a
  change against the full model first.
- For reference, the ARC-optimal allocation is no safer here (dense digits 27%, number tables 24%): this
  exposure comes with any 336-deep cut ranked on game traffic, not from Son's particular choices.

## 7. Per-layer table

Percentages are of the layer's total on ARC. "Not in his 384" = experts kept now that the 384 cut had
removed. Columns from "Son 384" to "ARC-optimal" are contribution lost.

| Layer | Son 336g kept | ARC-optimal kept | Not in his 384 | Weight lost 336g | Contribution lost 336g | Son 384 | ARC 384 | ARC 320 | ARC-best at Son's counts | ARC-optimal | Protected cut | Cut at half-average or more |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 423 | 406 | 39 | 1.5 | 1.1 | 2.8 | 2.0 | 5.8 | 0.7 | 1.2 | 0 of 1 | 1 |
| 1 | 390 | 378 | 6 | 1.9 | 1.5 | 1.6 | 1.5 | 4.3 | 1.3 | 1.7 | 0 of 1 | 0 |
| 2 | 406 | 406 | 22 | 2.1 | 1.8 | 2.6 | 2.1 | 5.7 | 1.4 | 1.4 | 0 of 1 | 1 |
| 3 | 367 | 365 | 0 | 2.4 | 1.8 | 1.4 | 1.2 | 3.2 | 1.6 | 1.7 | 0 of 1 | 0 |
| 4 | 362 | 363 | 0 | 2.5 | 2.1 | 1.4 | 1.1 | 3.2 | 1.7 | 1.7 | 3 of 11 | 0 |
| 5 | 371 | 368 | 0 | 2.4 | 1.9 | 1.6 | 1.3 | 3.6 | 1.6 | 1.7 | 0 of 1 | 0 |
| 6 | 385 | 379 | 1 | 2.1 | 1.6 | 1.7 | 1.5 | 4.3 | 1.4 | 1.6 | 0 of 11 | 0 |
| 7 | 387 | 396 | 3 | 2.0 | 1.7 | 1.8 | 1.6 | 5.1 | 1.5 | 1.2 | 0 of 1 | 0 |
| 8 | 374 | 379 | 0 | 2.3 | 2.1 | 1.7 | 1.5 | 4.4 | 1.8 | 1.6 | 0 of 1 | 0 |
| 9 | 346 | 359 | 0 | 2.8 | 2.6 | 1.5 | 1.2 | 3.3 | 2.3 | 1.9 | 0 of 1 | 0 |
| 10 | 374 | 382 | 0 | 2.6 | 2.4 | 2.0 | 1.8 | 4.6 | 2.1 | 1.8 | 3 of 11 | 0 |
| 11 | 355 | 362 | 0 | 2.9 | 2.6 | 1.7 | 1.5 | 3.7 | 2.3 | 2.1 | 0 of 1 | 0 |
| 12 | 378 | 382 | 0 | 2.2 | 1.9 | 1.7 | 1.5 | 4.7 | 1.7 | 1.5 | 0 of 1 | 1 |
| 13 | 382 | 400 | 0 | 2.5 | 2.3 | 2.3 | 2.0 | 5.4 | 2.1 | 1.5 | 0 of 1 | 0 |
| 14 | 335 | 353 | 0 | 3.3 | 2.9 | 1.4 | 1.2 | 3.2 | 2.6 | 2.1 | 1 of 6 | 1 |
| 15 | 243 | 248 | 0 | 3.9 | 3.2 | 0.5 | 0.5 | 1.2 | 2.9 | 2.8 | 0 of 1 | 0 |
| 16 | 280 | 292 | 0 | 3.7 | 3.1 | 0.8 | 0.6 | 1.6 | 2.7 | 2.3 | 3 of 7 | 0 |
| 17 | 333 | 338 | 0 | 3.2 | 2.6 | 1.4 | 1.2 | 2.9 | 2.5 | 2.3 | 0 of 1 | 0 |
| 18 | 393 | 391 | 9 | 2.1 | 1.7 | 1.9 | 1.7 | 4.9 | 1.5 | 1.5 | 0 of 1 | 0 |
| 19 | 331 | 342 | 0 | 3.3 | 2.9 | 1.5 | 1.2 | 2.9 | 2.5 | 2.2 | 0 of 1 | 0 |
| 20 | 352 | 339 | 0 | 2.4 | 1.9 | 1.2 | 1.1 | 2.8 | 1.8 | 2.1 | 0 of 1 | 0 |
| 21 | 381 | 378 | 0 | 2.1 | 1.7 | 1.6 | 1.5 | 4.2 | 1.6 | 1.7 | 0 of 1 | 0 |
| 22 | 394 | 386 | 10 | 1.9 | 1.5 | 1.8 | 1.6 | 4.8 | 1.4 | 1.6 | 0 of 1 | 0 |
| 23 | 359 | 348 | 0 | 2.2 | 1.9 | 1.2 | 1.0 | 2.9 | 1.6 | 1.9 | 0 of 1 | 0 |
| 24 | 343 | 355 | 0 | 2.5 | 2.3 | 1.1 | 1.0 | 3.0 | 2.1 | 1.7 | 7 of 11 | 0 |
| 25 | 285 | 300 | 0 | 3.3 | 3.0 | 0.6 | 0.5 | 1.7 | 2.7 | 2.2 | 0 of 1 | 0 |
| 26 | 327 | 356 | 0 | 3.2 | 3.2 | 1.5 | 1.1 | 3.1 | 2.8 | 1.8 | 6 of 9 | 0 |
| 27 | 301 | 321 | 0 | 3.4 | 3.3 | 1.2 | 0.9 | 2.2 | 2.9 | 2.2 | 0 of 1 | 0 |
| 28 | 361 | 366 | 0 | 2.4 | 2.1 | 1.4 | 1.3 | 3.7 | 1.9 | 1.8 | 0 of 1 | 0 |
| 29 | 350 | 363 | 0 | 2.8 | 2.7 | 1.5 | 1.2 | 3.5 | 2.2 | 1.8 | 0 of 1 | 1 |
| 30 | 309 | 322 | 0 | 3.2 | 2.9 | 1.0 | 0.8 | 2.2 | 2.5 | 2.1 | 8 of 11 | 0 |
| 31 | 233 | 229 | 0 | 3.0 | 2.4 | 0.3 | 0.3 | 0.7 | 2.2 | 2.3 | 0 of 1 | 0 |
| 32 | 266 | 271 | 0 | 3.3 | 2.9 | 0.5 | 0.3 | 1.0 | 2.2 | 2.1 | 0 of 1 | 2 |
| 33 | 328 | 335 | 0 | 2.8 | 2.4 | 0.9 | 0.8 | 2.3 | 2.1 | 1.9 | 0 of 1 | 0 |
| 34 | 382 | 379 | 0 | 1.8 | 1.4 | 1.4 | 1.2 | 4.0 | 1.3 | 1.4 | 0 of 1 | 0 |
| 35 | 322 | 332 | 0 | 3.0 | 2.5 | 0.9 | 0.7 | 2.2 | 2.1 | 1.8 | 0 of 1 | 2 |
| 36 | 300 | 292 | 0 | 2.5 | 1.8 | 0.5 | 0.3 | 1.1 | 1.6 | 1.8 | 0 of 1 | 1 |
| 37 | 331 | 335 | 0 | 2.4 | 1.8 | 0.4 | 0.4 | 1.8 | 1.4 | 1.3 | 0 of 1 | 1 |
| 38 | 351 | 343 | 0 | 1.7 | 1.2 | 0.5 | 0.5 | 2.1 | 1.0 | 1.2 | 0 of 1 | 0 |
| 39 | 291 | 273 | 0 | 2.8 | 2.0 | 0.4 | 0.3 | 1.0 | 1.6 | 2.1 | 0 of 1 | 0 |
| 40 | 294 | 288 | 0 | 2.9 | 2.2 | 0.6 | 0.5 | 1.4 | 2.0 | 2.2 | 0 of 1 | 0 |
| 41 | 292 | 272 | 0 | 2.5 | 1.9 | 0.4 | 0.4 | 1.2 | 1.8 | 2.3 | 0 of 1 | 0 |
| 42 | 311 | 302 | 0 | 1.8 | 1.3 | 0.3 | 0.2 | 1.0 | 1.2 | 1.5 | 0 of 1 | 0 |
| 43 | 286 | 277 | 0 | 2.6 | 2.0 | 0.5 | 0.4 | 1.1 | 1.8 | 2.1 | 0 of 1 | 0 |
| 44 | 278 | 263 | 0 | 2.2 | 1.6 | 0.3 | 0.2 | 0.7 | 1.5 | 1.9 | 0 of 1 | 0 |
| 45 | 282 | 277 | 0 | 2.0 | 1.6 | 0.3 | 0.2 | 0.7 | 1.5 | 1.6 | 0 of 1 | 0 |
| 46 | 289 | 274 | 0 | 2.4 | 1.7 | 0.4 | 0.3 | 1.0 | 1.5 | 1.9 | 0 of 1 | 0 |
| 47 | 315 | 263 | 0 | 2.5 | 1.4 | 0.4 | 0.4 | 1.1 | 1.2 | 2.3 | 0 of 12 | 0 |
| **mean** | 336 | 336 | 90 total | 2.6 | 2.1 | 1.2 | 1.0 | 2.8 | 1.9 | 1.8 | 31 of 128 | 11 total |

## 8. Limits

- Routing mass on recorded transcripts read by the model (prefill), not live play, and not a quality
  measurement. Son's repair net (`corr_k336gd`) and fine-tuned draft (`ft336gs`) exist precisely to make up
  for what the cut removes; none of that is visible here. His own scores are the test.
- The counters come from the full model's routing. In a pruned model the hidden states drift, so deeper
  layers' real routing differs somewhat from what is scored (the 28-Sep cross-check found this effect small
  at 384; it has not been re-checked at 336).
- The ARC-optimal allocation treats every layer's lost share as equally important. That is an assumption;
  Son's allocation may rest on a direct sensitivity measurement that knows better, especially for the last
  layers.
- Expert output sizes were sampled on one token in eight. Draft-token layer not measured.
- Domain probe: one pass, 25k–120k tokens per probe, generated grids — see the 29-Sep doc's caveats.

## Files (`arc3-kaggle/expert_usage/`)

| File | What |
|---|---|
| `son_prune336g_kept.json` | Son's exact kept experts per layer, original numbering, plus the draft layer |
| `son336g_score.json` | every number above: per-mask summaries and per-layer losses, protected, allocation, domain probe |
| `arc_alloc336_full.json` | **ARC-optimal per-layer allocation at the same total (16,128)**: per-layer counts and kept lists |
| `tools/recover_son336g.py` | kept-list recovery from the Kaggle datasets by header + byte range |
| `tools/score_son336g.py` | the scoring |

Reproduce: `~/.kaggle-venv/bin/python3.13 tools/recover_son336g.py <manifest> son_prune336g_kept.json`, then
`python3 tools/score_son336g.py .` from `arc3-kaggle/expert_usage/`.
