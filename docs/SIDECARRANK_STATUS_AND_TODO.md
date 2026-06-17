# SidecarRank Status And TODO

Last updated: 2026-06-02

This document summarizes the current state of SidecarRank work for CodeT5-small
ARC2 eval sidecars and separates what looks promising from what still needs to
be proven.

## Current Candidate Pool

Source sidecars:

- `artifacts/giotto_diagnostics/run_20260601_214106_c622f466/`
- Scope: completed ARC2 eval combo-0 decode sidecars.
- Items: `172` test items from `120` ARC2 eval challenges.
- Baseline occurrence-first replay:
  - Top1: `4.5/120`
  - Top2: `5.0/120`
  - Top-Max: `18.17/120`
  - Pixel@2: about `0.766`

The main fact is that top-max has substantial headroom, but most correct
candidates are not easy to identify from the current sidecar signals.

## What Looks Real

The first useful top2 promotion was ratio-gated occurrence/SPC/beam reranking.
It recovers `8f3a5a89_0` and avoids the known high-score loss on
`71e489b6_0`.

Full-set result:

- Top2: `6.0/120`
- Gain: `8f3a5a89_0`
- Observed losses: none

However, the initial conditional-family 5-fold policy-selection CV did not
validate this gain and stayed at `5.0/120`.

## New Compound Top2 Result

The more promising rule is a compound slot2 policy:

1. Keep occurrence-first slot1.
2. Apply ratio-gated occurrence/SPC/beam promotion for slot2.
3. Apply a high-SPC slot2 override only when the candidate matches slot1's
   shape/color cluster and the occurrence slot2 comes from a weaker shape/color
   cluster.

Best full-set development row:

- Policy: `compound_occspc_shapeshare_pr2_or30_curshare0p85_gain0p4`
- Top1: `4.5/120`
- Top2: `7.0/120`
- Top-Max: `18.17/120`
- Pixel@2: `0.7729`
- Gains: `8f3a5a89_0`, `78332cb0_1`, `3a25b0d8_1`
- Observed top2 losses: none

Challenge-level 5-fold policy-selection CV over occurrence-first plus the
compound family:

- Top1: `4.5/120`
- Top2: `6.0/120`
- Top-Max: `18.17/120`
- Pixel@2: `0.7681`

This is better than the earlier conditional-family CV, but it is still weaker
than the full-set `7.0/120` development row.

## Negative Evidence

Several approaches did not produce robust gains:

- Generic score/shape feature sweeps only recovered `8f3a5a89_0`.
- Source-view coverage and transform-coverage sweeps also only recovered
  `8f3a5a89_0`.
- A high-SPC wider-window slot2 policy can recover `3a25b0d8_1` and
  `78332cb0_1`, but loses `71e489b6_0`, netting only `5.5/120`.
- Learned OOF slot2 selection did not help:
  - Logistic OOF tied occurrence-first at `5.0/120`.
  - ExtraTrees OOF fell to `4.5/120`.
  - The training matrix had `93,820` candidate rows but only `17` exact-positive
    slot2 candidates.

## Interpretation

SidecarRank is finding real structure, but the evidence is still split-local.
The shape/color-cluster rule is plausible because it blocks a known high-SPC
failure mode without looking directly at answers, but it was discovered on this
ARC2 eval candidate pool. It should not be treated as a deployment-default rule
until it repeats on another saved candidate pool.

Most remaining top-max misses are not near the top under occurrence, SPC, beam,
score-component, or source-view coverage rankings. The realistic near-term
target is improving from `5.0/120` to `6.0-7.0/120`, not closing the full
`18.17/120` top-max gap with the current sidecar fields.

## Remaining Work

1. Validate the compound rule on another candidate pool.
   - Prefer a hard100 or fresh ARC2 eval sidecar pool from a comparable CodeT5
     or SidecarRank-AIRV run.
   - Report both fixed-policy full-set replay and challenge-level CV.

2. Add sidecar fields that are expensive to reconstruct posthoc.
   - Store summarized source-view stats directly per candidate.
   - Store transform count, transform entropy, demo permutation diversity,
     beam-rank distribution, and rank-0 share.
   - Store shape/color cluster share and the candidate's relationship to slot1.

3. Improve reranker evaluation speed.
   - Add a parsed sidecar cache for exploratory scripts.
   - Avoid reparsing large nested `source_views` arrays for every sweep.
   - Keep policy search fast enough that CV can be routine, not exceptional.

4. Broaden validation beyond exact top2.
   - Track pixel@1 and pixel@2 deltas for every policy.
   - Track gains/losses by task key and weighted challenge points.
   - Check whether pixel-improving but exact-neutral policies help downstream
     ensemble/reranking.

5. Test integration candidates.
   - Decide whether the compound rule belongs in SidecarRank as an optional
     slot2 policy.
   - If it repeats, add it behind a named setting rather than replacing
     occurrence-first globally.
   - Compare against AIRV slot2 behavior using the same saved TTT model when
     possible.

## Main References

- Detailed results log:
  `docs/RESULTS_2026_WRITEUP.md`
- Compound top2 report:
  `reports/sidecar_top2_arc2_eval_feature_explore_compound_cv_20260602/summary.md`
- Earlier top2 conditional-family CV:
  `reports/sidecar_top2_arc2_eval_condtop2_cv_20260602/summary.md`
- Learned OOF slot2 check:
  `reports/sidecar_top2_arc2_eval_learned_oof_20260602/summary.md`
- Exploration script:
  `scripts/explore_sidecar_top2_promotions.py`
