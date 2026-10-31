# RL screening review — Codex, 2026-10-30

**Recommendation:** admit selectively; quarantine the cases below. Label agreement alone overstates training suitability.

## Sample and method

Reviewed **80 tasks**: 40/869 Forge (10 single-operation, 10 sequential “then”, 10 conditional, 10 parallel), 20/300 ARC2train-hard, and 20/245 eligible NVARC. Selection ranks IDs by SHA-256 of `codex-20261030:<id>` within each stratum/source. The [helper](../../scripts/rl_screen_review_codex.py) contains every sampled ID, an individual rule/status ledger, independent Python programs, frozen initial checks, and executable ambiguity witnesses.

I inspected every sampled task’s demonstrations and test inputs, formed hypotheses, tested them against all demonstrations, and predicted before consulting stored answers. Family names were visible; the two run-parity serializations required description assistance. Forge metadata was streamed once, decoding only selected records. README/provenance and family descriptions were checked; generator transforms/oracles were not used as solvers. Two implementation corrections after initial checking are explicitly recorded. **Five cases remain unresolved/opaque**, rather than being silently counted as invalid or solved.

“Clear” means an intelligible visual rule, exact agreement on every train/test pair, and no concrete simple competing rule found that changes the test answer. It does not prove mathematical uniqueness. Existing mechanical checks were not repeated. All source data remained untouched; no network, GPU, cloud, or paid jobs were used. The requested pull was skipped because it conflicts with the explicit no-network rule. Replay with `python3 -B scripts/rl_screen_review_codex.py` (JSON stdout).

## Counts and estimates

| Source | Train-supported test matches | Clear for this curriculum | Other dispositions |
|---|---:|---:|---|
| Forge | 40/40 | **35/40 = 87.5%** | 3 ambiguous; 2 serialization/degeneracy exclusions |
| ARC2train-hard | 19/20 | **19/20 = 95%** | 1 unresolved |
| NVARC245 | 15/20 | **14/20 = 70%** | 1 label concern; 1 ambiguous; 4 unresolved/opaque |

NVARC’s 15 matches include an unexplained width-to-bitmap lookup; it is not cleared. Its crop hypothesis fails a demonstration and is excluded from the match numerator. ARC2 includes a task with two test inputs; both were checked.

These are small-sample clearance estimates, not population guarantees. ARC2’s unresolved case permits 95–100% sample validity; NVARC’s four uncleared cases permit 70–90% if resolved favorably. These ranges are **not confidence intervals**. Forge’s stratum populations are 58 single, 144 sequential, 271 conditional, and 289 parallel; weighting their clearance rates gives **88.1% across these 762 tasks**. The remaining 107 analogy/overlay/interactive families were not formally rated, giving a whole-pool extrapolation of **77.3–89.6%**, before sampling uncertainty. The two serialization exclusions are subjective curriculum judgments, not incorrect labels.

## Problem tasks

Coordinates below are zero-based.

| ID | Problem | Evidence |
|---|---|---|
| Forge `syn_recolor_unique_largest_02f1ff0a9517` | Underidentified selection | All four train maxima have seven cells. “Recolor largest” and “recolor size seven only” fit every pair; test maximum is six and predictions differ. |
| Forge `syn_conditional_mirror_axis_or_complete_quarter_turn_orbit_017b5e10e4cc` | Underidentified orbit | Only one demonstration exercises the orbit branch, with a reflection-symmetric seed. Four rotations and all eight square symmetries fit all training; asymmetric test seed separates them. |
| Forge `syn_parallel_extend_directed_rays_and_draw_nested_frames_by_count_00f9bbe4ac12` | Constant-count shortcut | Nested-frame marker count is two in every demonstration, one at test. Fixed-two and count-controlled programs both fit all four train pairs. |
| Forge `syn_complete_axis_mirror_then_row_run_serpentine_tape_00195c38c131`, `syn_mirror_axis_then_row_run_serpentine_tape_0157fd5a9e12` | Serialization / weak family coverage | Row direction depends on foreground-run parity plus background recoding. In the latter, every nonempty train/test row has odd run count: ordinary horizontal reflection suffices. Stored answers match descriptions exactly. |
| `nv2_re_arc_eval_0010_598732` | Strong test-label concern | Six demonstrations support chaining rectangles diagonally. Test has a 2×2 green rectangle and 7×19 orange rectangle; answer contains **197 background cells, one green, zero orange**. A background/foreground majority reversal is a plausible implementation cause, not a verified generator diagnosis. |
| `nv2_nvarc_training_0002_941425` | Unseen color mapping | Training rectangle colors are 3 and 6; test color is 2. Stored inner ring/core colors 4/1 have no demonstrated mapping. Two programs differing only on unseen-color behavior fit every train pair and disagree at test. |
| `nv2_nvarc_training_0019_371525` | Opaque representation | A rectangle maps to a 4×3 bitmap. Width-only lookup fits all five demonstrations and the repeated test width 11, but the encoding rule remains unexplained. |
| `nv2_code_offspring_0051_931136` | Crop unresolved | Main-object extraction is evident, but asymmetric margins are not: train 1 lacks the bottom clearance present in trains 2–3. Candidate crop fails train 1 and test. No proven label error. |
| `nv2_nvarc_training_0048_826163` | Unresolved | Empty-frame selection is apparent; packing and edge-stripe ordering were not fully recovered. |
| `nv2_nvarc_full_0032_461930` | Unresolved | Red projections are apparent; combined wall/marker behavior was not fully recovered. |
| `1acc24af` | Unresolved | Blue contour controls which gray objects turn red; exact selection criterion not established. |

NVARC also has substantial **rule repetition**: five sampled `arc_one_point_five` tasks use the same component-count histogram, two use the same glyph recoloring, and two use the same projection rule. Their individual IDs and programs are recorded. Deduplicate or cap these rule groups; nine IDs represent only three mechanisms. Repeated outputs alone are not evidence of leaked answers.

## Evaluation resemblance

I used the local 116-entry description catalog only for semantic triage, then directly inspected 17 evaluation challenge sets, including all four missing catalog entries. No full-rule near-copy was confirmed; this is not an exhaustive contamination clearance, especially for unresolved candidates.

Two close relatives deserve provenance attention: `a04b2602` versus evaluation `71e489b6` both surround interior anomalies, but the evaluation also removes exterior noise; `d4c90558` versus `89565ca0` both emit sorted per-frame histograms, counting dots versus compartments. Forge periodic repair versus `135a2760`, and diagonal connection versus `db695cfb`, share primitives but omit the evaluation tasks’ panel structure or triggered secondary rays. Prefixes such as `re_arc_eval` are not themselves evidence of ARC2 evaluation contamination.

## Forge families to exclude

Withhold pending distinguishing demonstrations: **`recolor_unique_largest`**, **`conditional_mirror_axis_or_complete_quarter_turn_orbit`**, and **`parallel_extend_directed_rays_and_draw_nested_frames_by_count`**. Vary maximum sizes/counts and include asymmetric orbit seeds.

Exclude from this curriculum: **`complete_axis_mirror_then_row_run_serpentine_tape`** and **`mirror_axis_then_row_run_serpentine_tape`**, for arbitrary row serialization and unexercised parity behavior. Conversely, sampled `bbox_origin_tape` and `empty_line_packed_tape` perform understandable spatial translation/packing and were retained.

## Five-line summary

- Forge: 40/40 labels match, but only 35/40 samples clear the stricter curriculum screen.
- ARC2train: 19/20 clear; hold the unresolved contour-selection task.
- NVARC: 14/20 clear; quarantine the rectangle-label and unseen-color cases.
- Cap repeated NVARC mechanisms; retain unresolved cases as unknown, not mislabeled failures.
- No full-rule evaluation copy confirmed; semantic review and population estimates remain limited.
