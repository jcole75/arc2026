# ARC-AGI-2 decision review — September 13, 2026

Recommendation: continue for one tightly scoped, seven-day decision sprint, rather than continue the current open-ended OpenCode program. Gold is still plausible from our existing score position, but the present research trajectory does not demonstrate a path to it. If the sprint cannot show a reproducible net benefit to the complete submission, stop active exploratory GPU spending and preserve the best entry. This is a proposal; it does not replace the active formal goal or authorize terminating resources.

## The actual competitive position

Authenticated Kaggle submissions and the complete public leaderboard were refreshed at approximately 15:22 UTC. The [evidence snapshot](/home/jcole75/arc2026/eval_out/research_review_20260913/REVIEW_EVIDENCE.json) binds the downloaded data. This corrects the misleading picture obtained from looking only at the most recent submissions.

| Measure | Verified observation |
|---|---|
| Current best public score | **32.36**, rank **67 / 1,987 teams** |
| Submission producing that score | **52337198**, May 5, 2026; `rescore = both, MAX_SECONDS_PER_KEY = 1320`, version 2, scriptVersionId **316667294** |
| Time without a new best | **131 days**; **114 submissions** since that entry, **110 with scores**, none better |
| Best later scored submission | **30.42**, May 18; recent 4B-family best **30.28** |
| Recent Qwen93k + DRM result | **30.14**, September 8; another version **28.19**, September 11 |
| Standalone OpenCode progression | **5.00** August 28 → **2.50** September 6 → **9.58** September 10 → **6.53** September 12 |
| Latest NVARC/Giotto submission | **56196132**, runtime failure; API `COMPLETE` with `errorDescription` and no score |
| Current rank-13 public score | **33.47**, only **1.11 percentage points** above our best |
| Current rank 8 / rank 1 | **35.42 / 76.94** |

The May 5 title includes `2b` in its URL, but a filename is not proof of the model architecture. Recover the exact source, data/model versions and settings before using it as the experimental baseline. Its [scored notebook version](https://www.kaggle.com/code/jcole75/2b-2048-steps-w-new-and-fixed-data?scriptVersionId=316667294) is identified by the API. The public leaderboard's last-submission date is not the date of the best score.

![Actual competition score history](/home/jcole75/arc2026/eval_out/research_review_20260913/competition_score_history.png)

Kaggle's medal rule gives 10 plus one additional gold place per 500 teams, rounded down: nominally 13 places at 1,987 teams, soon potentially 14. Several entries tie at 33.47. This is a current public-leaderboard reference, not a predicted final private cutoff. A selected best among 156 submissions also carries selection optimism; reproducing its quality matters. A practical planning target is **36–38 public points with sound independent validation**, not barely matching today's 33.47. This target is a buffer we propose, not an estimate of the eventual medal threshold. [Kaggle medal rules](https://www.kaggle.com/progression/competitions), [live leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/leaderboard).

## What has progressed, and what has not

OpenCode has a real capability signal: its best standalone hidden score rose to 9.58, and some RLM public-evaluation runs solve tasks that ordinary short runs miss. The source-disjoint diagnostic c15/65k run produced **13/43 outputs in one GH200 hour**. Its c16 counterpart produced **6/43**, with much of the difference explained by unfinished tasks. The current visible-SJF c16 arm was still running during this review, with **8/43 and 11/30 task groups recorded** at its latest checkpoint. These observations justify investigating allocation, but are not a confirmed competition gain.

Physical deployment remains poor. The matched c8 L4 test produced **1/40** versus GH200 **7/40** around one charged hour; the newer c16 L4 run produced **2/43**, one completed task, before its one-hour cutoff. The c8 paired task-time ratios varied from **1.47× to 3.37×**; the one completed c16 task was **4.21×** slower on L4. There is no defensible single GH200→L4 score multiplier. Warm/cold startup, batch limits, tensor parallelism, long-context prefills, trajectories and task admission all matter. See [c8 calibration](/home/jcole75/arc2026/docs/experiments/opencode_gh200_l4_matched_c8_calibration_20260913.md) and [c16 terminal evidence](/home/jcole75/arc2026/docs/experiments/opencode_rlm_disjoint30_c16_calibration_20260913.md).

The broader speculative branches have not earned more competition budget. The matched stage-aligned GRPO comparison did not improve its support-fold score. DiffusionGemma's 3,840 source-disjoint ARC-1 code samples yielded no training-verified program, despite successful in-sample fitting; its paired three-task visible-only TTT gate produced 0/3 oracle-at-256 in both arms. Recent local 9B repairs consumed their output budgets without delivering a complete solver. These are negative results for the tested recipes, not impossibility proofs. They argue against more generic training or sampling before a cheap mechanism test succeeds. See [DiffusionGemma mechanism gates](/home/jcole75/arc2026/docs/experiments/diffusiongemma_september13_mechanism_gate.md) and [September 7 research review](/home/jcole75/arc2026/docs/experiments/opencode_research_direction_review_20260907.md).

The central missing result is **net additional correct outputs from OpenCode when added to a frozen strong primary under the same total clock**. Standalone score, a training pass, a historical oracle union, and completed infrastructure do not answer that question.

## Why the method needs to change

1. **We lost contact with the strongest complete baseline.** The recent research narrative centered on approximately 30-point 4B configurations without first recovering the 32.36 May entry. A newer model/checkpoint is not automatically a better competition system.
2. **We optimized a component target.** “OpenCode 40% at half the original time” can reject a useful three-point residual solver or celebrate a solver that replaces more valuable primary compute. The full submission's net score under 12 hours is the decision metric.
3. **Too many small, exposed comparisons.** Fifteen-task panels are useful rejection tests, but a one-task swing, changed task order, varying serving settings and repeated seed searches make promotion unreliable. Outputs within one task are correlated. Keep output-weighted official scoring, but assess uncertainty by resampling whole tasks and report paired wins/losses.
4. **Infrastructure acceptance was too weak.** The newest Giotto timeout confirms that valid predictions on a visible smoke do not prove enforced termination in the hidden run. Deadline supervision and durable publication are prerequisites, not evidence of model-quality progress.
5. **Research overhead and GPU occupancy became surrogate accomplishments.** I have spent too much effort keeping experiments and reporting machinery moving without demanding a measured gain to the final system. Keep sufficient provenance and monitoring, but stop generic concurrency grids, new dashboard architecture and emulation work unless they answer the next promotion decision.

## Timeline, clocks and resources

There are **50 days until November 2**, the final submission deadline. Entry/team merging closes **October 26**; results are announced **December 4**. September 30 is an ARC-AGI-3 milestone, not an ARC-AGI-2 submission deadline. [Official ARC-AGI-2 timeline](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/overview/abstract), [ARC Prize dates](https://arcprize.org/competitions/2026).

The ARC-AGI-2 notebook cap is **12 hours**, offline. Four L4s provide **96 GB aggregate GPU memory**, not a single unified memory device. Reserve setup, model transition, verification, final publication and bounded teardown within that same wall clock. Do not allocate 8.5 hours to a primary and treat a separately measured 12-hour OpenCode score as the remaining 3.5-hour contribution. Use actual challenge cardinality; never infer hidden coverage from the visible placeholder test file or assume all hidden tasks equal the local 120-task public evaluation. Kaggle explicitly obfuscates completion time by up to ten minutes, so displayed completion time is not an exact profiler. [Official code requirements](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/overview/abstract).

Vast currently reports **$3.47 credit and no active instances**. The explicitly checked stopped four-L4 instance still costs about **$2.33/day in disk storage**; another historical storage charge was not verified live in this snapshot. This consumes nearly half the requested $5/day envelope before compute. Provider charge buckets do not establish an exact local-day invoice. Consolidate verified archives and review whether to release retained disks before buying further compute; do not destroy them without the required scoped authorization. No new Vast or Kaggle run was launched by this review. Lambda runway was not refreshed here, so this document makes no current credit claim for it.

## Proposed seven-day recovery sprint

**September 13–15: recover the actual baseline and stop regressions.** Bind the May 5 source/model/data versions, recover its settings, and compare it with the current 4B baseline on the same frozen 30-task diagnostic. Save time-indexed predictions so primary scores at several time allocations come from the same execution where possible. Verify setup-to-shutdown deadline behavior using fault injection before an expensive physical run. Do not tune to the hidden leaderboard or assume the historical best is repeatable.

**September 15–18: test only two routes.** Route A improves primary throughput or candidate selection while preserving its demonstrated quality. Route B adds one fixed OpenCode policy to that primary, measuring **new correct outputs minus previously correct outputs lost**, all within the same clock. Select residual jobs and candidate replacements using only visible inputs, training verification and primary generation signals; use query labels solely for host evaluation. Show an oracle union only as a diagnostic upper bound, never as a deployable score. If no timestamp-compatible primary/OpenCode traces exist, generate the matched traces instead of repeatedly measuring OpenCode alone.

**September 18–20: confirm or stop.** Freeze the promising complete policy and evaluate on the existing separate confirmation15, retaining exposure disclosures, then conduct one bounded physical-L4 check that exercises task turnover and forced shutdown. A small panel is an engineering gate, not medal proof. Continue only if there is a replicated positive net effect across diagnostic and confirmation data, with a meaningful target of roughly **+2–3 absolute percentage points** at fixed total time, or a measured primary speedup of at least 20% whose saved time actually produces extra correct outputs. A speedup with no added score is not sufficient. Do not reject solely because one small sample misses a rigid percentage; use paired task evidence and the measured cost curve.

If that evidence fails to appear by September 20, recommend stopping active exploratory GPU spending, preserving the best valid competition entry and artifacts, and ending the open-ended RLM/GRPO/diffusion work. A teammate with a demonstrated complementary solver could be a separate route before the October 26 merge deadline, but no one has been contacted. If the sprint succeeds, spend the remaining weeks confirming the combined gain, adding a second unseen diagnostic if feasible, and hardening the final notebook. Aim to freeze the main candidate by mid-October and leave at least a week for reliability rather than discover a deadline bug on November 2.

The proposed [replacement goal](/home/jcole75/arc2026/docs/experiments/arc_competition_replacement_goal_proposal_20260913.md) is intentionally tied to the complete entry. It remains a proposal pending the user's choice; the existing formal goal is neither marked achieved nor silently redefined.
