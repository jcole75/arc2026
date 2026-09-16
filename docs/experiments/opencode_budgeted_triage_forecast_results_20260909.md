# Direct 9B task-triage forecast audit — 2026-09-09

The direct Qwen3.5-9B screen produces usable forecasts, but the outcome evidence is still too small and selectively observed to justify automatic routing. Both fixed-budget solver seeds are now evaluated; no new screen run or threshold tuning is warranted on this evidence.

## Fixed inputs and screen coverage

The panel contains 15 public-evaluation-derived development tasks and 20 queries, with disclosed prior exposure. It is not the independent confirmation panel. The judge forecasts the fraction of queries a Qwen3.8-27B executable solver will solve within 1050.266322 seconds after task admission. Query outputs remain host-only. `expected_seconds` is an unvalidated conditional-success estimate, not a measured scheduling cost.

| Seed | Valid forecasts | Abstentions | Screen request time | Recorded tokens |
|---|---:|---:|---:|---:|
| 20260909 | 13/15 | 2 | 65.11 s | 84,709 |
| 20260910 | 11/15 | 4 | 61.32 s | 83,793 |

Screen times exclude server startup. Nine tasks have forecasts in both seeds: Spearman correlation is 0.6131, but the mean absolute probability change is 33.8 percentage points. These are repeated measurements of 15 task units, not 30 independent tasks.

## First solver seed: measured horizon

Seed09 stopped under its frozen budget policy after 1370.4523 startup-inclusive seconds (22.84 minutes). Five durable task checkpoints were published before their individual admission-plus-budget horizons. Those checkpoints banked 3/15 official top-1 and top-2 points. The remaining ten tasks had no eligible completed checkpoint. The publication drain is not additional scoring time.

For forecast calibration, the host ledger distinguishes observed budget failures from insufficient runtime evidence. Raw events prove that two additional tasks, `135a2760` and `a6f40cea`, were active beyond their respective horizons without a durable checkpoint. They are therefore observed zeros under the declared canonical-completed-answer policy. Eight other tasks lack that direct post-horizon evidence and remain unknown for calibration; their absence does not remove them from the 15-task official-score denominator.

| Calibration outcome | Tasks |
|---|---:|
| Solved within budget | 3 |
| Observed without a correct completed answer by budget | 4 |
| Insufficient evidence / censored | 8 |

Six of the seven observed outcomes have usable 9B forecasts. On those six, forecast MSE is **0.15947**, versus **0.25** for the fixed uniform 0.5 baseline; rank correlation is **0.4020**. The fixed, untuned 0.5 cutoff would miss one of the three observed solves (`7ed72f31`, forecast 0.35). The two highest forecasts among this observed subset correspond to solves.

These statistics are conditional on the observed subset and may be biased: eight outcomes are not eligible, including high-confidence forecasts. They do not establish a whole-panel ranking benefit or a solves-per-hour improvement. The screen's substantial seed variation is an additional reason to keep it in shadow mode.

## Second solver seed: measured horizon

Seed10 admitted all 15 tasks and was intentionally budget-censored at the latest admission plus the 20-second publication drain. Its per-task budget was 1050.266322 seconds, the supervisor recorded a real `BUDGET_RESULT.json` with a SIGTERM to the verified generation child, and no normal `COMPLETED` marker was observed. The canonical host-only ledger contains four eligible task checkpoints and eleven unknown/censored tasks.

| Task | Host outcome by budget | Top-2 credit | Direct 9B forecast |
|---|---|---:|---:|
| `2ba387bc` | solved within budget | 1.0 | 0.98 |
| `bf45cf4b` | solved within budget | 1.0 | abstain |
| `dbff022c` | not solved after adequate budget | 0.0 | 0.85 |
| `dfadab01` | not solved after adequate budget | 0.0 | 0.95 |

The seed10 fixed-horizon result is therefore **2/15 top-2 lower-bound credits**. Three of the four observed tasks had forecasts, yielding MSE **0.5418** versus **0.25** for the fixed uniform 0.5 baseline. Spearman rank correlation is **0.8660** over only three rankable pairs. There are no false negatives among the available forecasts at the fixed 0.5 midpoint, but the positive task `bf45cf4b` was abstained and is excluded from that statistic. This is a tiny descriptive cohort, not evidence of a useful routing rule.

## Source equivalence audit

The two prepared seed bundles were compared by content and recorded in the audit-only receipt:

`/media/jcole75/8T/arc2026-runs/opencode_budgeted_triage_forecast_results_20260909/SEED_SOURCE_EQUIVALENCE.json`

Each `SHA256SUMS` file contains 31 entries. After excluding the three seed-bound metadata files `PLAN.json`, `COMMANDS.json`, and `INPUT_RECEIPT.json`, the remaining **28 file paths are byte-identical** between seeds and every actual hash matches its bundle manifest. This is 24 shared solver source files plus the shared panel/runtime/challenge inputs. `SOURCE_PANEL_MANIFEST.json`, `SOURCE_RUNTIME_RECEIPT.json`, `challenges.json`, and `empty_baseline.json` are identical as well.

The raw command receipts differ only in seed-specific run and bundle paths, capture ports, run IDs, seed, and their derived `argv_sha256`; after replacing those run namespaces, the solver flags and checkpoint contract are identical. `INPUT_RECEIPT.json` differs only at `/run_seed`. The two plans contain the same 24-file source snapshot and source-snapshot hash, but their plan hashes, `source_bundle_sums_sha256`, and `source_bindings_sha256` intentionally differ because the seed-bound metadata and `SHA256SUMS` differ. The equivalence receipt does not rewrite or bypass those producer fingerprints, and each outcome ledger remains bound to its own exact plan.

## Combined interpretation and decision

The repeated fixed panel gives 3/15 top-2 lower-bound credits for seed09 and 2/15 for seed10. These are separate repeated-seed measurements of the same 15 tasks; adding them into a 5/30 official score would double-count task identities and ignore censoring.

The direct 9B signal is operational and inexpensive. Its first-seed partial join is better than a uniform probability baseline, while the second-seed partial join is worse; both joins have too few observations for calibration. Seed agreement is only moderate with a large 33.8-point mean shift. Keep the screen in shadow mode, retain abstentions and unknown/censored outcomes as such, and do not promote routing or tune a cutoff. A later routing claim needs a larger fixed-budget outcome sample and a held-out confirmation panel.

## Evidence and reproduction

Artifact root: `/media/jcole75/8T/arc2026-runs/opencode_budgeted_triage_forecast_results_20260909/`.

- `ROOT_SEED09_CANONICAL_LEDGER.json`: seven observed seed09 outcomes, three top-2 points, eight unknowns; SHA-256 `fd4d91acf49f674b18f8b928db9315c4a4f7a93f25ca2cd695a7d06286337b01`.
- `FORECAST_EVALUATION_DIRECT9B_SEED09_OBSERVED7.json`: six joined seed09 forecast/outcome pairs; SHA-256 `086cc08cfc34e69db4c660e34106eba45d70033e4327261fa9d626d047d1764d`.
- `ROOT_SEED10_COMPLETED_LEDGER.json`: four observed seed10 outcomes, two top-2 points, eleven unknowns; SHA-256 `00c321fe60843ef441856c24c461f89276f31073ef6a05eacb8ad69844378386`.
- `FORECAST_EVALUATION_DIRECT9B_SEED10_COMPLETED.json`: three joined seed10 forecast/outcome pairs; SHA-256 `8c6f15b8bea7fe25e626d49e4014caefa09306fbfc908e5a9c0f86484058852a`.
- `ROOT_HORIZON_EVENTS.json`: label-free raw-event metadata with per-file hashes and task-relative horizons.
- `ROOT_SEED09_HORIZON_OBSERVATION.json`: two directly proven active-through-budget seed09 tasks; no extrapolation for the other eight.
- `SEED_SOURCE_EQUIVALENCE.json`: content-level source equivalence and command normalization receipt; SHA-256 `a6df58456a3df610f6008d0793fd4b5e88a87df42d73b4a1f84c80d1e42ef6fd`.

The direct screen sources are:

- seed09: `/media/jcole75/8T/arc2026-runs/opencode_local9b_judge27_screen_development15_20260909_direct_retry1/SUMMARY.json`, SHA-256 `ec1007e72dde199b3b11cda7499dbf6d457434ddcc319e28fc9766b9b8578190`.
- seed10: `/media/jcole75/8T/arc2026-runs/opencode_local9b_judge27_screen_development15_20260910_direct/SUMMARY.json`, SHA-256 `0f182d27757208958e48afc74b1ecd4de14687c57bb02eed530423ecb7635157`.
- paired agreement: `/media/jcole75/8T/arc2026-runs/opencode_local9b_direct_screen_paired_20260909/AGREEMENT.json`, SHA-256 `b4be6a7f4524e7032d24d0d176f9457b0a71dd307e4ed95fe3a24a17e9438951`.

The host-only evaluator commands were:

```bash
python3 scripts/evaluate_opencode_task_triage_forecast_20260909.py \
  --panel-manifest /media/jcole75/8T/arc2026-runs/opencode_task_triage_development15_20260909/PANEL_MANIFEST.json \
  --forecast-root /media/jcole75/8T/arc2026-runs/opencode_local9b_judge27_screen_development15_20260909_direct_retry1 \
  --outcome-ledger /media/jcole75/8T/arc2026-runs/opencode_budgeted_triage_forecast_results_20260909/ROOT_SEED09_CANONICAL_LEDGER.json \
  --output /media/jcole75/8T/arc2026-runs/opencode_budgeted_triage_forecast_results_20260909/FORECAST_EVALUATION_DIRECT9B_SEED09_OBSERVED7.json

python3 scripts/evaluate_opencode_task_triage_forecast_20260909.py \
  --panel-manifest /media/jcole75/8T/arc2026-runs/opencode_task_triage_development15_20260909/PANEL_MANIFEST.json \
  --forecast-root /media/jcole75/8T/arc2026-runs/opencode_local9b_judge27_screen_development15_20260910_direct \
  --outcome-ledger /media/jcole75/8T/arc2026-runs/opencode_budgeted_triage_forecast_results_20260909/ROOT_SEED10_COMPLETED_LEDGER.json \
  --output /media/jcole75/8T/arc2026-runs/opencode_budgeted_triage_forecast_results_20260909/FORECAST_EVALUATION_DIRECT9B_SEED10_COMPLETED.json
```

Earlier five-outcome results and the obsolete Qwen3.8 shadow-screen audit remain as historical artifacts. They are not used for the current direct-9B claims.

## Fixed visible-feature baselines

The follow-up host-only analysis compares four prespecified ascending rankings: total visible cells, maximum grid area, training-pair count, and mean palette size. All features use visible challenge grids only. None is reliably associated with the selectively observed outcomes across both seeds. The direct-9B rankings sometimes look stronger, but only six and three known outcomes can be joined, respectively; a fixed random ranking also appears strong on the three/four-outcome subsets. These correlations cannot justify excluding tasks or assigning a confidence cutoff.

Top-k accounting preserves missing outcomes and the full 15-task denominator. It does not treat unknown outcomes as failures or combine repeated task identities into an independent 30-task sample. The next solver comparison remains original OpenCode followed by the frozen single-call pseudocode teacher/coder experiment; routing stays unpromoted.

Reproducible analysis, input hashes, conditional correlations and selected-task credit bounds are in `/media/jcole75/8T/arc2026-runs/opencode_visible_baselines_20260909/`: `analyze_visible_feature_rankings.py`, `VISIBLE_RANKING_BASELINES.json`, and `VISIBLE_RANKING_BASELINES.md`.
