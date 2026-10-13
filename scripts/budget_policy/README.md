# C11 offline budget-policy simulator

All generation inputs and output artifacts stay outside Git. The simulator
does not load model weights, call a model, import CUDA, or use a paid API.
`fetch_saved.py` is a separate, read-only SSH copy of compact saved artifacts;
the actual analysis works offline.

```bash
python3 scripts/budget_policy/fetch_saved.py \
  --out /media/jcole75/8T/arc2026-runs/task_c11_20261012/remote
bash scripts/budget_policy/reproduce.sh
```

`run.py` evaluates 88 predefined policies at 15M/18M/22M aggregate token
capacity, scans representative policies at every integer budget from 12M to
24M, and performs nested task-level cross-validation. Primary completion
records, answers, prompt features, and follow-up records stay paired by task
and test index. All outputs/seeds of a task share its validation fold.
The reference is SHA-verified against the saved default-full arm, rather than
counted as another independent replicate.

The cheap feature vector contains fresh prompt tokens/characters, grid areas
and maximum dimensions, training-pair count, test-input count, area ratio,
and test index. Exact prompt tokens use a local tokenizer with the observed
52-token chat-template allowance. Fixed ridge shrinkage is 20; predictions
are out of fold, with monotone cap utility/cost constraints. Inner task folds
select policies; outer task folds evaluate selection without heldout labels.
Source-task bootstrap draws 120 tasks and doubles each donor for a 240-task
proxy. Intervals condition on the saved primary seed and fitted predictions;
they do not calibrate hidden-task or hardware/protocol transfer uncertainty.

For custom replay, import `Policy`, `simulate`, and `score` from `sim.py`.
`simulate(task_ids, challenges, arm, predictions, raw, policy, budget, ...)`
accepts any positive budget, the four caps 49152/65536/81920/102400 (or
`adaptive_cost`/`adaptive_utility`), and `smallest`/`prompt`/`predicted_cost`/
`tokens_to_solve` ordering. Retry choices are `none`, `inline_sg`,
`deferred_sg`, `full_all`, `full_unparsed`, and `full_unsure`. Admission's
`skip` threshold is predicted correct outputs per 100k completion tokens.
The simulator and retry selection do not receive evaluation solutions;
`score` reads them only after dispatch finishes.

Capacity is B tokens over 40320 seconds, with 24 fixed-speed task lanes by
default. The 1500-second launch reserve, 60-second hard-stop reserve,
49152-token minimum useful first turn, 2048-token SG floor, and nominal
30-token/s deadline cap match the notebook. In-flight tokens consume capacity;
unfinished answers do not score. Idle lanes and the first-pass barrier consume
time, so a deferred second pass cannot spend all apparent unused tokens.

Cap replay is exact for unchanged requests. Frozen later-chain replay is a
counterfactual approximation when a previous turn changes; `fresh` substitutes
saved independent fresh responses and withholds unpaired SG replays, while
`drop` withholds affected grids and their SG launches. Neither is a proven
counterfactual or mathematical bound. `supplement.py` screens all 88 policies
again at nominal and ±30% completion lengths and measures paired retry cost/rescue.
Fresh full retries always get 102400 tokens, including after a shorter first-pass cap.

Artifacts: `analysis.json`, `screen.json`, `oof_predictions.json`,
`supplement.json`, `tables.md`, `manifest.json`, `audit.json`,
`final_manifest.json`, and the builder dry-run receipt.
The dated experiment report gives the exact flags and evidence limitations.
