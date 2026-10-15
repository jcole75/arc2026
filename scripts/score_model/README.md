# C6 expected hidden pass@2

This is a CPU-only probability model of aggregate scores. It generates no ARC
answers and accesses no GPU, API, SSH host, Kaggle service, or credentials.
Run modules from the repository root, using Python's standard library.

`build_curves.py` calls the existing `order_policy_sim.simulate_schedule` on
saved public generation costs. It separately schedules first-only and
first-plus-follow-up pipelines. Gold is used only for host scoring afterward.
Both replays share one primary replicate. Equal-task and output weights are
retained; terminal returns and valid candidate availability are distinct.

`model.py` exposes `calibrate`, `expected`, `Parameters`, `Exposure`, and
`Dose`. Calibration solves for first-answer accuracy and NVARC correctness
conditional on a wrong first answer, given the NVARC-only rate, follow-up
rate and two historical coverage curves. It fits one expectation for the
36.94/38.61 replicates. The 34.03 entry includes displacement only when a
distinct follow-up is available; missing follow-ups retain NVARC.
An early bank may have better answers within the covered subset; its total
NVARC correctness mass is capped at the complete fast bank's mass.

`run.py` produces the central calibration, forecasts, stream/share table and
a finite parameter sensitivity grid. Grid ranges have no probability
weights and are not confidence intervals. Its min/max witnesses allow
checking which comparisons can reverse. Fast/partial quality, overlap and
KGMon behavior are declared assumptions, not recovered hidden labels.

Example (all generated files belong outside Git, on the run volume):

```bash
c6_base=/media/jcole75/8T/arc2026-runs/promptopt/27b
c6_out=/media/jcole75/8T/arc2026-runs/task_c6_20261011
python3 -m scripts.score_model.build_curves \
  --challenges data/arc-agi-2_evaluation_challenges.json \
  --solutions data/arc-agi-2_evaluation_solutions.json \
  --records "$c6_base/direct_xhigh_uncapped_a1_chain3_eval120_modelsampling_gh200_20261008/records.jsonl" \
  --followups \
    "$c6_base/second_guess_alt16k_chain3_eval120_vllm030_gh200_20261008/records.jsonl" \
    "$c6_base/second_guess_alt16k_seed2000_chain3_eval120_vllm030_gh200_20261009/records.jsonl" \
  --rates 12=308 16=370 18=395 32=264 32=328 16=308 16=328 \
  --out "$c6_out/curves.json"
python3 -m scripts.score_model.run --curves "$c6_out/curves.json" --out "$c6_out"
python3 -m unittest discover -s scripts/score_model -p 'test_*.py' -v
```

The dated report `docs/experiments/task_c6_20261011.md` records assumptions,
equations, exact commands, numeric tables, uncertainties and the notebook
recommendation. No weights, raw generations or analysis outputs are tracked.
`bash scripts/score_model/reproduce.sh` rebuilds the artifacts, runs tests,
checks the shared C3 scheduler points, and writes the provenance manifest.

`python3 -m scripts.score_model.c22` adds the 2026-10-14 offline update:
37.08-anchored overlap fits, separate failed-n24 diagnostics, 360 tok/s C3
coverage curves, baseline-bound NVARC-93k holdout30 confidence curves and task
cross-fitting, and token-conserving routing projections. It reads the 10-15
score from the local ledger when numeric; a pending score leaves first-answer
quality unidentified. Confidence-only routing and dropping SG are separate
counterfactuals. Statistical confidence intervals, conditional projection
intervals, and unweighted assumption envelopes are explicitly distinguished.
No original4B evaluation/holdout confidence is used. It writes only to
`/media/jcole75/8T/arc2026-runs/task_c22_20261014/` by default and does not
build notebooks or enable a router. Tests: `python3 -m unittest
tests.test_score_model_c22 -v`. See `docs/experiments/task_c22_20261014.md`.
