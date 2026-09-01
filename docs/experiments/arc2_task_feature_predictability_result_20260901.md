# ARC-2 visible task-feature routing result

## Decision

Do not deploy a learned correctness router from the current 30-task evidence.
The label-free task features are useful for estimating runtime, but the
quality-ranking rules selected on dev15 did not generalize to confirm15 and did
not beat the existing visible-size shortest-job-first reference.

## Frozen evidence

- Result: `eval_out/arc2_task_feature_predictability_20260901/result.json`
  (`1016df5ab33a41864547ffb7756b8f8f70e9eeb00c454d0e500342d5972edde5`).
- Analyzer: `scripts/analyze_arc2_task_feature_predictability.py`
  (`8750f40c5aeaddb5be6e2964ee0e887fada5791149850d864187f8839d4460c2`).
- Panel: frozen full30, split into dev15 for rule selection and confirm15 for
  one-shot evaluation. All candidate features are computable from training
  pairs and test inputs only.

## Findings

Visible size predicts runtime, not correctness:

- compact serialized task length versus Qwen seconds: Spearman
  `rho=0.5648`, `p=0.00115`;
- visible cells versus Qwen seconds: `rho=0.5473`, `p=0.00175`;
- training-pair count versus Qwen seconds: `rho=0.4551`, `p=0.0115`;
- maximum input area versus Qwen seconds: `rho=0.3905`, `p=0.0329`.

The strongest apparent correctness feature was fewer distinct colors versus
exact solve (`rho=-0.3604`, `p=0.0504`), which is only borderline evidence in
30 tasks. The univariate rule selected on dev15—ascending mean input color
components—had ordering utility `0.6955` on dev15 but only `0.4638` on
confirm15. The standardized ridge router was worse: dev leave-one-out utility
`0.2879` and confirm utility `0.4624`. Ascending visible cells, the existing
label-free SJF reference, achieved `0.5182` on dev15 and `0.5759` on confirm15.

## Deployment consequence

Keep visible-size scheduling because it improves completion timing and is
stable, cheap, and label-free. Do not use the learned score to skip Qwen or to
route hidden tasks among NVARC, LLaDA, DRM, or OpenCode. A future solver router
needs a much larger task-disjoint outcome matrix and must predict marginal
official points per GPU-second, then pass a disjoint confirmation gate.
