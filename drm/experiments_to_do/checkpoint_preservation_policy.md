# DRM checkpoint preservation policy

Storage cleanup must preserve model lineage even when temporary training and
evaluation artifacts are removed.

## Protected by default

- **Every file under `/lambda/nfs/east-3/arc2026-drm/checkpoints/`.** This is
  the authoritative pretraining and pretraining-continuation checkpoint tree.
  Do not prune it without a new explicit instruction naming the checkpoint
  lineage and retention rule.
- The width-2,048 source lineage at
  `checkpoints/drm_w2048_edit_elastic_anchored_headtohead_from900000_20260801_repair5/`,
  including step 1,600,000.
- The entire conjoint-continuation tree at
  `checkpoints/drm_w2048_step1600k_conjoint_input_output_50k_20260808/`.
  This includes every 5,000-step checkpoint from 1,605,000 through 1,650,000
  in both valid 50k arms, as well as checkpoints in exploratory or invalid
  arms. Do not infer that an invalid result makes its checkpoint disposable.
- The width-1,280 pretraining lineage at
  `runs/drm_w1280_eos1_switchback_from400000/checkpoints/`, including all
  existing and future checkpoints through step 1,600,000.
- The five full-cohort TTT endpoints under
  `runs/drm_w2048_step1600k_conjoint_input_output_50k_full_eval_20260808/ttt/*/step_6250`.

## Cleanup allowed after the relevant phase or selection subphase is terminal

- Temporary batch-screen and CUDA-smoke model files after their selection
  reports have validated. Capacity and optimizer-screen weights may be removed
  immediately after the immutable selection JSON is written and verified;
  they need not remain through a later formal trajectory or evaluation that
  restarts from a protected source. Preserve their reports and telemetry.
- Optimizer recovery files named `training_state_step_*.pt` created by
  completed **TTT/post-training** runs, after the corresponding model endpoint
  and report validate. This permission does not extend into the authoritative
  `/checkpoints/` pretraining tree.
- Unevaluated intermediate RL checkpoints after metrics, diagnostics, and the
  selected/final model endpoint are retained.
- Regenerable compiler caches.

Before cleanup, require a terminal marker, check live process references, and
verify retained endpoints and summary/metrics after deletion.
