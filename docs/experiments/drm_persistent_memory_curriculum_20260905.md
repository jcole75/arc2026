# Persistent-memory denoising curriculum: local DRM pilot

Source: Mariia Drozdova's [thread](https://x.com/MariiaD_ML/status/2095602848155214240), linking [Diffusion as a Training Curriculum for Timestep-Free Iterative Reasoning](https://arxiv.org/abs/2609.01449).

The initial bookmark identification (Flow Reasoning Models) was wrong. Its drafted renoise-ranking generation code was **not launched**. The corrected experiment follows the persistent-memory curriculum idea instead.

## Mechanism and scope

The paper retains an uncorrupted hidden state through ordered denoising training rollouts, with truncated backpropagation. It removes clock conditioning and explores via the visible channel at inference. Its reported benchmarks are Sudoku and mazes, not ARC.

Our W1280 DRM already has a scratchpad across inference calls. Its ordinary training resets that state each denoising call and detaches the returned state. The dense configuration does not use explicit recurrent/timestep conditioning. The substantive change to test is therefore **training the scratchpad across multiple corruption levels**, not just disabling a clock.

This is a small pretrained-DRM adaptation pilot, not a faithful reproduction of the paper's continuous diffusion, Gaussian inputs, MSE objective, tiny architecture, or full training scale.

## Frozen pilot

- Six development tasks: first two groups in the historical g3 plan, not chosen using correctness. This is a reused development panel, not a fresh holdout.
- Start from identical saved g3/1750 adapted checkpoints.
- Frozen baseline, matched reset-memory continuation, persistent-memory continuation.
- Continuations: 24 AdamW updates per group, LR1e-5, batch1, four denoising calls per gradient window, 32-call ordered corruption episodes. First identity-view demonstration per task, with remaining demonstrations as leave-one-out support context.
- Identical demonstrations, corruption draws, objective and forward-call budgets in reset and memory arms. PAD ignored; EOS and colors have equal CE weight.
- Preserve gradients through warmup recurrences and across four denoising calls; detach between windows, reset at task/episode boundaries.
- Evaluate historical AIRV8/standard16-step decoding; trained arms also use a fixed 50% visible-token masking rate at 16 and64 steps. Scratchpad and input/support conditions remain uncorrupted.
- Save every submission before a separate host-side scorer is allowed query solutions. No hidden correctness feedback reaches training or generation. No automatic promotion.

## Execution

Initial root `drm_persistent_memory_curriculum_dev6_20260905` failed on a missing derived `preds` field before completing generation; no scoring ran. Raw model logits now explicitly produce argmax predictions, matching the normal loss-wrapper readout.

Retry1 was stopped before scoring: loader batch1 produced empty demonstration context. Retry2 failed a support-coverage assertion. Retry3 built correct contexts but failed on uint8 token indices. These partials remain preserved and unscored. The corrected builder loads complete identity-view demonstration spans, excludes the first/target example from support, asserts nonempty contexts, and casts token indices to int64.

Active root: `/media/jcole75/8T/arc2026-runs/drm_persistent_memory_curriculum_dev6_retry4_20260905`.

User service: `arc-drm-memory-curriculum-dev6-retry4-20260905.service`, with a 5400-second bound. Launcher checks NVML and competing controller patterns twice, 15 seconds apart. Existing external coordinators and the reporting-only consolidation process remain untouched. No remote GPU, rental, or Kaggle action.

Status: **terminal, independently audited, inconclusive training signal**. Five CPU checks pass, including a real nonzero gradient through the incoming scratchpad and uint8-index conversion with target exclusion. Scheduled follow-up `audit-local-drm-memory-curriculum` is paused after terminal reporting; it does not revive the general ARC monitor.

## Terminal audit

All seven arms covered six tasks / ten queries. SHA256SUMS and generation prediction hashes passed. An independent scorer exactly reproduced the recorded scores. Saved support contexts had 5/2/1 and3/2/1 demonstrations, with no exact target input/output pair duplicated in context.

| Arm | Official top1 /6 | Official top2 /6 | Exact tasks top1/top2 | Query hits top1/top2 | Evaluation seconds |
|---|---:|---:|---:|---:|---:|
| Frozen standard16 | 2.0 | 2.5 | 2 / 2 | 3 / 4 | 55.86 |
| Reset standard16 | 2.0 | 2.5 | 2 / 2 | 3 / 4 | 53.99 |
| Reset constant16 | 2.0 | 2.5 | 2 / 2 | 3 / 4 | 53.18 |
| Reset constant64 | 2.0 | 2.5 | 2 / 2 | 3 / 4 | 213.43 |
| Memory standard16 | 2.0 | 2.5 | 2 / 2 | 3 / 4 | 53.96 |
| Memory constant16 | 2.0 | 2.5 | 2 / 2 | 3 / 4 | 53.85 |
| Memory constant64 | 2.0 | 2.5 | 2 / 2 | 3 / 4 | 215.04 |

No per-task gains or losses. Exact tasks were7666fa5d and221dfab4. Top2 additionally hit query0 of36a08778. Other query hits remained absent. Total generation wall760.88s (12m41s); peak allocated12,237,139,456 bytes (11.40GiB). Training took26.19s reset and26.04s memory across the two groups; these are attempted optimization times, not evidence of effective learning.

**Critical limitation:** all96 logged training losses were exactly0.0. Every one of27 saved model tensors in each continuation checkpoint was byte/tensor-identical to its starting checkpoint. Reset and memory arms therefore did not learn anything. Standard submissions were identical to the frozen baseline; the two constant-noise policies changed predictions but not scores, and reset/memory predictions matched within each policy.

Classification: `INCONCLUSIVE_TRAINING_SIGNAL_NO_WEIGHT_CHANGE`, promotion=false. This does **not** reject persistent-memory training or the paper. The selected already-adapted demonstrations plus softmax CE supplied no useful optimization signal. Before a further experiment, require a nonzero-loss/nonzero-gradient/actual-weight-delta preflight on the intended training data, use a suitable nonsaturated objective (the source DRM uses stablemax CE), and include a broader training curriculum. No successor GPU run was launched by this monitor.

Independent audit: `docs/experiments/drm_persistent_memory_curriculum_20260905_audit.json`, generated by `scripts/audit_drm_memory_pilot.py`. Original sealed archive remains unchanged.

## StableMax learning preflight

The follow-up at `/media/jcole75/8T/arc2026-runs/drm_memory_stablemax_preflight_20260905` is terminal and passed. It used the first cohort's same adapted checkpoint and a demonstration-only target, with two updates of four calls per arm. No query evaluation or scoring occurred. The isolated runtime retains the full-gradient warmup and carried-memory patch; production runtime and previous archives were not edited.

`scripts/drm_memory_learning_preflight.py` fails closed on zero/nonfinite loss, zero/nonfinite parameter gradients, missing carried-memory gradients, unexpected cross-call gradients in the reset control, or unchanged parameters. StableMax loss was about0.0034 and the carried-memory gradient norm about5.5e-8. Both arms changed parameters. This resolves the zero-signal implementation issue but is not performance evidence. The next matched curriculum must broaden demonstration targets beyond the first identity-view example and independently audit predictions and costs after generation freezes.

The five existing CPU regression tests passed again. The bounded preflight service exited successfully; no Kaggle, Vast, or GH200 action was taken.

## All-demonstration StableMax comparison

Launched `arc-drm-memory-stablemax-all-demo-dev6-20260905.service` with a5400-second hard bound into a new root `/media/jcole75/8T/arc2026-runs/drm_memory_stablemax_all_demo_dev6_20260905`. Six CPU tests pass, including coverage of every demonstration with target exclusion. The prior zero-signal archive is untouched.

This keeps the same six development tasks, initial adapted weights, LR1e-5,32-call corruption episodes and four-call gradient windows. Every identity-view demonstration now becomes a target with leave-one-out peer support; each gets eight updates. Both arms therefore receive the same expanded target set and compute budget. StableMax replaces ordinary softmax CE. Each update verifies nonzero loss and finite positive parameter-gradient norm, as well as a positive cross-call memory gradient only in the persistent arm. Actual parameter changes must be present before a trained arm may evaluate. Per-update learning diagnostics and weight deltas are retained for independent auditing.

All seven evaluation policies are unchanged for comparison with the original pilot. All generation finished before the separate scorer received solutions. This is development evidence, not a fresh holdout or a full reproduction of the paper.

### Audited StableMax result

The run exited successfully. Independent audit verified the archive manifest, frozen script/runtime/checkpoint hashes, all20 demonstration targets and target exclusion,320 nonzero-loss updates, positive parameter gradients, positive cross-call gradients only in the memory arms,22 changed tensors per trained checkpoint, and exact agreement with independently recomputed scores.

| Training | Standard top2 /6 | Constant16 top2 /6 | Constant64 top2 /6 | Training seconds, both groups |
|---|---:|---:|---:|---:|
| Frozen | 2.5 | — | — | 0 |
| Reset | 2.5 | 2.5 | 2.5 | 94.94 |
| Persistent memory | 3.0 | 3.0 | 3.0 | 122.31 |

All policies remained2.0/6 top1 with two exact tasks. Top2 query hits increased4/10 to5/10 under memory training. The memory training overhead was27.37s (28.8%) on this panel, despite identical forward-call counts, because its cross-call backward graph is longer. Standard evaluation took57.05s reset versus57.21s memory; constant64 took227.60s versus228.60s and supplied no additional score over16 calls. Whole generation wall972.46s (16m12s), peak allocation12,249,818,112 bytes. No Kaggle changes or external GPU usage.

Decision: promising small development gain, **confirmation required**, promotion=false. Prefer the standard16-call policy for confirmation rather than spending4x inference calls for the same development score. This does not establish a general ARC improvement or reproduce the paper's continuous architecture.

Independent report: `docs/experiments/drm_memory_stablemax_all_demo_dev6_20260905_audit.json`; auditor: `scripts/audit_drm_memory_stablemax.py`.

## Task-disjoint confirmation

The standard16 policy and identical StableMax/all-demonstration training recipe are frozen for the next four historical cohorts (indices2:6),12 tasks disjoint from memory dev6. These are historical research tasks, not globally unseen tasks. Selection uses cohort order, not scores. The code diff changes only cohort selection/disjointness assertion, descriptive plan fields, and removal of constant-noise inference policies; training is unchanged.

Run root: `/media/jcole75/8T/arc2026-runs/drm_memory_stablemax_confirm12_20260905`. Service: `arc-drm-memory-stablemax-confirm12-20260905.service`,5400-second hard bound. Fresh process and NVML checks were clear before launch; the launcher also performs its15-second quiescence check. Six CPU tests pass. All generation must freeze before separate host-side scoring. The independent auditor is `scripts/audit_drm_memory_confirmation.py`.

Confirmation criterion: positive memory-minus-reset official top2 gain with no lost query hits, also compare against frozen baseline and report top1, exact tasks, runtime and learning checks. A tie or regression means the dev gain did not confirm at this scale; do not claim general improvement or promote. Status: terminal, independently audited; development top2 gain did not confirm.

### Confirmation result and conclusion

| Arm | Official top1 /12 | Official top2 /12 | Exact tasks top1/top2 | Query hits top1/top2 | Training seconds | Evaluation seconds |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 2.5 | 3.0 | 1 / 2 | 5 / 6 | 0 | 109.20 |
| Reset | 2.1667 | 2.6667 | 1 / 2 | 4 / 5 | 176.95 | 109.10 |
| Persistent memory | 2.6667 | 2.6667 | 2 / 2 | 5 / 5 | 230.13 | 109.06 |

Memory and reset had identical per-query top2 hit masks. Memory improved top1 ranking versus reset by0.5 official points but did not recover the query hit lost versus frozen. Its training cost53.19s more (30.1%); inference cost was effectively unchanged. Whole generation wall754.60s (12m35s), peak allocated12,177,028,608 bytes. The same recipe ran296 updates per arm across37 demonstration targets; all592 losses and parameter gradients were nonzero, memory gradients passed the arm-specific checks, and all eight trained checkpoints changed22 tensors. Independent scoring, manifests, frozen code/runtime/checkpoint hashes, target coverage, task disjointness, and saved weight deltas all passed.

Decision: **DO_NOT_PROMOTE_PERSISTENT_MEMORY_CONTINUATION**. This bounded StableMax/MASK-curriculum adaptation does not demonstrate a reliable top2 benefit over reset continuation and underperformed frozen DRM on confirmation. It is not a rejection of continuous-diffusion memory training in general, and these historical tasks do not establish globally unseen generalization. The implementation and label-safe controlled experiments are complete; further architecture or training-scale changes would be a new experiment, not a reinterpretation of this result.

Independent report: `docs/experiments/drm_memory_stablemax_confirm12_20260905_audit.json`. All run services are terminal. No Kaggle notebooks were changed or submitted by this experiment; no external GPU workloads were used or stopped.

### Goal completion evidence

- Persistent scratchpad training across four-call gradient windows: isolated runtime patch plus actual gradient tests and logged cross-call gradients.
- Intended objective and actual learning before trained evaluation: StableMax preflight plus fail-closed loss/gradient/weight checks in every trained arm.
- Matched local RTX3090 comparison: identical training source (AST regression test), batches, noise seeds, optimizer and forward-call counts; both development and task-disjoint confirmation audited. Backward and wall costs differ and are reported explicitly.
- Label safety: training targets reconstructed exclusively from demonstration arrays with target-excluded peer contexts; query labels unavailable in generation data and zeroed before raw-model evaluation; separate scorer invoked only after generation completion.
- Quality and costs: independent reports reproduce scores, per-query hits, durations and manifest evidence without mutating run archives.
- Scope and preservation: private local experiments only, fresh output roots, historical partials preserved, no Kaggle or remote GPU action. Seven CPU regression tests passed.
