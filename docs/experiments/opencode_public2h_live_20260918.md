# OpenCode public-only two-hour diagnostic

Authorized by the user on September 18, 2026. This runs a private Kaggle notebook, not a competition submission.

## Frozen solver
Source is audited notebook v12, source SHA-256 `44081f932a3e50914b019b831a05ea8b6fe448f0d566465a2c1bf236042e1412`. Keep Qwen3.8 NVFP4, L4x4 TP4, c8, MTP2, 65,536-token agent context, 262,144 server maximum, 32,768 output ceiling, prompts, seed, task order, rescue and repair unchanged. All attached public-evaluation tasks are used; labels stay in the isolated host scorer. No additional task timeout or selection mechanism is introduced.

## Changes
The visible startup-inclusive budget is 7,200 seconds, retaining the 180-second archive reserve and 120-second finalization reserve. This diagnostic rejects competition reruns before starting the solver. It has a separate kernel identity so the submission notebook remains untouched.
Host-only lifecycle wrappers record task and stage start/end events without changing the returned records or consuming query labels. The live display prints every 30 seconds and at new score checkpoints. It separates completed, deadline-censored, worker-error and unstarted tasks, and shows active task/stage ages. Verified published-query counts require training verification, clean protocol and exact agreement with serialized predictions; placeholders are not counted by structural validity alone.

## Scoring and snapshots
The headline is exact top-2 correct queries divided by all public queries. Task-macro accuracy is separately labelled. The original exact-grid scorer is unchanged. Detailed observations and HTTP captures remain available. `runtime_observations.jsonl` retains verbose hardware logs while stdout uses `ARC_LIVE` and `ARC_ACTIVE` lines.
`live_progress.json` and `live_progress.jsonl` retain the displayed metrics. Snapshots at nominal 30, 60, 90 and 120 minutes include actual observation time and the latest observed serialized checkpoint timestamped at or before the boundary. The final budget snapshot explicitly says when cleanup finishes before 120 minutes; it does not claim a full 120 minutes of inference. Historical checkpoint records permit a post-run boundary audit.

## Decision question
Does extending the same queue beyond one hour produce additional verified and correct predictions and release long-running slots, or does the same small active cohort consume most of the extra budget? Use score increments, task lifecycle, saved predictions and captured completion reasons together. This is one diagnostic run, not a replicated context comparison or a claim of twelve-hour reliability.

## Validation and files
Behavioral tests cover hidden scorer/rerun guards, missing scores, real-zero versus placeholder grids, task censoring, wrapper return/exception preservation, heartbeat throttling, snapshots, unchanged solver functions/settings, checksums and deterministic rebuild. Offline replay of actual v12 records reproduces 5/172 correct, 8 verified predictions, 3 completed, 8 censored and 109 unstarted tasks.
Builder: `scripts/create_opencode_public2h_live_20260918.py`.
Notebook: `notebooks/arc2026-opencode-public2h-live-20260918.ipynb`.
Kernel: `jcole75/opencode-l4x4-public-eval-2h-live-score`.
Evidence: `/media/jcole75/8T/arc2026-runs/opencode_kaggle_repair_20260918/public2h_prepare/`.

Deployment: Kaggle accepted version 1 and reports RUNNING. Downloaded source matches the tested source. All 41 CPU tests passed. No competition submission was created. The returned canonical kernel slug is used above.
