# Two-hour public-only OpenCode diagnostic — September 18, 2026

## Launch receipt
Kernel: `jcole75/opencode-public2h-live-verified-20260918`, version 1.
Kaggle reported `RUNNING`; the downloaded source matched the tested source exactly.
Code SHA-256: `56f4061011d79eeea0052d2cd512d2651528644b12014656c08f06a28e165594`.
Competition-submission listings before and after upload were byte-identical.
The existing version-12 notebook was not replaced. No competition submission was created.

## Frozen inference and timing
Uses the exact completed version-12 baseline, with Qwen3.8 NVFP4, TP4, c8, MTP2,
65,536-token agent context, 32,768-token output cap, multi-test-first order,
original seed, original tools/prompts, and original rescue/repair policy.
Changes are host-only reporting and the visible budget: 7,200 seconds including startup/cleanup.
Retains 180-second archive and 120-second publication reserves; generation ends before two hours.
The separate diagnostic fails before inference or label probing on competition reruns.

## Reporting and evidence
`ARC_LIVE` and `ARC_ACTIVE` print every 30 seconds and at new scored checkpoints.
Query accuracy uses every query in the attached panel; task-average score is labelled separately.
Verified coverage uses provenance, not placeholder shape or value; genuine all-zero outputs count.
Task counters distinguish completed, censored, worker-error, active, and unstarted tasks.
Stage ages and per-task event histories support diagnosing occupied slots.
Full runtime heartbeats remain in `runtime_progress.jsonl`; readable reports are in `live/`.
Snapshots at 30/60/90 minutes and final retain actual observation times and immutable checkpoint references.
A final snapshot represents the two-hour budget, not a false claim of exactly 120 minutes of inference.

## Validation and local artifacts
39 CPU tests passed; replaying the actual v12 final checkpoint showed 5/172 correct,
8 verified predictions, 3 completed tasks, 8 censored, and 109 unstarted.
Build: `scripts/create_opencode_kaggle_public2h_verified_20260918.py`.
Notebook: `notebooks/arc2026-opencode-public2h-live-verified-20260918.ipynb`.
Receipts: `/media/jcole75/8T/arc2026-runs/opencode_public2h_20260918/`.
