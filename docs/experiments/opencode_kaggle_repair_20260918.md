# OpenCode-only Kaggle repair — September 18, 2026

## Deployment
- Kernel: `jcole75/opencode-rlm-l4x4-c8-multi-test-items-first-kv-unl`, version 12.
- Kaggle accepted the upload and returned `KernelWorkerStatus.RUNNING`.
- Downloaded source equals the tested source: SHA-256 `44081f932a3e50914b019b831a05ea8b6fe448f0d566465a2c1bf236042e1412`.
- No new scored competition submission was created; this is the visible notebook run.

## Evidence and limits
The recent official submission scores were OpenCode v11: 0.69; combined v18: 0.00; earlier NVARC/OpenCode fork v3: 28.89. The downloaded OpenCode outputs belong to its ~56-minute visible evaluation run, not the 12-hour hidden competition rerun. Its final root submission exactly equals the cumulative runner submission. Six immutable checkpoints retained 0, 2, 5, 5, 7, and 7 committed query predictions. These counts are available predictions, not correctness counts. There is no evidence of an overwrite-every-item failure in that run.

The supplied runner budget was ignored: the CLI retained `--deadline-seconds 0` and `--no-task-timeout`, with infinite rescue and first-candidate repair stages. The parent eventually killed the runner, preventing active tasks from orderly finalization. Merely setting a finite scheduler stop also exposed a reproducible `float(None)` bug in the no-task-timeout worker configuration. These findings do not prove the complete cause of the hidden 0.69 score.

## Changes
1. Pass an absolute generation deadline derived from the actual outer budget, with 120 seconds reserved for query execution and cumulative publication.
2. Enforce that deadline for primary, rescue, repair, RLM helper configuration, and literal-tool replay. Expired stages do not start a fresh model request. Preserve verified-source escrow and host-only query execution.
3. Require matching hash-bound records before mirroring; validate every grid; reject stale sequence numbers and updates that remove or alter committed predictions, including legitimate `[[0]]` grids. Scorer failures cannot undo publication.
4. Restore the earlier 65,536-token agent context. Keep the server maximum at 262,144 and retain Qwen3.8 NVFP4, TP4, c8, MTP2, dynamic KV allocation, multi-test-first order, and offline execution. No arbitrary per-task timeout was added.
5. Correct upload metadata to the current kernel identity. Leave the original v11 notebook and all pre-existing dirty source edits unchanged.

## Validation
27 CPU tests passed, including the new behavioral regression suite, existing standalone notebook checks, and compaction request tests. All six real saved checkpoints replayed through the new publisher; the resulting submission matched the old cumulative output exactly. All 30 embedded Python files compiled and all archive checksums verified. Rebuilding produced byte-identical output. Full GPU execution and a new hidden score were not complete at handoff.

## Rebuild and evidence
Run `python3 scripts/create_opencode_kaggle_repair_20260918.py`, then `python3 -m pytest -q tests/test_opencode_kaggle_repair_20260918.py`.
Notebook: `notebooks/arc2026-opencode-l4x4-repaired-20260918.ipynb`.
Upload folder: `dist/kaggle-kernels/opencode-repair-20260918`.
Evidence, original downloads, backups, replay, tests, and upload receipt: `/media/jcole75/8T/arc2026-runs/opencode_kaggle_repair_20260918/`.
