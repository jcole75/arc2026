"""Single-GPU adaptation of NVARC's starter.py for our 4090.

Differences vs the original (extracted as `starter.py` next to this file):
  - Runs `arc_solver.worker(rank=0, ...)` in-process instead of `mp.spawn` over 4 ranks.
  - Reads tasks from arc2/data/_kaggle_input/arc-prize-2025/arc-agi_evaluation_challenges.json
    (built by `arc2.runner.build_eval_bundle`).
  - Accepts a `--tasks` CLI flag (comma-separated task IDs) or `--n-tasks` (first N) so we
    can do a tiny smoke run before the full 120.
  - Sets a per-task `--budget-seconds` and a global `--wall-clock-seconds` to avoid
    runaway TTT.

Usage examples:
  # 4 dev tasks (NVARC's own dev set)
  python3 -m arc2.runner.local_starter --tasks 0934a4d8,36a08778,981571dc,aa4ec2a5

  # first 8 tasks (smoke)
  python3 -m arc2.runner.local_starter --n-tasks 8

  # full public eval, 12-hour budget (matches Kaggle envelope)
  python3 -m arc2.runner.local_starter --wall-clock-seconds 43200
"""
from __future__ import annotations

import argparse
import json
import os
import queue as _queue_mod
import sys
import time
from pathlib import Path

ARC2_ROOT = Path(__file__).resolve().parent.parent
RUNNER_DIR = ARC2_ROOT / "runner"
EVAL_PATH = ARC2_ROOT / "data" / "_kaggle_input" / "arc-prize-2025" / "arc-agi_evaluation_challenges.json"


def _resolve_tasks(args) -> list[str]:
    data = json.loads(EVAL_PATH.read_text())
    keys = sorted(data.keys())
    if args.tasks:
        ids = [t.strip() for t in args.tasks.split(",") if t.strip()]
        missing = [t for t in ids if t not in data]
        if missing:
            raise SystemExit(f"Unknown task ids: {missing}")
        return ids
    if args.n_tasks is not None:
        return keys[: args.n_tasks]
    return keys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="", help="Comma-separated task IDs (overrides --n-tasks)")
    ap.add_argument("--n-tasks", type=int, default=None, help="Run on first N stratified tasks")
    ap.add_argument("--wall-clock-seconds", type=float, default=12 * 3600,
                    help="Hard global budget (matches Kaggle 12 h)")
    args = ap.parse_args()

    # Make the extracted upstream files importable.
    sys.path.insert(0, str(RUNNER_DIR))

    os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "12")
    os.environ.setdefault("TRITON_PTXAS_PATH", "/usr/local/cuda/bin/ptxas")
    # Single GPU only — the extracted arc_solver.py honors CUDA_VISIBLE_DEVICES.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    out_dir = ARC2_ROOT / "data" / "_kaggle_inference_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    task_ids = _resolve_tasks(args)
    print(f"[local_starter] {len(task_ids)} task(s) selected (out of full eval)")
    print(f"[local_starter] outputs → {out_dir}")
    print(f"[local_starter] wall-clock budget = {args.wall_clock_seconds:.0f}s")

    # Single-process queue for the worker — same interface as mp.Manager().Queue().
    q: _queue_mod.Queue = _queue_mod.Queue()
    for tid in task_ids:
        q.put(tid)
    q.put(None)  # sentinel for the single worker

    # Sentinel file the original starter touched after import; the worker
    # doesn't actually wait on this when rank=0, but the upstream code
    # writes it for parity.
    Path("/tmp/arc2_worker0").write_text("Ok")

    end_time = time.time() + args.wall_clock_seconds

    from arc_solver import worker  # late import — Unsloth patches torch on import
    print(f"[local_starter] worker start, end_time = {time.ctime(end_time)}")
    t0 = time.time()
    worker(0, q, end_time)
    print(f"[local_starter] worker done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
