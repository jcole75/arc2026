"""Single-GPU 4090 driver for the JC-fork arc_solver.

Same shape as `arc2/runner/local_starter.py`, but imports from `runner_jc/`
instead of `runner/` so we get Jonathan's tweaks (sdpa attn, fused adamw,
expandable_segments, GradScaler patch, bf16 nll) on top of our 4090 memory
patches.

Run `python3 -m arc2.runner_jc.build_solver` first to materialize the
patched `arc_solver.py`.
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
RUNNER_DIR = ARC2_ROOT / "runner_jc"
EVAL_PATH = ARC2_ROOT / "data" / "_kaggle_input" / "arc-prize-2025" / "arc-agi_evaluation_challenges.json"

# arc_loader / arc_decoder are byte-identical between Jonathan and ours, so
# pull them from the original runner/ to avoid duplication.
SHARED_DIR = ARC2_ROOT / "runner"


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
    ap.add_argument("--tasks", default="")
    ap.add_argument("--n-tasks", type=int, default=None)
    ap.add_argument("--wall-clock-seconds", type=float, default=12 * 3600)
    args = ap.parse_args()

    sys.path.insert(0, str(RUNNER_DIR))
    sys.path.append(str(SHARED_DIR))  # arc_loader / arc_decoder fallback

    os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "12")
    os.environ.setdefault("TRITON_PTXAS_PATH", "/usr/local/cuda/bin/ptxas")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    out_dir = ARC2_ROOT / "data" / "_kaggle_inference_outputs_jc"
    out_dir.mkdir(parents=True, exist_ok=True)

    task_ids = _resolve_tasks(args)
    print(f"[local_starter_jc] {len(task_ids)} task(s) selected")
    print(f"[local_starter_jc] outputs → {out_dir}")
    print(f"[local_starter_jc] wall-clock budget = {args.wall_clock_seconds:.0f}s")

    q: _queue_mod.Queue = _queue_mod.Queue()
    for tid in task_ids:
        q.put(tid)
    q.put(None)

    Path("/tmp/arc2_worker0").write_text("Ok")

    end_time = time.time() + args.wall_clock_seconds

    from arc_solver import worker
    print(f"[local_starter_jc] worker start, end_time = {time.ctime(end_time)}")
    t0 = time.time()
    worker(0, q, end_time)
    print(f"[local_starter_jc] worker done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
