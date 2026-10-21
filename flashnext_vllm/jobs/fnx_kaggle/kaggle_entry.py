#!/usr/bin/env python3
"""Kaggle-notebook entry for the Flash-Next lanes job (backup to the arc3-jobs boxes; same 4x L4 + image).

Differences from the box: the W4A16 + FP8-PLE hybrid comes from the public Kaggle dataset
mirzamilanfarabi/qwen3-8-flash-next-w4a16-fp8ple-albucino (mounted, so no 125 GB download: the `dl` phase is marked
done after linking it), Kaggle input reads are prefetched with 16 parallel readers (cold /kaggle/input is ~0.1 GB/s
per reader), and outputs go to /kaggle/working/fnx (Kaggle keeps 20 GB there). Everything else is fnx_lanes.py.
Env (set in the notebook cell): FNX_LANES_KEEPS, FNX_LANES_MAX, BUDGET_SECONDS.
"""
import os
import subprocess
import sys
import threading
from pathlib import Path

BUNDLE = Path(os.environ.get("FNX_BUNDLE_DIR", "/kaggle/input/arc2fnx-lanes-bundle"))
MODEL_ROOT = Path(os.environ.get("FNX_MODEL_DIR", "/kaggle/input/qwen3-8-flash-next-w4a16-fp8ple-albucino"))
os.environ.setdefault("JOB_DIR", str(BUNDLE))
os.environ.setdefault("OUT_DIR", "/kaggle/working/fnx")
os.environ.setdefault("TMP_DIR", "/tmp/arc2")
Path(os.environ["OUT_DIR"]).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BUNDLE))


def find_checkpoint(root: Path) -> Path:
    for cfg in sorted(root.rglob("config.json")):
        if (cfg.parent / "model.safetensors.index.json").exists():
            return cfg.parent
    raise SystemExit(f"no checkpoint (config.json + index) under {root}")


def prefetch(files, workers=16):
    """Warm the page cache: cold Kaggle input reads are ~0.1 GB/s per reader, ~0.8 GB/s with 16."""
    it = iter(files)
    lock = threading.Lock()

    def worker():
        while True:
            with lock:
                f = next(it, None)
            if f is None:
                return
            subprocess.run(["cat", str(f)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    ths = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    for t in ths:
        t.start()
    return ths


def main():
    import fnx_boot as fb
    import fnx_lanes as fl

    ckpt = find_checkpoint(MODEL_ROOT)
    link = fb.MODELS / "hybrid"
    if not link.exists():
        link.symlink_to(ckpt, target_is_directory=True)
    fb.event("kaggle_checkpoint", path=str(ckpt), files=len(list(ckpt.glob("*.safetensors"))))
    if not fb.done("dl"):
        fb.mark("dl", source=str(ckpt))
    shards = sorted(ckpt.glob("*.safetensors"), key=lambda p: -p.stat().st_size)
    threads = prefetch(shards)  # runs while the venv installs
    fb.event("prefetch_started", shards=len(shards))
    fl.main()
    for t in threads:
        t.join(timeout=1)


if __name__ == "__main__":
    main()
