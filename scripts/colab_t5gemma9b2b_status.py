#!/usr/bin/env python3
from __future__ import annotations

import os
import subprocess
from pathlib import Path


MODEL_DIR = Path(
    "/content/models/"
    "t5gemma_9b2b_ul2_preserved_longmix_fullft_15m_20260629_lambda/"
    "chunk_0001"
)


def main() -> None:
    if MODEL_DIR.exists():
        subprocess.call(["du", "-sh", str(MODEL_DIR)])
        for path in sorted(MODEL_DIR.glob("*"))[:20]:
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            print(f"{size:>14} {path.name}")
    else:
        print(f"missing {MODEL_DIR}")
    subprocess.call(["bash", "-lc", "ps -eo pid,pcpu,pmem,cmd | egrep 'rsync|ssh|src.main|python' | head -n 30"])
    subprocess.call(["bash", "-lc", "nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits || true"])
    print("pid", os.getpid())


if __name__ == "__main__":
    main()
