#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_TARGET = Path("/media/jcole75/8T/1aaa-2026-arc-data/work/hf_models")
RECURSIVE_REPO = "Fraser/LLaDA-8B-Recursive-ARC"
BASE_REPO = "Fraser/LLaDA-8B-Base-gg2m"


def _download(repo_id: str, target_root: Path) -> None:
    local_dir = target_root / repo_id.replace("/", "__")
    local_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["hf", "download", repo_id, "--local-dir", str(local_dir)]
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download public ARChitects LLaDA ARC checkpoints to local storage.")
    parser.add_argument("--target-root", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--include-base", action="store_true", help="Also download Fraser/LLaDA-8B-Base-gg2m.")
    args = parser.parse_args()

    _download(RECURSIVE_REPO, args.target_root)
    if args.include_base:
        _download(BASE_REPO, args.target_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
