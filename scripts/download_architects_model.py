#!/usr/bin/env python3
"""Download the public ARChitects 2025 base model to a large local drive."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess


MODEL_INSTANCE_VERSION = "dfranzen/wb55l_nemomini_fulleval/Transformers/default/1"
DEFAULT_TARGET = Path("/media/jcole75/Acer/arc2026-models/architects/wb55l_nemomini_fulleval")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the ARChitects 2025 model from Kaggle.")
    parser.add_argument("--target", default=str(DEFAULT_TARGET), help="Target directory for extracted model files.")
    parser.add_argument("--force", action="store_true", help="Force re-download even if files already exist.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    target = Path(args.target).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)

    usage = shutil.disk_usage(target)
    print(f"Target: {target}")
    print(f"Free space: {usage.free / (1024 ** 3):.2f} GiB")

    if not args.force and (target / "config.json").is_file():
        print(f"Model already present at {target}")
        return 0

    cmd = [
        "kaggle",
        "models",
        "instances",
        "versions",
        "download",
        MODEL_INSTANCE_VERSION,
        "-p",
        str(target),
        "--untar",
    ]
    if args.force:
        cmd.append("--force")
    subprocess.run(cmd, check=True)

    if not (target / "config.json").is_file():
        raise FileNotFoundError(f"Download completed but no config.json was found under {target}")
    print(f"Model ready at {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
