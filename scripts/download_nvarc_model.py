#!/usr/bin/env python3
"""Download a public NVARC Qwen model to a large local drive."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import tarfile


DEFAULT_MODEL_INSTANCE_VERSION = "sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1"
DEFAULT_TARGET = Path("/media/jcole75/Acer/arc2026-models/nvarc/qwen3_4b_grids15_sft139")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the NVARC model from Kaggle.")
    parser.add_argument(
        "--model-instance-version",
        default=DEFAULT_MODEL_INSTANCE_VERSION,
        help="Kaggle model instance version, e.g. owner/model/Transformers/bfloat16/1.",
    )
    parser.add_argument("--target", default=str(DEFAULT_TARGET), help="Target directory for the extracted model files.")
    parser.add_argument("--force", action="store_true", help="Force re-download even if the tarball already exists.")
    parser.add_argument("--skip-extract", action="store_true", help="Download only; do not extract the archive.")
    return parser.parse_args()


def _find_model_root(target: Path) -> Path | None:
    candidates = [target]
    try:
        candidates.extend(child for child in target.iterdir() if child.is_dir())
    except OSError:
        pass
    for candidate in candidates:
        if (candidate / "config.json").is_file():
            return candidate
    return None


def _safe_extract(archive_path: Path, target: Path) -> None:
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = (target / member.name).resolve()
            if not str(member_path).startswith(str(target.resolve()) + "/") and member_path != target.resolve():
                raise ValueError(f"Archive member escapes target directory: {member.name}")
        tar.extractall(target)


def main() -> int:
    args = parse_args()
    target = Path(args.target).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    model_slug = args.model_instance_version.split("/", 2)[1]

    usage = shutil.disk_usage(target)
    print(f"Model: {args.model_instance_version}")
    print(f"Target: {target}")
    print(f"Free space: {usage.free / (1024 ** 3):.2f} GiB")

    archive_path = target / f"{model_slug}.tar.gz"
    if args.force or not archive_path.exists():
        cmd = [
            "kaggle",
            "models",
            "instances",
            "versions",
            "download",
            args.model_instance_version,
            "-p",
            str(target),
        ]
        if args.force:
            cmd.append("--force")
        subprocess.run(cmd, check=True)
    else:
        print(f"Archive already present: {archive_path}")

    if args.skip_extract:
        return 0

    model_root = _find_model_root(target)
    if model_root is not None:
        print(f"Model already extracted at {model_root}")
        return 0

    if not archive_path.is_file():
        raise FileNotFoundError(f"Expected downloaded archive at {archive_path}")

    print(f"Extracting {archive_path}...")
    _safe_extract(archive_path, target)
    model_root = _find_model_root(target)
    if model_root is None:
        raise FileNotFoundError(f"Extraction completed but no config.json was found under {target}")
    print(f"Extracted model to {model_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
