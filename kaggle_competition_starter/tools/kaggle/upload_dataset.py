#!/usr/bin/env python3
"""Package and upload a code repository or folder to a private Kaggle dataset.

Usage:
    python tools/kaggle/upload_dataset.py
    python tools/kaggle/upload_dataset.py --dir ./weights --dataset-id username/my-model-weights
    python tools/kaggle/upload_dataset.py --message "Update baseline model"
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Sequence

# Add parent directory for config import
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_config


def ensure_kaggle_credentials() -> None:
    """Verify that Kaggle credentials exist in ~/.kaggle/kaggle.json or local kaggle_credentials.json."""
    home_kaggle = Path.home() / ".kaggle" / "kaggle.json"
    if home_kaggle.exists():
        return

    # Check local kaggle_credentials.json or kaggle.json
    local_creds = PROJECT_ROOT / "kaggle_credentials.json"
    if not local_creds.exists():
        local_creds = PROJECT_ROOT / "kaggle.json"

    if local_creds.exists():
        home_kaggle.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_creds, home_kaggle)
        home_kaggle.chmod(0o600)
        print(f"[upload_dataset] Installed Kaggle credentials from {local_creds.name} -> {home_kaggle}")
    elif not (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")):
        print("[upload_dataset] Warning: Neither ~/.kaggle/kaggle.json nor KAGGLE_USERNAME/KAGGLE_KEY env vars found.")


def load_ignore_patterns(root: Path) -> list[str]:
    """Read .kaggleignore patterns from the root."""
    ignore_file = root / ".kaggleignore"
    if not ignore_file.exists():
        return [".git*", "__pycache__", "*.pyc", "*.log", ".venv*"]
    patterns = []
    for line in ignore_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            patterns.append(line)
    return patterns


def build_staging_directory(
    source_dir: Path,
    staging_dir: Path,
    include_paths: Sequence[str] | None = None,
) -> int:
    """Copy matching files to staging_dir, filtering out excluded patterns."""
    import fnmatch

    ignore_patterns = load_ignore_patterns(source_dir)
    file_count = 0

    if include_paths:
        paths_to_copy = [source_dir / p for p in include_paths if (source_dir / p).exists()]
    else:
        paths_to_copy = [p for p in source_dir.iterdir() if p.name not in (".git", "dist", ".venv")]

    for item in paths_to_copy:
        rel = item.relative_to(source_dir)
        # Check against ignore patterns
        rel_str = str(rel)
        if any(fnmatch.fnmatch(rel_str, pat.rstrip("/")) or fnmatch.fnmatch(item.name, pat) for pat in ignore_patterns):
            continue

        dest = staging_dir / rel
        if item.is_dir():
            def _filter(parent: str, names: list[str]) -> list[str]:
                ignored = set()
                parent_path = Path(parent)
                for name in names:
                    full_rel = str((parent_path / name).relative_to(source_dir))
                    if any(fnmatch.fnmatch(full_rel, p.rstrip("/")) or fnmatch.fnmatch(name, p) for p in ignore_patterns):
                        ignored.add(name)
                return list(ignored)

            shutil.copytree(item, dest, ignore=_filter, dirs_exist_ok=True)
            for _ in dest.rglob("*"):
                file_count += 1
        elif item.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dest)
            file_count += 1

    return file_count


def write_dataset_metadata(
    target_dir: Path,
    dataset_id: str,
    title: str,
    is_private: bool = True,
) -> Path:
    """Generate or update dataset-metadata.json in target_dir."""
    metadata_path = target_dir / "dataset-metadata.json"
    metadata = {
        "title": title,
        "id": dataset_id,
        "licenses": [{"name": "CC0-1.0"}],
        "isPrivate": is_private,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata_path


def dataset_exists(dataset_id: str) -> bool:
    """Check if the dataset already exists on Kaggle."""
    cmd = [sys.executable, "-m", "kaggle", "datasets", "status", dataset_id]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return result.returncode == 0 and "ready" in result.stdout.lower()


def upload_dataset(
    dataset_id: str,
    source_dir: Path,
    title: str,
    message: str = "Update code dataset",
    is_private: bool = True,
    include_paths: Sequence[str] | None = None,
) -> None:
    """Staging and uploading pipeline for Kaggle datasets."""
    ensure_kaggle_credentials()

    with tempfile.TemporaryDirectory(prefix="kaggle-dataset-stage-") as tmpdir:
        staging_dir = Path(tmpdir)
        print(f"[upload_dataset] Staging files from {source_dir}...")
        count = build_staging_directory(source_dir, staging_dir, include_paths)
        print(f"[upload_dataset] Staged {count} files.")

        write_dataset_metadata(staging_dir, dataset_id, title, is_private=is_private)

        exists = dataset_exists(dataset_id)
        if exists:
            print(f"[upload_dataset] Dataset '{dataset_id}' exists. Uploading new version: '{message}'...")
            cmd = [
                sys.executable, "-m", "kaggle", "datasets", "version",
                "-p", str(staging_dir),
                "-m", message,
                "-r", "tar",
            ]
        else:
            print(f"[upload_dataset] Dataset '{dataset_id}' does not exist. Creating new private dataset...")
            cmd = [
                sys.executable, "-m", "kaggle", "datasets", "create",
                "-p", str(staging_dir),
                "-r", "tar",
            ]
            if is_private:
                cmd.append("-u")  # Create as private

        subprocess.check_call(cmd)
        print(f"[upload_dataset] Successfully uploaded {dataset_id}")
        print(f"[upload_dataset] Web URL: https://www.kaggle.com/datasets/{dataset_id}")


def main() -> None:
    cfg = get_config()
    parser = argparse.ArgumentParser(description="Upload files/code to a private Kaggle dataset.")
    parser.add_argument("--dir", default=str(PROJECT_ROOT), help="Source directory to package (default: repository root)")
    parser.add_argument("--dataset-id", default=cfg.code_dataset_id, help=f"Kaggle dataset ID (default: {cfg.code_dataset_id})")
    parser.add_argument("--title", default=cfg.code_dataset_title, help="Dataset title")
    parser.add_argument("--message", "-m", default="Automated dataset update", help="Version commit message")
    parser.add_argument("--public", action="store_true", help="Set dataset to public (default: private)")
    parser.add_argument("--include", nargs="*", default=["src", "tools", "notebooks", "README.md", "competition.yaml"],
                        help="Specific top-level directories/files to include")

    args = parser.parse_args()
    upload_dataset(
        dataset_id=args.dataset_id,
        source_dir=Path(args.dir),
        title=args.title,
        message=args.message,
        is_private=not args.public,
        include_paths=args.include if args.dir == str(PROJECT_ROOT) else None,
    )


if __name__ == "__main__":
    main()
