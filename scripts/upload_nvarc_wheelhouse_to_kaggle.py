#!/usr/bin/env python3
"""Upload the offline NVARC runtime wheelhouse as a private Kaggle dataset."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = Path("/tmp/nvarc-wheelhouse")
DEFAULT_DATASET_ID = "jcole75/arc2026-nvarc-wheelhouse"
DEFAULT_VERSION_NOTE = "Add offline NVARC runtime wheelhouse"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload the offline NVARC runtime wheelhouse to Kaggle.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Directory containing wheel files.")
    parser.add_argument(
        "--dataset-id",
        default=os.getenv("NVARC_WHEELHOUSE_KAGGLE_DATASET_ID", DEFAULT_DATASET_ID),
        help="Target Kaggle dataset id in owner/slug form.",
    )
    parser.add_argument(
        "--version-note",
        default=os.getenv("NVARC_WHEELHOUSE_KAGGLE_VERSION_NOTE", DEFAULT_VERSION_NOTE),
        help="Version note used for dataset updates.",
    )
    return parser.parse_args()


def setup_kaggle_credentials() -> bool:
    home_dir = Path.home()
    kaggle_dir = home_dir / ".kaggle"
    kaggle_dir.mkdir(exist_ok=True)
    creds_dest = kaggle_dir / "kaggle.json"
    if creds_dest.exists():
        return True
    creds_source = PROJECT_ROOT / "kaggle_credentials.json"
    env_username = os.getenv("KAGGLE_USERNAME")
    env_key = os.getenv("KAGGLE_KEY")
    if env_username and env_key:
        creds_dest.write_text(json.dumps({"username": env_username, "key": env_key}))
        os.chmod(creds_dest, 0o600)
        return True
    if creds_source.exists():
        shutil.copy2(creds_source, creds_dest)
        os.chmod(creds_dest, 0o600)
        return True
    print("❌ Kaggle credentials are not configured.")
    return False


def ensure_kaggle_cli() -> bool:
    try:
        result = subprocess.run(["kaggle", "--version"], capture_output=True, text=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Kaggle CLI not available. Install with `pip install kaggle`.")
        return False
    print(result.stdout.strip())
    return True


def dataset_exists(dataset_id: str) -> bool:
    try:
        subprocess.run(["kaggle", "datasets", "status", dataset_id], capture_output=True, text=True, check=True)
        return True
    except subprocess.CalledProcessError:
        return False


def create_metadata(dataset_id: str) -> dict:
    return {
        "id": dataset_id,
        "title": "ARC 2026 NVARC Wheelhouse",
        "subtitle": "",
        "description": "Offline wheelhouse for the NVARC Kaggle notebook runtime, including Unsloth, vLLM, and flash-attn.",
        "isPrivate": True,
        "licenses": [{"name": "CC0-1.0"}],
        "keywords": ["python", "wheels", "unsloth", "vllm", "flash-attn", "arc"],
    }


def stage_payload(source: Path, dataset_id: str) -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix="nvarc_wheelhouse_dataset_"))
    for item in source.iterdir():
        if item.is_file():
            shutil.copy2(item, temp_dir / item.name)
    (temp_dir / "dataset-metadata.json").write_text(json.dumps(create_metadata(dataset_id), indent=2) + "\n")
    return temp_dir


def upload_dataset(payload_dir: Path, dataset_id: str, version_note: str) -> bool:
    update = dataset_exists(dataset_id)
    commands = (
        [["kaggle", "datasets", "version", "-p", str(payload_dir), "-m", version_note, "--dir-mode", "zip"]]
        if update
        else []
    )
    commands.append(["kaggle", "datasets", "create", "-p", str(payload_dir), "--dir-mode", "zip"])
    result = None
    last_exc: subprocess.CalledProcessError | None = None
    for cmd in commands:
        try:
            print("+", " ".join(cmd))
            result = subprocess.run(cmd, text=True, check=True)
            break
        except subprocess.CalledProcessError as exc:
            last_exc = exc
            combined = f"{exc.stdout or ''}\n{exc.stderr or ''}".lower()
            if "already exists" in combined and cmd[2] == "create":
                continue
            if "403" in combined or "forbidden" in combined:
                continue
    if result is None:
        if last_exc is not None:
            if last_exc.stdout:
                print(last_exc.stdout)
            if last_exc.stderr:
                print(last_exc.stderr)
        return False
    return True


def main() -> int:
    args = parse_args()
    source = Path(args.source).expanduser().resolve()
    if not source.is_dir():
        print(f"❌ Source directory not found: {source}")
        return 1
    if not any(source.glob("*.whl")):
        print(f"❌ No wheel files found in: {source}")
        return 1
    if not setup_kaggle_credentials():
        return 1
    if not ensure_kaggle_cli():
        return 1

    payload_dir = stage_payload(source, args.dataset_id)
    try:
        ok = upload_dataset(payload_dir, args.dataset_id, args.version_note)
    finally:
        shutil.rmtree(payload_dir, ignore_errors=True)
    if not ok:
        return 1
    print(f"✓ Kaggle dataset ready: https://www.kaggle.com/datasets/{args.dataset_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
