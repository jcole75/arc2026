#!/usr/bin/env python3
"""Upload the downloaded Giotto ARC LongT5 checkpoint as a Kaggle dataset."""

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
DEFAULT_SOURCE = Path("/media/jcole75/Acer/arc2026-models/giotto/arc-model")
LEGACY_SOURCE = Path("/media/jcole75/Acer/arc2026-models/giotti/arc-model")
DEFAULT_DATASET_ID = "jcole75/giotto-longt5-arc-model"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload the Giotto ARC LongT5 checkpoint to Kaggle.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Directory containing the checkpoint files.")
    parser.add_argument(
        "--dataset-id",
        default=os.getenv("GIOTTO_KAGGLE_DATASET_ID", os.getenv("GIOTTI_KAGGLE_DATASET_ID", DEFAULT_DATASET_ID)),
        help="Target Kaggle dataset id in owner/slug form.",
    )
    parser.add_argument(
        "--version-note",
        default=os.getenv(
            "GIOTTO_KAGGLE_VERSION_NOTE",
            os.getenv("GIOTTI_KAGGLE_VERSION_NOTE", "Add Giotto ARC LongT5 checkpoint"),
        ),
        help="Version note used for Kaggle dataset updates.",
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
        "title": "Giotto ARC LongT5 Model",
        "subtitle": "",
        "description": "LongT5 ARC checkpoint from Zenodo record 18612211.",
        "isPrivate": True,
        "licenses": [{"name": "CC0-1.0"}],
        "keywords": ["transformers", "longt5", "arc"],
    }


def stage_payload(source: Path, dataset_id: str) -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix="giotto_model_dataset_"))
    for item in source.iterdir():
        if item.is_file():
            shutil.copy2(item, temp_dir / item.name)
        elif item.is_dir():
            shutil.copytree(item, temp_dir / item.name)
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
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            break
        except subprocess.CalledProcessError as exc:
            last_exc = exc
            combined = f"{exc.stdout}\n{exc.stderr}".lower()
            if "already exists" in combined and cmd[2] == "create":
                continue
            if "403" in combined or "forbidden" in combined:
                continue
    if result is None:
        if last_exc is not None:
            print(last_exc.stdout)
            print(last_exc.stderr)
        return False
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip())
    return True


def main() -> int:
    args = parse_args()
    source = Path(args.source).expanduser().resolve()
    if source == DEFAULT_SOURCE and not source.is_dir() and LEGACY_SOURCE.is_dir():
        source = LEGACY_SOURCE
    if not source.is_dir():
        print(f"❌ Source directory not found: {source}")
        return 1
    if not (source / "config.json").is_file():
        print(f"❌ {source} does not look like a Hugging Face checkpoint directory.")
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
