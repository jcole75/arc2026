#!/usr/bin/env python3
"""Create or update the private Kaggle dataset for the T5Gemma2 10k adapter."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from upload_to_kaggle import setup_kaggle_credentials


DEFAULT_DATASET_ID = "jcole75/t5gemma2-1b-numericchars-repretrain10k"
DEFAULT_BASE_SOURCE = Path(
    "/home/jcole75/.cache/huggingface/hub/"
    "models--mindware--t5gemma2-1b-1b-custom-numericchars-dropvision/"
    "snapshots/f3ec368bddf7d534f61b61abfa164cd9e88a991a"
)
DEFAULT_ADAPTER_SOURCE = Path(
    "/media/jcole75/Acer/arc2026-models/pretrained/"
    "t5gemma2_1b_numericchars_nvarc_v2_20260611_repretrain10k"
)
DEFAULT_STAGE_ROOT = Path("/media/jcole75/Acer/kaggle_uploads")
KAGGLE_CMD = [sys.executable, "-m", "kaggle"]


def run_kaggle(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [*KAGGLE_CMD, *args]
    print("+", " ".join(cmd))
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def ensure_kaggle_cli() -> bool:
    try:
        result = run_kaggle(["--version"])
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"❌ Kaggle CLI unavailable for {sys.executable}: {exc}")
        return False
    print(f"✓ {result.stdout.strip()}")
    return True


def copy_tree(src: Path, dst: Path) -> int:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    count = 0
    for item in sorted(src.iterdir()):
        target = dst / item.name
        if item.is_dir() and not item.is_symlink():
            count += copy_tree(item, target)
        elif item.is_file() or item.is_symlink():
            shutil.copy2(item, target, follow_symlinks=True)
            count += 1
    return count


def build_dataset_metadata(dataset_id: str, *, adapter_only: bool = False) -> dict:
    slug = dataset_id.split("/", 1)[-1]
    if adapter_only:
        title = slug.replace("-", " ").title()
        subtitle = "LoRA adapter checkpoint for ARC 2026 T5Gemma2 support-pack submission."
        description = (
            "Contains adapter/ for a T5Gemma2 1B NumericChars longmix checkpoint. "
            "Mount together with the base dataset t5gemma2-1b-numericchars-repretrain10k."
        )
    else:
        title = "T5Gemma2 1B NumericChars NVARC Repretrain10k"
        subtitle = "Offline base model snapshot plus 10k LoRA adapter for ARC 2026."
        description = (
            "Contains base/ for mindware/t5gemma2-1b-1b-custom-numericchars-dropvision "
            "and adapter/ for t5gemma2_1b_numericchars_nvarc_v2_20260611_repretrain10k."
        )
    return {
        "id": dataset_id,
        "title": title,
        "subtitle": subtitle,
        "description": description,
        "isPrivate": True,
        "licenses": [{"name": "CC0-1.0"}],
        "keywords": ["arc", "t5gemma2", "lora", "transformers"],
    }


def check_dataset_exists(dataset_id: str) -> bool:
    try:
        run_kaggle(["datasets", "status", dataset_id])
        return True
    except subprocess.CalledProcessError as exc:
        combined = f"{exc.stdout}\n{exc.stderr}".lower()
        if "404" in combined or "not found" in combined:
            return False
        if "403" in combined or "forbidden" in combined:
            print(f"⚠️ Status returned 403 for {dataset_id}; will attempt dataset create.")
            return False
        print(combined.strip())
        return False


def create_or_version_dataset(stage_dir: Path, dataset_id: str, version_note: str) -> bool:
    exists = check_dataset_exists(dataset_id)
    if exists:
        args = ["datasets", "version", "-p", str(stage_dir), "-m", version_note, "--dir-mode", "zip"]
        action = "Updating"
    else:
        args = ["datasets", "create", "-p", str(stage_dir), "--dir-mode", "zip"]
        action = "Creating"
    print(f"\n{action} Kaggle dataset {dataset_id}...")
    try:
        result = run_kaggle(args)
    except subprocess.CalledProcessError as exc:
        if not exists and "already exists" in f"{exc.stdout}\n{exc.stderr}".lower():
            print("⚠️ Create reported an existing dataset. Retrying as a version update.")
            return create_or_version_dataset(stage_dir, dataset_id, version_note)
        print(f"❌ Kaggle dataset upload failed with code {exc.returncode}")
        if exc.stdout:
            print(exc.stdout)
        if exc.stderr:
            print(exc.stderr)
        return False
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip())
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", default=os.getenv("T5GEMMA2_KAGGLE_DATASET_ID", DEFAULT_DATASET_ID))
    parser.add_argument("--base-source", type=Path, default=DEFAULT_BASE_SOURCE)
    parser.add_argument("--adapter-source", type=Path, default=DEFAULT_ADAPTER_SOURCE)
    parser.add_argument("--stage-root", type=Path, default=DEFAULT_STAGE_ROOT)
    parser.add_argument(
        "--version-note",
        default="T5Gemma2 1B numericchars 10k checkpoint for full 8192 support submission",
    )
    parser.add_argument("--reuse-stage", action="store_true", help="Upload an existing staged payload if present.")
    parser.add_argument(
        "--adapter-only",
        action="store_true",
        help="Stage only adapter/ and dataset metadata. Use when the base model is already mounted separately.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_id = str(args.dataset_id).strip()
    if "/" not in dataset_id:
        print(f"❌ Invalid dataset id {dataset_id!r}; expected owner/slug.")
        return 1
    if not args.adapter_only and not args.base_source.exists():
        print(f"❌ Base source not found: {args.base_source}")
        return 1
    if not args.adapter_only and not (args.base_source / "config.json").exists():
        print(f"❌ Base source does not look like a HF model snapshot: {args.base_source}")
        return 1
    if not args.adapter_source.exists() or not (args.adapter_source / "adapter_config.json").exists():
        print(f"❌ Adapter source does not look like a PEFT adapter: {args.adapter_source}")
        return 1
    if not setup_kaggle_credentials() or not ensure_kaggle_cli():
        return 1

    slug = dataset_id.split("/", 1)[1]
    stage_dir = args.stage_root / slug
    stage_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = stage_dir / "dataset-metadata.json"

    expected_stage_file = stage_dir / "adapter" / "adapter_config.json" if args.adapter_only else stage_dir / "base" / "config.json"
    if not args.reuse_stage or not expected_stage_file.exists():
        print(f"Staging payload in {stage_dir}")
        base_count = 0
        if args.adapter_only:
            base_dir = stage_dir / "base"
            if base_dir.exists():
                shutil.rmtree(base_dir)
        else:
            base_count = copy_tree(args.base_source, stage_dir / "base")
        adapter_count = copy_tree(args.adapter_source, stage_dir / "adapter")
        metadata_path.write_text(json.dumps(build_dataset_metadata(dataset_id, adapter_only=args.adapter_only), indent=2) + "\n")
        print(f"Copied {base_count} base file(s) and {adapter_count} adapter file(s).")
    else:
        print(f"Reusing existing stage directory: {stage_dir}")
        if not metadata_path.exists():
            metadata_path.write_text(json.dumps(build_dataset_metadata(dataset_id, adapter_only=args.adapter_only), indent=2) + "\n")

    size_result = subprocess.run(["du", "-sh", str(stage_dir)], capture_output=True, text=True, check=False)
    if size_result.stdout.strip():
        print("Payload size:", size_result.stdout.strip())

    if not create_or_version_dataset(stage_dir, dataset_id, args.version_note):
        return 1
    print("\n✓ T5Gemma2 model dataset upload completed")
    print(f"Dataset: https://www.kaggle.com/datasets/{dataset_id}")
    print(f"Notebook mount path: /kaggle/input/{slug}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
