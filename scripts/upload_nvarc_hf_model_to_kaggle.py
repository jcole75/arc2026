#!/usr/bin/env python3
"""Upload an NVARC Hugging Face checkpoint as a private Kaggle Model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from upload_to_kaggle import setup_kaggle_credentials


DEFAULT_OWNER = "jcole75"
DEFAULT_FRAMEWORK = "Transformers"
DEFAULT_INSTANCE_SLUG = "bfloat16"
DEFAULT_STAGE_ROOT = Path("/media/jcole75/8T/kaggle_model_uploads")
KAGGLE_CMD = [sys.executable, "-m", "kaggle"]


def run_kaggle(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = [*KAGGLE_CMD, *args]
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def ensure_kaggle_cli() -> bool:
    try:
        result = run_kaggle(["--version"])
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: Kaggle CLI unavailable for {sys.executable}: {exc}", file=sys.stderr)
        return False
    print(result.stdout.strip(), flush=True)
    return True


def model_exists(owner: str, slug: str) -> bool:
    result = run_kaggle(["models", "get", f"{owner}/{slug}"], check=False)
    combined = f"{result.stdout}\n{result.stderr}".lower()
    if result.returncode == 0:
        return True
    if "404" in combined or "not found" in combined or "forbidden" in combined:
        return False
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    return False


def create_model_metadata(
    *,
    owner: str,
    slug: str,
    title: str,
    subtitle: str,
    description: str,
) -> dict:
    return {
        "ownerSlug": owner,
        "title": title,
        "slug": slug,
        "subtitle": subtitle,
        "isPrivate": True,
        "description": description,
        "publishTime": "",
        "provenanceSources": "",
    }


def create_instance_metadata(
    *,
    owner: str,
    model_slug: str,
    instance_slug: str,
    framework: str,
    overview: str,
    usage: str,
) -> dict:
    return {
        "ownerSlug": owner,
        "modelSlug": model_slug,
        "instanceSlug": instance_slug,
        "framework": framework,
        "overview": overview,
        "usage": usage,
        "licenseName": "Apache 2.0",
        "fineTunable": False,
        "trainingData": [],
        "modelInstanceType": "Unspecified",
        "baseModelInstanceId": 0,
        "externalBaseModelUrl": "",
    }


def validate_hf_dir(source: Path, *, expected_safetensors_count: int | None = None) -> None:
    required = ["config.json", "generation_config.json"]
    missing = [name for name in required if not (source / name).is_file()]
    shard_files = sorted(source.glob("*.safetensors"))
    if missing:
        raise FileNotFoundError(f"Missing required HF file(s) under {source}: {', '.join(missing)}")
    if not shard_files:
        raise FileNotFoundError(f"No safetensors files found under {source}")
    if expected_safetensors_count is not None and len(shard_files) != expected_safetensors_count:
        raise RuntimeError(
            f"Expected {expected_safetensors_count} safetensors shard(s) under {source}; found {len(shard_files)}"
        )
    for shard in shard_files:
        if shard.stat().st_size < 1024 * 1024:
            raise RuntimeError(f"Safetensors shard looks incomplete: {shard} ({shard.stat().st_size} bytes)")


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage_instance_payload(source: Path, stage_dir: Path, metadata: dict) -> None:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)
    for item in sorted(source.iterdir()):
        if item.name in {"model-metadata.json", "model-instance-metadata.json"}:
            continue
        target = stage_dir / item.name
        if item.is_file() or item.is_symlink():
            link_or_copy(item, target)
        elif item.is_dir():
            shutil.copytree(item, target, symlinks=False)
    (stage_dir / "model-instance-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def create_model_if_needed(args: argparse.Namespace) -> bool:
    if model_exists(args.owner, args.model_slug):
        print(f"Model already exists: {args.owner}/{args.model_slug}", flush=True)
        return True

    metadata_dir = args.stage_root / f"{args.model_slug}_metadata"
    if metadata_dir.exists():
        shutil.rmtree(metadata_dir)
    metadata_dir.mkdir(parents=True)
    metadata = create_model_metadata(
        owner=args.owner,
        slug=args.model_slug,
        title=args.title,
        subtitle=args.subtitle,
        description=args.description,
    )
    (metadata_dir / "model-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    result = run_kaggle(["models", "create", "-p", str(metadata_dir)], check=False)
    if result.returncode == 0:
        print(result.stdout.strip(), flush=True)
        if result.stderr.strip():
            print(result.stderr.strip(), flush=True)
        return True
    combined = f"{result.stdout}\n{result.stderr}".lower()
    if "already exists" in combined:
        print(f"Model already exists after create race: {args.owner}/{args.model_slug}", flush=True)
        return True
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    return False


def create_or_version_instance(args: argparse.Namespace, stage_dir: Path) -> bool:
    instance_ref = f"{args.owner}/{args.model_slug}/{args.framework}/{args.instance_slug}"
    create = run_kaggle(
        ["models", "instances", "create", "-p", str(stage_dir), "-r", args.dir_mode],
        check=False,
    )
    if create.returncode == 0:
        print(create.stdout.strip(), flush=True)
        if create.stderr.strip():
            print(create.stderr.strip(), flush=True)
        return True

    combined = f"{create.stdout}\n{create.stderr}".lower()
    if "already exists" not in combined:
        print(create.stdout, end="")
        print(create.stderr, end="", file=sys.stderr)
        return False

    print(f"Instance already exists; creating a new version for {instance_ref}", flush=True)
    version = run_kaggle(
        [
            "models",
            "instances",
            "versions",
            "create",
            instance_ref,
            "-p",
            str(stage_dir),
            "-n",
            args.version_note,
            "-r",
            args.dir_mode,
        ],
        check=False,
    )
    if version.returncode == 0:
        print(version.stdout.strip(), flush=True)
        if version.stderr.strip():
            print(version.stderr.strip(), flush=True)
        return True
    print(version.stdout, end="")
    print(version.stderr, end="", file=sys.stderr)
    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="HF checkpoint directory to upload.")
    parser.add_argument("--owner", default=os.getenv("KAGGLE_OWNER", DEFAULT_OWNER))
    parser.add_argument("--model-slug", required=True, help="Target Kaggle model slug.")
    parser.add_argument("--title", required=True, help="Kaggle model title.")
    parser.add_argument("--subtitle", default="", help="Kaggle model subtitle.")
    parser.add_argument("--description", default="# Model Summary\n\nNVARC Qwen checkpoint for ARC 2026.\n")
    parser.add_argument("--framework", default=DEFAULT_FRAMEWORK)
    parser.add_argument("--instance-slug", default=DEFAULT_INSTANCE_SLUG)
    parser.add_argument("--overview", default="Hugging Face Transformers checkpoint for NVARC ARC 2026 experiments.")
    parser.add_argument(
        "--usage",
        default=(
            "# Model Format\n\nHugging Face Transformers checkpoint files.\n\n"
            "# Model Usage\n\nMount in Kaggle under /kaggle/input/models and load as a local Transformers model.\n"
        ),
    )
    parser.add_argument("--version-note", default="Upload NVARC HF checkpoint")
    parser.add_argument("--stage-root", type=Path, default=DEFAULT_STAGE_ROOT)
    parser.add_argument("--dir-mode", choices=["skip", "zip", "tar"], default="tar")
    parser.add_argument("--expected-safetensors-count", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.source = args.source.expanduser().resolve()
    args.stage_root = args.stage_root.expanduser().resolve()
    if not args.source.is_dir():
        print(f"ERROR: Source directory not found: {args.source}", file=sys.stderr)
        return 1
    validate_hf_dir(args.source, expected_safetensors_count=args.expected_safetensors_count)
    if not setup_kaggle_credentials() or not ensure_kaggle_cli():
        return 1
    if not create_model_if_needed(args):
        return 1

    stage_dir = args.stage_root / args.model_slug / args.framework / args.instance_slug
    metadata = create_instance_metadata(
        owner=args.owner,
        model_slug=args.model_slug,
        instance_slug=args.instance_slug,
        framework=args.framework,
        overview=args.overview,
        usage=args.usage,
    )
    stage_instance_payload(args.source, stage_dir, metadata)
    size_result = subprocess.run(["du", "-sh", str(stage_dir)], check=False, text=True, capture_output=True)
    if size_result.stdout.strip():
        print("Payload size:", size_result.stdout.strip(), flush=True)

    if not create_or_version_instance(args, stage_dir):
        return 1
    print(f"Ready: https://www.kaggle.com/models/{args.owner}/{args.model_slug}", flush=True)
    print(f"Mount path: /kaggle/input/models/{args.owner}/{args.model_slug}/{args.framework}/{args.instance_slug}/1", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
