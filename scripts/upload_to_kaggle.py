#!/usr/bin/env python3
"""Create or update the private Kaggle code dataset for ARC Prize 2026."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_PATH = PROJECT_ROOT / "dataset-metadata.json"
DEFAULT_DATASET_ID = "jcole75/arc2026-solution-code"
DATASET_URL_PREFIX = "https://www.kaggle.com/datasets/"

DRM_RUNTIME_PATHS: tuple[str, ...] = (
    "drm/DenoisingRecursionModels/configs",
    "drm/DenoisingRecursionModels/dataset",
    "drm/DenoisingRecursionModels/diffusion",
    "drm/DenoisingRecursionModels/evaluators",
    "drm/DenoisingRecursionModels/models",
    "drm/DenoisingRecursionModels/utils",
    "drm/DenoisingRecursionModels/evaluate_checkpoint.py",
    "drm/DenoisingRecursionModels/evaluate_checkpoint_ensemble.py",
    "drm/DenoisingRecursionModels/finetune_checkpoint.py",
    "drm/DenoisingRecursionModels/drm_optimizers.py",
    "drm/DenoisingRecursionModels/kaggle_drm_runner.py",
    "drm/DenoisingRecursionModels/pretrain.py",
    "drm/DenoisingRecursionModels/puzzle_dataset.py",
    "drm/DenoisingRecursionModels/requirements-kaggle.txt",
    "drm/DenoisingRecursionModels/LICENSE",
    "drm/DenoisingRecursionModels/UPSTREAM_REVISION",
)

DRM_REQUIRED_RUNTIME_FILES: tuple[str, ...] = (
    "drm/DenoisingRecursionModels/drm_optimizers.py",
)

INCLUDE_PATHS: tuple[str, ...] = (
    "src",
    "scripts",
    "notebooks",
    "data",
    "docs",
    "external",
    "tools",
    "README.md",
    "Makefile",
    "pyproject.toml",
    "requirements.txt",
    "pytest.ini",
    "entry_points.md",
    "agents.md",
    *DRM_RUNTIME_PATHS,
)

EXCLUDE_PATTERNS: tuple[str, ...] = (
    ".git",
    ".venv",
    ".venv-*",
    "__pycache__",
    "*.pyc",
    "*.pyo",
    "*.log",
    "*.tmp",
    ".ipynb_checkpoints",
    "kaggle_credentials.json",
    "dataset-metadata.json",
    "submission.json",
    "test_submission*.json",
    "run_logs",
    "session_logs",
    "scoring_visualizations",
    "dataset_visualizations",
    "training_logs",
    "logs_*",
    "model_fine_tuned*",
    "pretraining",
    "train_dataset_prepared*",
    "dist",
    "build",
)


def setup_kaggle_credentials() -> bool:
    """Ensure Kaggle credentials exist at ~/.kaggle/kaggle.json."""
    home_dir = Path.home()
    kaggle_dir = home_dir / ".kaggle"
    kaggle_dir.mkdir(exist_ok=True)

    creds_source = PROJECT_ROOT / "kaggle_credentials.json"
    creds_dest = kaggle_dir / "kaggle.json"

    if creds_dest.exists():
        print(f"✓ Found existing Kaggle credentials at {creds_dest}")
        return True

    env_username = os.getenv("KAGGLE_USERNAME")
    env_key = os.getenv("KAGGLE_KEY")
    if env_username and env_key:
        creds_dest.write_text(json.dumps({"username": env_username, "key": env_key}))
        os.chmod(creds_dest, 0o600)
        print(f"✓ Wrote Kaggle credentials from environment variables to {creds_dest}")
        return True

    if creds_source.exists():
        shutil.copy2(creds_source, creds_dest)
        os.chmod(creds_dest, 0o600)
        print(f"✓ Copied Kaggle credentials to {creds_dest}")
        return True

    print(f"❌ Kaggle credentials not found at {creds_source} and no KAGGLE_USERNAME/KAGGLE_KEY were provided")
    return False


def ensure_kaggle_cli() -> bool:
    """Verify the Kaggle CLI is available."""
    try:
        result = subprocess.run(["kaggle", "--version"], capture_output=True, text=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Kaggle CLI not found. Install with: pip install kaggle")
        return False
    print(f"✓ {result.stdout.strip()}")
    return True


def load_dataset_metadata() -> dict:
    """Load dataset metadata JSON for title/id defaults."""
    if not METADATA_PATH.exists():
        return {}
    try:
        return json.loads(METADATA_PATH.read_text())
    except json.JSONDecodeError as exc:
        print(f"⚠️ Failed to parse dataset metadata at {METADATA_PATH}: {exc}")
        return {}


def build_upload_metadata(dataset_id: str, metadata: dict | None = None) -> dict:
    """Build dataset-metadata.json in the format expected by Kaggle CLI uploads."""
    metadata = metadata or {}
    info = metadata.get("info") if isinstance(metadata.get("info"), dict) else {}
    title = metadata.get("title") or info.get("title") or "ARC Prize 2026 Solution Code"
    subtitle = metadata.get("subtitle") or info.get("subtitle") or ""
    description = metadata.get("description") or info.get("description") or ""
    keywords = metadata.get("keywords") or info.get("keywords") or ["python"]
    licenses = metadata.get("licenses") or info.get("licenses") or [{"name": "CC0-1.0"}]
    return {
        "id": dataset_id,
        "title": title,
        "subtitle": subtitle,
        "description": description,
        "isPrivate": True,
        "licenses": licenses,
        "keywords": keywords,
    }


def _copy_path(src: Path, dst: Path) -> int:
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return 1
    if src.is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*EXCLUDE_PATTERNS))
        return sum(1 for item in dst.rglob("*") if item.is_file())
    return 0


def _validate_drm_runtime_payload(payload: Path) -> None:
    missing = [
        relative_path
        for relative_path in DRM_REQUIRED_RUNTIME_FILES
        if not (payload / relative_path).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Kaggle DRM runtime payload is incomplete; missing: " + ", ".join(missing)
        )


def create_dataset_archive(
    dataset_id: str,
    metadata: dict | None = None,
    include_paths: Iterable[str] = INCLUDE_PATHS,
) -> Path:
    """Create a temporary directory with the code dataset payload."""
    temp_dir = tempfile.mkdtemp(prefix="arc2026_dataset_")
    temp_path = Path(temp_dir)

    print(f"Creating dataset payload in {temp_path}")
    copied: list[str] = []

    for relative_path in include_paths:
        src = PROJECT_ROOT / relative_path
        if not src.exists():
            continue
        dst = temp_path / relative_path
        file_count = _copy_path(src, dst)
        copied.append(f"{relative_path} ({file_count} file{'s' if file_count != 1 else ''})")

    metadata_dest = temp_path / "dataset-metadata.json"
    metadata_dest.write_text(json.dumps(build_upload_metadata(dataset_id, metadata), indent=2) + "\n")
    _validate_drm_runtime_payload(temp_path)

    print("\n📦 Dataset payload contents:")
    for item in copied:
        print(f"  • {item}")
    return temp_path


def check_dataset_exists(dataset_id: str) -> bool:
    """Check if the Kaggle dataset already exists."""
    try:
        subprocess.run(
            ["kaggle", "datasets", "status", dataset_id],
            capture_output=True,
            text=True,
            check=True,
        )
        return True
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr or ""
        stdout = exc.stdout or ""
        if "404" in stderr or "not found" in stderr.lower():
            return False
        if "403" in stderr or "forbidden" in stderr.lower():
            # Kaggle's status endpoint can return 403 for both a private
            # dataset and a slug that has never been created. Resolve the
            # ambiguity with the authenticated owner listing before choosing
            # between `datasets create` and `datasets version`.
            owner, slug = dataset_id.split("/", 1)
            listing = subprocess.run(
                [
                    "kaggle",
                    "datasets",
                    "list",
                    "--mine",
                    "--search",
                    slug,
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            try:
                records = json.loads(listing.stdout) if listing.stdout.lstrip().startswith("[") else []
            except json.JSONDecodeError:
                records = []
            exists = any(
                str(record.get("ref", "")).lower() == f"{owner}/{slug}".lower()
                for record in records
                if isinstance(record, dict)
            )
            print(
                f"⚠️ Kaggle status returned 403 for '{dataset_id}'; "
                f"authenticated owner listing says {'existing' if exists else 'not found'}."
            )
            return exists
        print(f"⚠️ Unable to confirm dataset '{dataset_id}': {stderr or stdout}")
        return False


def create_or_update_dataset(temp_path: Path, version_note: str, is_update: bool) -> bool:
    """Create or version the Kaggle dataset."""
    if is_update:
        cmd = [
            "kaggle",
            "datasets",
            "version",
            "-p",
            str(temp_path),
            "-m",
            version_note,
            "--dir-mode",
            "zip",
        ]
        print("\n🔄 Updating existing dataset...")
    else:
        cmd = ["kaggle", "datasets", "create", "-p", str(temp_path), "--dir-mode", "zip"]
        print("\n🆕 Creating new private dataset...")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        if not is_update:
            combined = f"{exc.stdout}\n{exc.stderr}".lower()
            if "already exists" in combined or "category already exists" in combined:
                print("⚠️ Create reported an existing dataset. Retrying as a version update.")
                return create_or_update_dataset(temp_path, version_note, is_update=True)
        print(f"❌ Kaggle command failed with code {exc.returncode}")
        if exc.stderr:
            print(exc.stderr)
        if exc.stdout:
            print(exc.stdout)
        return False

    if result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip())
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create or update the ARC Prize 2026 Kaggle code dataset.")
    parser.add_argument(
        "--dataset-id",
        default=os.getenv("KAGGLE_DATASET_ID"),
        help="Dataset id in owner/slug form. Defaults to KAGGLE_DATASET_ID or dataset-metadata.json.",
    )
    parser.add_argument(
        "--version-note",
        default=os.getenv("KAGGLE_DATASET_VERSION_NOTE", "Updated ARC Prize 2026 solution code"),
        help="Version note to use when updating an existing dataset.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    print("ARC Prize 2026 - Kaggle Code Dataset Uploader")
    print("=" * 52)

    if not setup_kaggle_credentials():
        return 1
    if not ensure_kaggle_cli():
        return 1

    metadata = load_dataset_metadata()
    dataset_id = args.dataset_id or metadata.get("id", DEFAULT_DATASET_ID)
    if not dataset_id or "/" not in dataset_id:
        print(f"❌ Invalid dataset id '{dataset_id}'. Expected owner/slug.")
        return 1

    temp_path = create_dataset_archive(dataset_id, metadata)
    try:
        dataset_exists = check_dataset_exists(dataset_id)
        success = create_or_update_dataset(temp_path, args.version_note, is_update=dataset_exists)
    finally:
        shutil.rmtree(temp_path, ignore_errors=True)

    if not success:
        return 1

    dataset_slug = dataset_id.split("/", 1)[1]
    print("\n✓ Dataset upload completed")
    print(f"Dataset: {DATASET_URL_PREFIX}{dataset_id}")
    print(f"Notebook mount path: /kaggle/input/{dataset_slug}/")
    print("Dataset visibility: private by default")
    return 0


if __name__ == "__main__":
    sys.exit(main())
