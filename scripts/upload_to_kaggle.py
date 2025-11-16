#!/usr/bin/env python3
"""
Script to create/update Kaggle dataset with solution code files
Excludes the notebook file and uploads everything else
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PROJECT_ROOT = Path(__file__).parent.parent
METADATA_PATH = PROJECT_ROOT / "dataset-metadata.json"


def setup_kaggle_credentials():
    """Setup Kaggle API credentials"""
    home_dir = Path.home()
    kaggle_dir = home_dir / ".kaggle"
    kaggle_dir.mkdir(exist_ok=True)

    # Copy credentials file
    creds_source = PROJECT_ROOT / "kaggle_credentials.json"
    creds_dest = kaggle_dir / "kaggle.json"

    if creds_dest.exists():
        print(f"✓ Found existing Kaggle credentials at {creds_dest}")
        return True

    env_username = os.getenv("KAGGLE_USERNAME")
    env_key = os.getenv("KAGGLE_KEY")
    if env_username and env_key:
        creds_dest.write_text(json.dumps({"username": env_username, "key": env_key}))
        os.chmod(creds_dest, 0o600)  # Set proper permissions
        print(f"✓ Kaggle credentials written from environment variables to {creds_dest}")
        return True

    if creds_source.exists():
        shutil.copy2(creds_source, creds_dest)
        os.chmod(creds_dest, 0o600)  # Set proper permissions
        print(f"✓ Kaggle credentials setup at {creds_dest}")
        return True
    else:
        print(f"❌ Credentials file not found at {creds_source}")
        return False


def create_dataset_archive():
    """Create a temporary directory with all files except the notebook"""
    source_dir = PROJECT_ROOT
    temp_dir = tempfile.mkdtemp(prefix="arc2025_dataset_")
    temp_path = Path(temp_dir)

    print(f"Creating dataset archive in {temp_path}")

    # Files and directories to include
    # Source path relative to project root: Destination path in archive root
    include_mapping = {
        "src/": "src/",  # Keep the full src directory structure
        "requirements.txt": "requirements.txt",
        "README.md": "README.md",
        ".gitignore": ".gitignore",
        "docs/ARC_TECHNICAL_REFERENCE.md": "ARC_TECHNICAL_REFERENCE.md",
        "docs/CONFIGURATION_GUIDE.md": "CONFIGURATION_GUIDE.md",
        "docs/DOCUMENTATION_INDEX.md": "DOCUMENTATION_INDEX.md",
        "docs/INTERACTION_GUIDE.md": "INTERACTION_GUIDE.md",
        "docs/KAGGLE_SETUP_GUIDE.md": "KAGGLE_SETUP_GUIDE.md",
        "docs/PROJECT_DOCUMENTATION.md": "PROJECT_DOCUMENTATION.md",
        "docs/READY_TO_UPLOAD.md": "READY_TO_UPLOAD.md",
        "docs/TEST_RESULTS.md": "TEST_RESULTS.md",
        "scripts/setup_kaggle.py": "setup_kaggle.py",
    }

    # Files to exclude
    exclude_patterns = [
        "*.ipynb",
        "__pycache__/",
        "*.pyc",
        "*.pyo",
        ".git/",
        "kaggle_credentials.json",
        "dataset-metadata.json",
        "upload_to_kaggle.py",
        "update_dataset.py",
        "*.log",
        "submission.json",
        "test_submission*.json",
    ]

    copied_files = []

    # Copy files and directories
    for source_pattern, dest_pattern in include_mapping.items():
        source_path = source_dir / source_pattern
        dest_path = temp_path / dest_pattern

        if source_path.is_file():
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, dest_path)
            copied_files.append(dest_pattern)
            print(f"  ✓ Copied file: {source_pattern} to {dest_pattern}")

        elif source_path.is_dir():
            # Ensure the parent of the destination directory exists if dest_pattern includes subdirectories
            # e.g. if dest_pattern is 'foo/bar/', mkdir for 'foo'
            if "/" in dest_pattern.strip("/"):  # Check if dest_pattern is like 'foo/bar/'
                dest_path.parent.mkdir(parents=True, exist_ok=True)

            shutil.copytree(source_path, dest_path, ignore=shutil.ignore_patterns(*exclude_patterns))
            copied_files.append(f"{dest_pattern}/ (directory)")
            print(f"  ✓ Copied directory: {source_pattern}/ to {dest_pattern}/")

            # Count files in directory
            file_count = len([f for f in dest_path.rglob("*") if f.is_file()])
            print(f"    - Contains {file_count} files")

    # Copy dataset metadata
    # This assumes 'dataset-metadata.json' is in the project root (source_dir)
    metadata_source = METADATA_PATH
    metadata_dest = temp_path / "dataset-metadata.json"
    shutil.copy2(metadata_source, metadata_dest)

    print(f"\n📦 Dataset archive created with {len(copied_files)} items:")
    for item in copied_files:
        print(f"   - {item}")

    return temp_path


def check_dataset_exists(dataset_id: str) -> bool:
    """Check if dataset already exists on Kaggle."""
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
        if "404" in stderr or "Not found" in stderr:
            return False
        print(f"⚠️  Unable to confirm dataset '{dataset_id}': {stderr or exc.stdout}")
        return False


def load_dataset_metadata() -> dict:
    """Load dataset metadata JSON for title/id defaults."""
    if not METADATA_PATH.exists():
        return {}
    try:
        return json.loads(METADATA_PATH.read_text())
    except json.JSONDecodeError as exc:
        print(f"⚠️  Failed to parse dataset metadata at {METADATA_PATH}: {exc}")
        return {}


def create_or_update_dataset(temp_path, is_update=False):
    """Create new dataset or update existing one"""

    if is_update:
        print("\n🔄 Updating existing dataset...")
        cmd = [
            "kaggle",
            "datasets",
            "version",
            "-p",
            str(temp_path),
            "-m",
            "Updated solution code",
            "--dir-mode",
            "zip",
        ]
    else:
        print("\n🆕 Creating new dataset...")
        cmd = ["kaggle", "datasets", "create", "-p", str(temp_path), "--dir-mode", "zip"]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print("✓ Kaggle command executed successfully")
        print(f"Output: {result.stdout}")
        if result.stderr:
            print(f"Warnings: {result.stderr}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Kaggle command failed with code {e.returncode}")
        print(f"Error: {e.stderr}")
        print(f"Output: {e.stdout}")
        return False


def main():
    """Main execution function"""
    print("🚀 ARC 2025 Solution - Kaggle Dataset Uploader")
    print("=" * 60)

    # Setup credentials
    if not setup_kaggle_credentials():
        print("❌ Failed to setup Kaggle credentials")
        return False

    # Check if kaggle CLI is available
    try:
        subprocess.run(["kaggle", "--version"], capture_output=True, check=True)
        print("✓ Kaggle CLI is available")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Kaggle CLI not found. Install with: pip install kaggle")
        return False

    # Determine target dataset id
    metadata = load_dataset_metadata()
    metadata_dataset_id = metadata.get("id", "jcole75/arc2025-solution-public")
    dataset_id = os.getenv("KAGGLE_DATASET_ID", metadata_dataset_id)

    if not dataset_id or "/" not in dataset_id:
        print(f"❌ Invalid dataset id '{dataset_id}'. Expected format 'owner/slug'.")
        return False

    dataset_slug = dataset_id.split("/", 1)[-1]
    print(f"\n🎯 Target dataset: {dataset_id}")

    # Create dataset archive
    temp_path = create_dataset_archive()

    try:
        # Check if dataset exists
        dataset_exists = check_dataset_exists(dataset_id)

        if dataset_exists:
            print(f"\n📋 Dataset '{dataset_id}' already exists, will update it")
            success = create_or_update_dataset(temp_path, is_update=True)
        else:
            print(f"\n📋 Dataset '{dataset_id}' doesn't exist, will create it")
            success = create_or_update_dataset(temp_path, is_update=False)

        if success:
            print("\n🎉 SUCCESS!")
            print(f"Dataset available at: https://www.kaggle.com/datasets/{dataset_id}")
            print("\nTo use in notebook, add this dataset as input and access files at:")
            print(f"  /kaggle/input/{dataset_slug}/")
        else:
            print("\n❌ FAILED to upload dataset")
            return False

    finally:
        # Cleanup temp directory
        shutil.rmtree(temp_path)
        print(f"\n🧹 Cleaned up temporary directory: {temp_path}")

    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
