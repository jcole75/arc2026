#!/usr/bin/env python3
"""Copy the current repo layout into `/kaggle/working`."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KAGGLE_WORKING = Path("/kaggle/working")
COPY_ITEMS = ("src", "scripts", "notebooks", "requirements.txt", "README.md", "Makefile")


def setup_kaggle_environment() -> bool:
    print("Setting up Kaggle environment...")
    print(f"Source directory: {PROJECT_ROOT}")
    print(f"Destination: {KAGGLE_WORKING}")

    KAGGLE_WORKING.mkdir(parents=True, exist_ok=True)

    copied = 0
    for item_name in COPY_ITEMS:
        src = PROJECT_ROOT / item_name
        dst = KAGGLE_WORKING / item_name
        if not src.exists():
            continue
        if dst.exists():
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        if src.is_dir():
            shutil.copytree(src, dst)
            file_count = sum(1 for item in dst.rglob("*") if item.is_file())
            print(f"✓ Copied {item_name}/ ({file_count} files)")
        else:
            shutil.copy2(src, dst)
            print(f"✓ Copied {item_name}")
        copied += 1

    if not (KAGGLE_WORKING / "src" / "main.py").exists():
        print("✗ Expected /kaggle/working/src/main.py after copy, but it was not created")
        return False

    print(f"\nKaggle environment setup completed successfully ({copied} items copied)")
    return True


if __name__ == "__main__":
    sys.exit(0 if setup_kaggle_environment() else 1)
