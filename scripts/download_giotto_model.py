#!/usr/bin/env python3
"""Download the Giotto ARC LongT5 checkpoint from Zenodo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import urllib.request


RECORD_ID = "18612211"
DEFAULT_TARGET = Path("/media/jcole75/Acer/arc2026-models/giotto/arc-model")
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the Giotto ARC LongT5 model from Zenodo.")
    parser.add_argument("--target", default=str(DEFAULT_TARGET), help="Directory to place the checkpoint files.")
    parser.add_argument("--force", action="store_true", help="Re-download even if files already exist.")
    return parser.parse_args()


def fetch_record() -> dict:
    with urllib.request.urlopen(API_URL, timeout=60) as response:
        return json.load(response)


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output)


def main() -> int:
    args = parse_args()
    target = Path(args.target).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)

    usage = shutil.disk_usage(target)
    print(f"Target: {target}")
    print(f"Free space: {usage.free / (1024 ** 3):.2f} GiB")

    record = fetch_record()
    files = record.get("files") or []
    if not files:
        print(f"❌ No files found in Zenodo record {RECORD_ID}")
        return 1

    print(f"Downloading {len(files)} file(s) from Zenodo record {RECORD_ID}...")
    for item in files:
        name = str(item.get("key") or "").strip()
        url = ((item.get("links") or {}).get("self") or "").strip()
        if not name or not url:
            continue
        destination = target / name
        if destination.exists() and not args.force:
            print(f"  • Skipping existing {name}")
            continue
        print(f"  • {name}")
        _download(url, destination)

    config_path = target / "config.json"
    if not config_path.is_file():
        print(f"❌ Download completed but {config_path} is missing")
        return 1

    print(f"✓ Giotto model available at {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
