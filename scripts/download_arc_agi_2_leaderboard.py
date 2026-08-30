"""Download the ARC-AGI-2 Kaggle leaderboard without exposing credentials."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import zipfile

import requests


COMPETITION = "arc-prize-2026-arc-agi-2"
URL = f"https://www.kaggle.com/api/v1/competitions/{COMPETITION}/leaderboard/download"
REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "artifacts" / "leaderboards" / COMPETITION
OUTPUT_PATH = OUTPUT_DIR / "leaderboard.csv"
ARCHIVE_PATH = OUTPUT_DIR / "leaderboard_download.zip"


def main() -> None:
    credentials_path = Path.home() / ".kaggle" / "kaggle.json"
    credentials = json.loads(credentials_path.read_text(encoding="utf-8"))
    response = requests.get(
        URL,
        auth=(credentials["username"], credentials["key"]),
        timeout=60,
    )
    response.raise_for_status()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_PATH.write_bytes(response.content)
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise RuntimeError(f"Expected one CSV in leaderboard archive, found {csv_names}")
        csv_bytes = archive.read(csv_names[0])
        dated_name = csv_names[0].replace(":", "-")
        (OUTPUT_DIR / dated_name).write_bytes(csv_bytes)
        OUTPUT_PATH.write_bytes(csv_bytes)

    with OUTPUT_PATH.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    print(f"Downloaded {len(rows)} leaderboard rows to {OUTPUT_PATH}")
    print(f"Raw archive: {ARCHIVE_PATH}")
    if rows:
        print(f"Columns: {', '.join(rows[0])}")


if __name__ == "__main__":
    main()
