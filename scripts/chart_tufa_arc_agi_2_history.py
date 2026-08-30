"""Download and chart Tufa Labs' ARC-AGI-2 public leaderboard history."""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import requests


COMPETITION = "arc-prize-2026-arc-agi-2"
TEAM_NAME = "Tufa Labs"
HISTORY_URL = (
    "https://tonghuikang--arc3-leaderboard-monitor-get-history.modal.run?comp=arc2"
)
REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "artifacts" / "leaderboards" / COMPETITION
RAW_PATH = OUTPUT_DIR / "historical_leaderboard_snapshot.json"
CSV_PATH = OUTPUT_DIR / "tufa_labs_history.csv"
CHART_PATH = OUTPUT_DIR / "tufa_labs_score_history.png"


def main() -> None:
    response = requests.get(HISTORY_URL, timeout=60)
    response.raise_for_status()
    payload = response.json()

    matches = [row for row in payload["positions"] if row[1].casefold() == TEAM_NAME.casefold()]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {TEAM_NAME!r} row, found {matches}")

    team_id, team_name, rank, submission_count, current_score = matches[0][:5]
    history = payload["history"][str(team_id)]
    records = []
    running_best = float("-inf")
    for date_key, (score_text, runtime_minutes) in sorted(history.items()):
        score = float(score_text)
        is_new_high = score > running_best
        running_best = max(running_best, score)
        records.append(
            {
                "date": date_key[:10],
                "public_score": score,
                "runtime_minutes": runtime_minutes,
                "new_high": is_new_high,
            }
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    dates = [datetime.strptime(row["date"], "%Y-%m-%d") for row in records]
    scores = [row["public_score"] for row in records]
    improvements = [row["new_high"] for row in records]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=160)
    ax.step(dates, scores, where="post", color="#1f6feb", linewidth=2.8)
    ax.scatter(dates, scores, color="#1f6feb", edgecolor="white", linewidth=1.2, s=65, zorder=3)

    for date, score, is_new_high in zip(dates, scores, improvements):
        if is_new_high:
            ax.annotate(
                f"{score:.2f}",
                xy=(date, score),
                xytext=(0, 11),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                fontweight="bold",
                color="#174ea6",
            )

    ax.set_title(
        "Tufa Labs — ARC-AGI-2 Public Leaderboard Score",
        loc="left",
        fontsize=17,
        fontweight="bold",
        pad=18,
    )
    ax.text(
        0,
        1.015,
        f"Daily historical snapshots · current rank #{rank} · {submission_count} Kaggle submissions",
        transform=ax.transAxes,
        fontsize=10,
        color="#555555",
    )
    ax.set_ylabel("Public score")
    ax.set_xlabel("Snapshot date (UTC)")
    ax.set_ylim(bottom=0, top=max(scores) * 1.18)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", visible=False)
    ax.text(
        0,
        -0.16,
        "Source: Kaggle current leaderboard + Tong Hui Kang historical leaderboard archive. "
        "Steps show the best score visible in each daily snapshot.",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#666666",
    )
    fig.tight_layout()
    fig.savefig(CHART_PATH, bbox_inches="tight")
    plt.close(fig)

    print(f"Team: {team_name} (ID {team_id})")
    print(f"Current: rank {rank}, score {current_score}, submissions {submission_count}")
    print(f"History rows: {len(records)}")
    print(f"CSV: {CSV_PATH}")
    print(f"Chart: {CHART_PATH}")
    print(f"Raw history: {RAW_PATH}")


if __name__ == "__main__":
    main()
