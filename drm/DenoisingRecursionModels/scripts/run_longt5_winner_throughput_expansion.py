#!/usr/bin/env python3
"""Expand the GH200 throughput frontier for the selected full LongT5 encoder.

This is a mechanics-only screen.  It resumes the preserved pilot source, writes
each short run to an isolated directory, records timing and peak memory, and
deletes the terminal scratch checkpoint after a successful measurement.
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import time

from scripts import run_layerdo_compute_match_pilots as pilots
from scripts.codet5_compute_match_registry import by_name


RUN = Path(
    os.environ.get(
        "DRM_LONGT5_THROUGHPUT_RUN",
        "/lambda/nfs/east-3/arc2026-drm/runs/"
        "drm_w1280_longt5_winner_throughput_expansion_20260817",
    )
)
STEPS = int(os.environ.get("DRM_LONGT5_THROUGHPUT_STEPS", "40"))
HEADROOM_GIB = float(os.environ.get("DRM_LONGT5_THROUGHPUT_HEADROOM_GIB", "80"))
DEFAULT_GRID = "112:16,128:8,128:16,140:8,140:16"
GRID = tuple(
    tuple(int(value) for value in item.split(":"))
    for item in os.environ.get("DRM_LONGT5_THROUGHPUT_GRID", DEFAULT_GRID).split(",")
)


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def eligible(row: dict[str, object]) -> bool:
    return (
        int(row["exit_status"]) == 0
        and row.get("training_examples_per_second") is not None
        and row.get("peak_reserved_gib") is not None
        and float(row["peak_reserved_gib"]) <= HEADROOM_GIB
    )


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "launcher.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return

    for marker in ("FAILED", "COMPLETE"):
        path = RUN / marker
        if path.is_file():
            path.unlink()
    (RUN / "STARTED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")

    # Reuse the proven measurement implementation, but isolate all scratch and
    # result artifacts from the architecture frontier used by the final eval.
    pilots.EXPANDED_PILOTS = RUN
    candidate = by_name("longt5_layerdo_full_edit")
    env = pilots.environment()
    rows: list[dict[str, object]] = []
    for batch, microbatch in GRID:
        arm = RUN / "arms" / f"batch_{batch}_micro_{microbatch}"
        row = pilots.measure(
            candidate,
            batch=batch,
            microbatch=microbatch,
            steps=STEPS,
            arm=arm,
            env=env,
            kind="confirmation",
        )
        rows.append(row)
        atomic_json(RUN / "progress.json", {"rows": rows})

    safe = [row for row in rows if eligible(row)]
    if not safe:
        raise RuntimeError("no expanded LongT5 setting passed the GH200 headroom rule")
    best = max(
        safe,
        key=lambda row: (float(row["training_examples_per_second"]), int(row["batch"])),
    )
    previous = {
        "batch": 112,
        "encoder_microbatch": 8,
        "training_examples_per_second": 39.29824561403509,
        "peak_reserved_gib": 63.74,
    }
    payload = {
        "format_version": 1,
        "status": "complete",
        "candidate": candidate.name,
        "mechanics_only": True,
        "source_checkpoint": str(candidate.source_checkpoint),
        "inherited_weights_reinitialized": False,
        "steps_per_arm": STEPS,
        "headroom_rule": f"peak reserved memory <= {HEADROOM_GIB:g} GiB on a 96 GiB GH200",
        "previous_selected": previous,
        "rows": rows,
        "selected": best,
        "throughput_gain_fraction_vs_previous": (
            float(best["training_examples_per_second"])
            / previous["training_examples_per_second"]
            - 1.0
        ),
    }
    atomic_json(RUN / "summary.json", payload)
    (RUN / "COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        RUN.mkdir(parents=True, exist_ok=True)
        (RUN / "FAILED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
        raise
