#!/usr/bin/env python3
"""Measure exact compile and prompt-length throughput levers for LongT5 DRM."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import time

from scripts import run_layerdo_compute_match_pilots as pilots
from scripts.codet5_compute_match_registry import by_name


RUN = Path(
    os.environ.get(
        "DRM_LONGT5_OPTIMIZATION_RUN",
        "/lambda/nfs/east-3/arc2026-drm/runs/"
        "drm_w1280_longt5_compile_prompt_throughput_20260818",
    )
)
STEPS = int(os.environ.get("DRM_LONGT5_OPTIMIZATION_STEPS", "60"))


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    for marker in ("COMPLETE", "FAILED"):
        path = RUN / marker
        if path.exists():
            path.unlink()
    (RUN / "STARTED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    pilots.EXPANDED_PILOTS = RUN
    base = by_name("longt5_layerdo_full_edit")
    cases = (
        ("eager_3400", base, False),
        ("compile_3400", base, True),
        ("eager_2800", replace(base, max_prompt_tokens=2800), False),
        ("eager_2400", replace(base, max_prompt_tokens=2400), False),
    )
    rows: list[dict[str, object]] = []
    for name, candidate, compile_enabled in cases:
        env = pilots.environment()
        if compile_enabled:
            env.pop("DISABLE_COMPILE", None)
            env["TORCH_COMPILE_MODE"] = "default"
            env["TORCHINDUCTOR_CACHE_DIR"] = str(RUN / "torchinductor-cache")
        arm = RUN / "arms" / name
        row = pilots.measure(
            candidate,
            batch=112,
            microbatch=16,
            steps=STEPS,
            arm=arm,
            env=env,
            kind="confirmation",
        )
        row["arm"] = name
        row["compile_enabled"] = compile_enabled
        rows.append(row)
        atomic_json(RUN / "progress.json", {"rows": rows})

    eligible = [
        row
        for row in rows
        if row.get("exit_status") == 0
        and row.get("training_examples_per_second") is not None
    ]
    if not eligible:
        raise RuntimeError("no optimization arm completed")
    winner = max(eligible, key=lambda row: float(row["training_examples_per_second"]))
    baseline = next(row for row in rows if row["arm"] == "eager_3400")
    summary = {
        "status": "complete",
        "mechanics_only": True,
        "steps_per_arm": STEPS,
        "batch": 112,
        "encoder_microbatch": 16,
        "rows": rows,
        "winner": winner,
        "winner_speedup_vs_baseline": (
            float(winner["training_examples_per_second"])
            / float(baseline["training_examples_per_second"])
        ),
        "prompt_length_arms_change_encoder_input": True,
        "compile_arm_preserves_model_and_input": True,
    }
    atomic_json(RUN / "summary.json", summary)
    (RUN / "COMPLETE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        RUN.mkdir(parents=True, exist_ok=True)
        (RUN / "FAILED").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
        raise
