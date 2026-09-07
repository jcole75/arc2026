#!/usr/bin/env python3
"""Freeze one ARC-1.5 Hard confirm20 plan from an audited dev10 winner."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_hashes(path: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split(maxsplit=1)
        relative = relative.removeprefix("*").removeprefix("./")
        rows[relative] = digest
    return rows


def require_manifest_file(archive: Path, manifest: dict[str, str], relative: str) -> Path:
    path = archive / relative
    if not path.is_file() or manifest.get(relative) != sha256(path):
        raise SystemExit(f"audited dev artifact drift: {relative}")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-archive", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    archive = args.dev_archive.resolve()
    if not (archive / "AUDIT_COMPLETE").is_file():
        raise SystemExit("dev archive is not audit-complete")
    manifest_path = archive / "SHA256SUMS"
    if not manifest_path.is_file():
        raise SystemExit("dev archive has no SHA256SUMS")
    manifest = manifest_hashes(manifest_path)
    master_path = require_manifest_file(archive, manifest, "run/plan.json")
    summary_path = require_manifest_file(archive, manifest, "run/summary.json")
    master = load(master_path)
    summary = load(summary_path)

    if summary.get("status") != "complete" or summary.get("label_safe") is not True:
        raise SystemExit("dev summary is not complete and label-safe")
    if summary.get("panel_is_selection_dev") is not True:
        raise SystemExit("dev summary selection role drift")
    winner = summary.get("winner")
    if not isinstance(winner, dict):
        raise SystemExit("dev summary has no winner")
    arm_name = str(winner.get("arm"))
    step = int(winner.get("step", -1))
    candidates = {
        (str(row.get("arm")), int(row.get("step", -1)))
        for row in summary.get("candidates", [])
        if isinstance(row, dict)
    }
    if (arm_name, step) not in candidates:
        raise SystemExit("winner is not a scored dev candidate")
    matching = [row for row in master["arms"] if row["name"] == arm_name]
    if len(matching) != 1 or step not in matching[0]["evaluation_checkpoints"]:
        raise SystemExit("winner does not resolve to one frozen dev arm/checkpoint")
    arm = matching[0]

    expected = [f"task_{value}" for value in range(51, 81)]
    confirm_ids = expected[10:]
    panel = master["panel"]
    if panel["task_ids"] != expected or panel["confirm_task_ids"] != confirm_ids:
        raise SystemExit("master ARC-1.5 hard30 confirmation panel drift")
    if int(panel["confirm_query_count"]) != 20:
        raise SystemExit("confirmation query-count drift")
    if sha256(args.runner) != master["runtime"]["child_runner_sha256"]:
        raise SystemExit("LLaDA runner identity drift")

    ttt = dict(master["common_ttt"])
    # The curve runner requires a zero checkpoint to verify that every task
    # starts from the same frozen adapter state.  Confirmation remains bound
    # to ``step``; checkpoint zero is diagnostic and cannot be selected.
    checkpoints = [0] if step == 0 else [0, step]
    ttt.update({"steps": step, "evaluation_checkpoints": checkpoints})
    inference = dict(master["inference"])
    inference.update(
        {
            "recursions": int(arm["recursions"]),
            "infer_augs": int(arm["infer_augs"]),
            "batch_size": int(arm["batch_size"]),
        }
    )
    runtime = dict(master["runtime"])
    runtime["runner_sha256"] = runtime.pop("child_runner_sha256")
    plan = {
        "format_version": 1,
        "protocol": "architects-llada-arc15-hard61-80-confirm20-frozen-dev-winner-v1",
        "run_id": (
            "architects_llada_arc15_hard61_80_confirm20_"
            f"{arm_name}_step{step}_gh200b_20260901"
        ),
        "panel": {
            "task_ids": confirm_ids,
            "task_count": 20,
            "query_count": 20,
            "challenge_sha256": panel["panel_challenges_sha256"],
            "role": "untouched_confirmation_only",
        },
        "model": master["model"],
        "initial_adapter": master["initial_adapter"],
        "ttt": ttt,
        "inference": inference,
        "runtime": runtime,
        "label_safety": {
            **master["label_safety"],
            "scoring": "offline controller-only after confirmation generation is terminal",
        },
        "promotion": {
            "requires_cuda_reserved_bytes_at_most": master["selection"][
                "requires_cuda_reserved_bytes_at_most"
            ],
            "confirmation_must_not_reselect_settings": True,
        },
        "selection_provenance": {
            "dev_archive": str(archive),
            "dev_plan_sha256": sha256(master_path),
            "dev_summary_sha256": sha256(summary_path),
            "winner": winner,
            "selection_rule": master["selection"],
            "confirmation_labels_may_not_change_policy": True,
        },
    }
    if args.output.exists():
        raise SystemExit(f"refusing existing output: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": sha256(args.output),
                "winner": {"arm": arm_name, "step": step},
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
