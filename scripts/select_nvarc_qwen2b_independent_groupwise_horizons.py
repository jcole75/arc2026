#!/usr/bin/env python3
"""Select independently bracketed no-ID and fresh-ID grouped-TTT horizons."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def steps_from_arm(arm: str) -> int:
    match = re.search(r"_s(\d+)$", arm)
    if match is None:
        raise ValueError(f"arm does not encode its horizon: {arm}")
    return int(match.group(1))


def key(row: dict[str, Any]) -> tuple[float, ...]:
    score = row["score"]
    valid_views = row.get("valid_decode_views")
    requested_views = row.get("requested_decode_views")
    decoded_cell = (
        -1.0
        if valid_views == 0 and requested_views is not None and requested_views > 0
        else float(score["macro_best_attempt_cell_accuracy"])
    )
    return (
        -int(score["exact_task_count"]),
        -decoded_cell,
        float(row["ttt_seconds"]),
        int(row["steps"]),
    )


def decode_view_counts(result: dict[str, Any]) -> tuple[int | None, int | None]:
    """Return parseable/requested decode views when the source result records them."""
    task_rows = [
        task
        for group in result.get("group_reports", [])
        for task in group.get("tasks", [])
    ]
    if not task_rows or any(
        "valid_views" not in task or "requested_views" not in task
        for task in task_rows
    ):
        return None, None
    return (
        sum(int(task["valid_views"]) for task in task_rows),
        sum(int(task["requested_views"]) for task in task_rows),
    )


def decode_view_counts_from_path(path: Path) -> tuple[int | None, int | None]:
    return decode_view_counts(load(path)) if path.is_file() else (None, None)


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-verification", type=Path, required=True)
    parser.add_argument("--noid-upper-root", type=Path, required=True)
    parser.add_argument("--noid-adaptive-root", type=Path)
    parser.add_argument("--id-refined-root", type=Path, required=True)
    parser.add_argument("--id-adaptive-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline_path = args.baseline_verification.resolve()
    noid_root = args.noid_upper_root.resolve()
    id_root = args.id_refined_root.resolve()
    noid_verify_path = noid_root / "verification.json"
    id_verify_path = id_root / "verification.json"
    for path in (baseline_path, noid_verify_path, id_verify_path):
        require(path.is_file(), f"missing verified input: {path}")
    require((noid_root / "VERIFY_COMPLETE").is_file(), "no-ID upper frontier is not sealed")
    require((id_root / "VERIFY_COMPLETE").is_file(), "fresh-ID refined frontier is not sealed")

    baseline, noid_verify, id_verify = map(load, (baseline_path, noid_verify_path, id_verify_path))
    require(
        baseline.get("status") in {"verified", "verified_complete"},
        "baseline verification status drift",
    )
    require(noid_verify.get("status") == "verified", "no-ID verification status drift")
    require(id_verify.get("status") == "verified", "fresh-ID verification status drift")
    task_ids = baseline["task_ids"]
    solutions_sha = baseline["solutions_sha256"]
    for receipt in (noid_verify, id_verify):
        require(receipt.get("solutions_sha256") == solutions_sha, "development labels differ across frontiers")
        if "task_ids" in receipt:
            require(receipt["task_ids"] == task_ids, "development task panel drift")

    noid_records = []
    base_noid = baseline["best_no_id"]
    noid_records.append({
        "arm": base_noid["arm"],
        "steps": int(base_noid["global_optimizer_updates"]),
        "score": base_noid["score"],
        "ttt_seconds": float(base_noid["ttt_seconds"]),
        "source": "baseline_verification",
        "valid_decode_views": base_noid.get("valid_decode_views"),
        "requested_decode_views": base_noid.get("requested_decode_views"),
    })
    for arm, score in noid_verify["scores"].items():
        result = load(noid_root / arm / "result.json")
        valid_views, requested_views = decode_view_counts(result)
        noid_records.append({
            "arm": arm,
            "steps": steps_from_arm(arm),
            "score": score,
            "ttt_seconds": float(result["group_reports"][0]["ttt_seconds"]),
            "source": "noid_upper_verification",
            "valid_decode_views": valid_views,
            "requested_decode_views": requested_views,
        })
    selected_noid = min(noid_records, key=key)
    noid_bracketed = noid_verify.get("endpoint_extension_required") is False
    adaptive_hash = None
    if noid_verify.get("endpoint_extension_required") is True and args.noid_adaptive_root is not None:
        adaptive_root = args.noid_adaptive_root.resolve()
        adaptive_path = adaptive_root / "verification.json"
        require((adaptive_root / "VERIFY_COMPLETE").is_file() and adaptive_path.is_file(), "no-ID adaptive extension is incomplete")
        adaptive = load(adaptive_path)
        require(adaptive.get("status") == "verified", "no-ID adaptive verification status drift")
        require(adaptive.get("task_ids") == task_ids, "no-ID adaptive task panel drift")
        require(adaptive.get("solutions_sha256") == solutions_sha, "no-ID adaptive labels drift")
        for arm, score in adaptive["scores"].items():
            result = load(adaptive_root / arm / "result.json")
            valid_views, requested_views = decode_view_counts(result)
            noid_records.append({
                "arm": arm,
                "steps": steps_from_arm(arm),
                "score": score,
                "ttt_seconds": float(result["group_reports"][0]["ttt_seconds"]),
                "source": "noid_adaptive_verification",
                "valid_decode_views": valid_views,
                "requested_decode_views": requested_views,
            })
        selected_noid = min(noid_records, key=key)
        noid_bracketed = adaptive.get("endpoint_bracketed") is True
        adaptive_hash = sha256(adaptive_path)

    id_records = []
    base_id = baseline["factorized_control"]
    id_records.append({
        "arm": base_id["arm"],
        "steps": int(base_id["global_optimizer_updates"]),
        "prompt_steps": int(base_id["prompt_steps"]),
        "score": base_id["score"],
        "ttt_seconds": float(base_id["ttt_seconds"]),
        "source": "baseline_verification",
    })
    for arm, score in id_verify["scores"].items():
        if arm == base_id["arm"]:
            continue
        valid_views, requested_views = decode_view_counts_from_path(
            id_root / arm / "result.json"
        )
        id_records.append({
            "arm": arm,
            "steps": steps_from_arm(arm),
            "prompt_steps": 8,
            "score": score,
            "ttt_seconds": float(id_verify["ttt_seconds"][arm]),
            "source": "id_refined_verification",
            "valid_decode_views": valid_views,
            "requested_decode_views": requested_views,
        })
    selected_id = min(id_records, key=key)
    id_bracketed = int(selected_id["steps"]) < max(int(row["steps"]) for row in id_records)
    id_adaptive_hash = None
    if not id_bracketed and args.id_adaptive_root is not None:
        id_adaptive_root = args.id_adaptive_root.resolve()
        id_adaptive_path = id_adaptive_root / "verification.json"
        require((id_adaptive_root / "VERIFY_COMPLETE").is_file() and id_adaptive_path.is_file(), "fresh-ID adaptive extension is incomplete")
        id_adaptive = load(id_adaptive_path)
        require(id_adaptive.get("status") == "verified", "fresh-ID adaptive verification status drift")
        require(id_adaptive.get("task_ids") == task_ids, "fresh-ID adaptive task panel drift")
        require(id_adaptive.get("solutions_sha256") == solutions_sha, "fresh-ID adaptive labels drift")
        for arm, score in id_adaptive["scores"].items():
            valid_views, requested_views = decode_view_counts_from_path(
                id_adaptive_root / arm / "result.json"
            )
            id_records.append({
                "arm": arm,
                "steps": steps_from_arm(arm),
                "prompt_steps": 8,
                "score": score,
                "ttt_seconds": float(id_adaptive["ttt_seconds"][arm]),
                "source": "id_adaptive_verification",
                "valid_decode_views": valid_views,
                "requested_decode_views": requested_views,
            })
        selected_id = min(id_records, key=key)
        id_bracketed = id_adaptive.get("endpoint_bracketed") is True
        id_adaptive_hash = sha256(id_adaptive_path)

    status = "verified" if noid_bracketed and id_bracketed else "extension_required"
    receipt = {
        "schema": "nvarc-qwen2b-independent-groupwise-horizon-selection-v1",
        "status": status,
        "selection_policy": "maximum exact tasks, maximum decoded macro cell accuracy (zero-valid-view fallback is ineligible for partial-accuracy preference), minimum TTT seconds, minimum updates",
        "task_ids": task_ids,
        "solutions_sha256": solutions_sha,
        "no_id": {
            "endpoint_bracketed": noid_bracketed,
            "steps": int(selected_noid["steps"]),
            "lora_learning_rate": 0.002,
            "selected_arm": selected_noid["arm"],
            "records": sorted(noid_records, key=lambda row: int(row["steps"])),
        },
        "fresh_id": {
            "endpoint_bracketed": id_bracketed,
            "steps": int(selected_id["steps"]),
            "prompt_steps": int(selected_id["prompt_steps"]),
            "lora_learning_rate": 0.002,
            "prompt_learning_rate": 0.03,
            "selected_arm": selected_id["arm"],
            "records": sorted(id_records, key=lambda row: int(row["steps"])),
        },
        "source_hashes": {
            "selector_sha256": sha256(Path(__file__).resolve()),
            "baseline_verification_sha256": sha256(baseline_path),
            "noid_verification_sha256": sha256(noid_verify_path),
            "id_verification_sha256": sha256(id_verify_path),
            "id_adaptive_verification_sha256": id_adaptive_hash,
            "noid_adaptive_verification_sha256": adaptive_hash,
        },
    }
    atomic_json(args.output.resolve(), receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if status == "verified" else 3


if __name__ == "__main__":
    raise SystemExit(main())
