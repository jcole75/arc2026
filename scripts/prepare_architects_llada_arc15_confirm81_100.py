#!/usr/bin/env python3
"""Freeze a second untouched confirm20 from the already-confirmed LLaDA policy."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_hashes(path: Path) -> dict[str, str]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split(maxsplit=1)
        rows[relative.removeprefix("*").removeprefix("./")] = digest
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-plan", type=Path, required=True)
    parser.add_argument("--prior-archive", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    archive = args.prior_archive.resolve()
    manifest_path = archive / "SHA256SUMS"
    if not (archive / "AUDIT_COMPLETE").is_file() or not manifest_path.is_file():
        raise SystemExit("prior confirmation is not audit-complete")
    manifest = manifest_hashes(manifest_path)
    summary_path = archive / "run/summary.json"
    if manifest.get("run/summary.json") != sha256(summary_path):
        raise SystemExit("prior confirmation summary drift")
    prior_plan = load(args.prior_plan)
    archived_plan = load(archive / "run/plan.json")
    if prior_plan != archived_plan or sha256(args.prior_plan) != sha256(archive / "run/plan.json"):
        raise SystemExit("prior confirmation plan drift")
    summary = load(summary_path)
    if not (
        summary.get("status") == "complete"
        and summary.get("label_safe") is True
        and summary.get("confirmation_did_not_reselect_settings") is True
        and float(summary.get("official_top2_points", 0)) >= 10.0
    ):
        raise SystemExit("prior confirmation did not pass the replication gate")
    if sha256(args.runner) != prior_plan["runtime"]["runner_sha256"]:
        raise SystemExit("runner identity drift")

    source = load(args.challenges)
    task_ids = [f"task_{value}" for value in range(81, 101)]
    subset = {
        task_id: {
            "train": source[task_id]["train"],
            "test": [{"input": row["input"]} for row in source[task_id]["test"]],
        }
        for task_id in task_ids
    }
    encoded = json.dumps(subset, sort_keys=True, separators=(",", ":")) + "\n"
    if sum(len(subset[task_id]["test"]) for task_id in task_ids) != 20:
        raise SystemExit("second confirmation query-count drift")

    plan = copy.deepcopy(prior_plan)
    plan["protocol"] = "architects-llada-arc15-hard81-100-confirm20-frozen-confirmed-policy-v1"
    plan["run_id"] = (
        "architects_llada_arc15_hard81_100_confirm20_"
        "ttt16_r4_a8_b2_step16_gh200b_20260901"
    )
    plan["panel"] = {
        "task_ids": task_ids,
        "task_count": 20,
        "query_count": 20,
        "challenge_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
        "role": "second_untouched_confirmation_only",
    }
    plan["selection_provenance"]["first_confirmation_archive"] = str(archive)
    plan["selection_provenance"]["first_confirmation_summary_sha256"] = sha256(summary_path)
    plan["selection_provenance"]["first_confirmation_top2_points"] = summary[
        "official_top2_points"
    ]
    plan["selection_provenance"]["confirmation_labels_may_not_change_policy"] = True
    if args.output.exists():
        raise SystemExit(f"refusing existing output: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": sha256(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
