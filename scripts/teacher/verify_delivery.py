#!/usr/bin/env python3
"""Fast read-only receipt verification for the C1 merged target consumer."""
import argparse
import json
from pathlib import Path

from common import digest, file_hash, read_jsonl
from merge import require, row_receipts


def verify(out):
    complete = json.loads((out / "MERGE_COMPLETE.json").read_text())
    require(complete["status"] == "complete", "Incomplete delivery")
    for name, expected in complete["artifacts_sha256"].items():
        require(file_hash(out / name) == expected, "Delivery artifact hash mismatch: " + name)
    manifest = json.loads((out / "all_verified_manifest.json").read_text())
    summary = json.loads((out / "all_verified_summary.json").read_text())
    require(manifest["summary"] == summary, "Manifest/summary mismatch")
    raw = (out / "all_verified_targets.jsonl").read_bytes().splitlines(keepends=True)
    receipts = row_receipts(raw, [r["cohort"] for r in manifest["rows"]])
    require(receipts == manifest["rows"], "Per-row receipt mismatch")
    require(file_hash(out / "all_verified_targets.jsonl") == manifest["target_file_sha256"], "Target file drift")
    require(len(raw) == complete["verified_targets"] == summary["verified_targets"] >= 120, "Target count mismatch")
    ids = [r["task_id"] for r in receipts]
    require(ids == manifest["verified_task_ids"] and digest(ids) == manifest["verified_task_ids_sha256"], "Verified ID drift")
    source_bytes = []
    for cohort in manifest["source_cohorts"]:
        directory = Path(cohort["directory"])
        for name, expected in cohort["artifacts_sha256"].items():
            require(file_hash(directory / name) == expected, "Source cohort artifact drift: " + name)
        source_bytes.append((directory / "verified_targets.jsonl").read_bytes())
    require(b"".join(source_bytes) == b"".join(raw), "Merged rows differ from frozen cohort exports")
    eval_ids = json.loads((Path(manifest["source_cohorts"][0]["directory"]) / "host/excluded_eval_ids.json").read_text())
    require(len(eval_ids) == 120 and digest(eval_ids) == manifest["eval120_exclusion"]["ids_sha256"]
            and not set(manifest["eligible_task_ids"]) & set(eval_ids), "Evaluation exclusion drift")
    tasks = read_jsonl(out / "all_task_results.jsonl")
    require(len(tasks) == len({t["task_id"] for t in tasks}) == summary["eligible_tasks"] == 162, "Task coverage mismatch")
    require({r["task_id"] for r in receipts} == {t["task_id"] for t in tasks if t["verified"]}, "Verified task coverage mismatch")
    require(all(all(r["checks"].values()) for r in receipts), "A verified row failed an acceptance check")
    return {"passed": True, "eligible_tasks": len(tasks), "verified_targets": len(raw),
            "row_hashes_checked": len(receipts), "eval120_intersection": [],
            "verified_targets_sha256": manifest["target_file_sha256"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    print(json.dumps(verify(Path(args.out).resolve()), indent=2))


if __name__ == "__main__":
    main()
