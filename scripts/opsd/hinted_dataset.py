#!/usr/bin/env python3
"""C1c: freeze verified hints, then distill complete student reasoning into unhinted rows."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.direct_arm import hinted_prompt
from scripts.opsd.common import SOURCE_HASHES, digest, file_hash, load_panel, now, output_path, read_json, write_json
from scripts.opsd.teacher_dataset import TEMPLATE_SHA256, load_targets, split_tasks


def prepare(a):
    out = output_path(a.out)
    if out.exists():
        raise ValueError("Use a fresh generation input directory")
    inputs = Path(a.inputs)
    paths = {"training_challenges": inputs / "arc-agi-2_training_challenges.json",
             "training_solutions": inputs / "arc-agi-2_training_solutions.json",
             "eval_challenges": inputs / "arc-agi-2_evaluation_challenges.json"}
    for key, path in paths.items():
        if file_hash(path) != SOURCE_HASHES[key]:
            raise ValueError("Official source drift: " + key)
    if file_hash(a.template) != TEMPLATE_SHA256:
        raise ValueError("Original ARC Prize template drift")
    panel, challenges, solutions = load_panel(a.panel)
    old = read_json(a.c1b_receipt)
    target_path = inputs / "all_verified_targets.jsonl"
    manifest_path = inputs / "all_verified_manifest.json"
    delivery_path = inputs / "delivery_verification.json"
    manifest, delivery = read_json(manifest_path), read_json(delivery_path)
    if (delivery["manifest_sha256"] != file_hash(manifest_path)
            or file_hash(target_path) != old["teacher_targets_sha256"]
            or file_hash(manifest_path) != old["teacher_manifest_sha256"]
            or file_hash(delivery_path) != old["delivery_receipt_sha256"]):
        raise ValueError("Frozen C1b teacher receipt drift")
    tasks, labels, evaluation = [read_json(paths[k]) for k in paths]
    rows = load_targets(target_path, manifest, delivery, tasks, labels, evaluation)
    ids = sorted(r["task_id"] for r in rows)
    if (ids != panel["task_ids"] or panel["roles"] != split_tasks(ids, old["seed"])
            or any(challenges[t] != tasks[t] or solutions[t] != labels[t] for t in ids)
            or manifest["eval120_exclusion"]["ids_sha256"] != digest(sorted(evaluation))
            or manifest["eval120_exclusion"]["evaluation_solutions_opened"] is not False):
        raise ValueError("C1b panel, split, or eval exclusion drift")
    hints = {r["task_id"]: r["explanation"].strip() for r in rows}
    for rule in hints.values():
        hinted_prompt("Your response:", rule)
    write_json(out / "hints.json", hints)
    receipt = {"schema": "arc2-opsd-c1c-hints-v1", "created_ct": now(),
               "teacher_tasks": len(ids), "test_outputs": sum(len(challenges[t]["test"]) for t in ids),
               "task_ids_sha256": digest(ids), "source_hashes": SOURCE_HASHES,
               "template_sha256": TEMPLATE_SHA256, "hints_sha256": file_hash(out / "hints.json"),
               "teacher_targets_sha256": file_hash(target_path), "teacher_manifest_sha256": file_hash(manifest_path),
               "delivery_receipt_sha256": file_hash(delivery_path),
               "c1b_dataset_receipt_sha256": file_hash(a.c1b_receipt),
               "panel_manifest_sha256": file_hash(Path(a.panel) / "manifest.json"),
               "split_seed": old["seed"], "eval120_intersection": [], "evaluation_solutions_opened": False}
    write_json(out / "receipt.json", receipt)
    print(json.dumps(receipt, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    for name in ("inputs", "panel", "c1b-receipt", "template", "out"):
        p.add_argument("--" + name, required=True)
    a = ap.parse_args()
    prepare(a)


if __name__ == "__main__":
    main()
