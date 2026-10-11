#!/usr/bin/env python3
"""Freeze C1b's verified C5/C5b targets in the original 27B direct/xhigh format.

CPU preparation only. No teacher calls, GPU work, evaluation labels, programs in
SFT, target windows, or automatic progression through the training gates.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.direct_arm import build_prompt, fmt, parse_grid
from scripts.opsd.common import (SCHEMA, SOURCE_HASHES, digest, file_hash, now,
                                 output_path, read_json, validate_sources, write_json)
from scripts.opsd.dataset import full_row, screen
from scripts.rft.trace_rows import check_disjoint

TEMPLATE_SHA256 = "065e42f724bcfe3a735ded38d92b34a6a942604e653a0584cc08b1de9bdf70cc"
CHECKS = ("training_pairs_exact", "predicted_test_grids_exact",
          "program_prediction_consistent", "teacher_isolation_and_completion", "verified")


def split_tasks(ids, seed):
    if len(ids) != len(set(ids)) or len(ids) < 3:
        raise ValueError("Need unique task IDs before splitting")
    ordered = sorted(ids, key=lambda t: (digest([seed, t]), t))
    count = math.ceil(len(ids) * 0.1)
    return {"train": sorted(ordered[count:]), "validation": sorted(ordered[:count]), "pilot": []}


def load_targets(target_path, manifest, receipt, challenges, solutions, evaluation):
    raw = Path(target_path).read_bytes().splitlines(keepends=True)
    if (receipt.get("passed") is not True or receipt.get("verified_targets") != 147
            or receipt.get("row_hashes_checked") != 147 or receipt.get("eval120_intersection") != []
            or file_hash(target_path) != receipt.get("verified_targets_sha256")
            or file_hash(target_path) != manifest["target_file_sha256"]):
        raise ValueError("C5b delivery receipt/count/target hash mismatch")
    rows = [json.loads(line) for line in raw]
    ids = [r["task_id"] for r in rows]
    if (len(ids) != 147 or len(set(ids)) != 147 or ids != manifest["verified_task_ids"]
            or digest(ids) != manifest["verified_task_ids_sha256"]
            or len(manifest["rows"]) != len(rows)):
        raise ValueError("Teacher membership or row receipt coverage mismatch")
    if set(ids) & set(evaluation) or not set(ids) <= set(challenges):
        raise ValueError("Teacher tasks cross the official training boundary")
    for index, (raw_line, row, expected) in enumerate(zip(raw, rows, manifest["rows"]), 1):
        checks = {k: row["checks"][k] for k in CHECKS}
        actual = {"row_number": index, "task_id": row["task_id"], "cohort": expected["cohort"],
                  "row_sha256": digest(row),
                  "row_bytes_sha256": hashlib.sha256(raw_line.rstrip(b"\n")).hexdigest(),
                  "challenge_sha256": row["challenge_sha256"], "program_sha256": digest(row["program"]),
                  "explanation_sha256": digest(row["explanation"]),
                  "prediction_sha256": digest(row["predicted_test_outputs"]), "checks": checks}
        tid = row["task_id"]
        if actual != expected or not all(v is True for v in checks.values()):
            raise ValueError("Teacher row receipt/check drift: " + tid)
        if (row["split"] != "training" or row["source_task_id"] != tid
                or row["challenge_sha256"] != digest(challenges[tid])
                or row["predicted_test_outputs"] != solutions[tid]):
            raise ValueError("Teacher premises or training-split predictions changed: " + tid)
    return rows


def candidates(targets, tasks, template):
    result = []
    for target in targets:
        tid = target["task_id"]
        explanation = target["explanation"].strip()
        if (len(explanation) < 40 or "```" in explanation or "def transform(" in explanation
                or any(x in explanation for x in ("<think>", "</think>", "<|im_start|>", "<|im_end|>"))):
            raise ValueError("Explanation is incomplete or contains program/chat markup: " + tid)
        for j, grid in enumerate(target["predicted_test_outputs"]):
            messages = [{"role": "user", "content": build_prompt(template, tasks[tid], j)}]
            value = {"task": tid, "parent_task": tid, "test_index": j, "kind": "verified_teacher",
                     "messages": messages, "reasoning": explanation, "content": fmt(grid), "finish": "stop",
                     "teacher_row_sha256": digest(target), "student_prompt_sha256": digest(messages)}
            errors = screen(value)
            if errors or parse_grid(value["content"]) != grid:
                raise ValueError("Unusable standalone target: " + tid + ": " + str(errors))
            value["candidate_sha256"] = digest({k: value[k] for k in
                ("task", "test_index", "teacher_row_sha256", "student_prompt_sha256", "reasoning", "content")})
            result.append(value)
    return result


def select_smoke(rows, max_len=8192):
    selected, seen = [], set()
    for row in sorted(rows, key=lambda r: (len(r["input_ids"]), r["candidate_sha256"])):
        if len(row["input_ids"]) <= max_len and row["task"] not in seen:
            selected.append(row); seen.add(row["task"])
        if len(selected) == 2:
            return selected
    raise ValueError("Need two complete rows from distinct training tasks within the smoke limit")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("targets", "manifest", "delivery-receipt", "training-challenges",
                 "training-solutions", "eval-challenges", "tokenizer", "template", "out"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--seed", type=int, default=20261010)
    ap.add_argument("--max-len", type=int, default=49152)
    a = ap.parse_args(); out = output_path(a.out)
    if out.exists():
        raise ValueError("Use a fresh frozen dataset directory")
    if file_hash(a.template) != TEMPLATE_SHA256:
        raise ValueError("Requires the exact original ARC Prize template")
    paths = {"training_challenges": a.training_challenges, "training_solutions": a.training_solutions,
             "eval_challenges": a.eval_challenges}
    for name, path in paths.items():
        if file_hash(path) != SOURCE_HASHES[name]:
            raise ValueError("Unrecognized official source: " + name)
    tasks, solutions, evaluation = [read_json(paths[k]) for k in paths]
    validate_sources(tasks, solutions, evaluation)
    if len(evaluation) != 120:
        raise ValueError("Requires the full eval120 exclusion set")
    manifest, delivery = read_json(a.manifest), read_json(a.delivery_receipt)
    if delivery.get("manifest_sha256") != file_hash(a.manifest):
        raise ValueError("Delivery verification does not bind this manifest")
    if (digest(sorted(evaluation)) != manifest["eval120_exclusion"]["ids_sha256"]
            or manifest["eval120_exclusion"]["evaluation_solutions_opened"] is not False):
        raise ValueError("Evaluation exclusion drift")
    targets = load_targets(a.targets, manifest, delivery, tasks, solutions, evaluation)
    ids = sorted(t["task_id"] for t in targets)
    roles = split_tasks(ids, a.seed)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    sets = {"train": [], "validation": []}
    train_ids = set(roles["train"])
    for candidate in candidates(targets, tasks, Path(a.template).read_text()):
        row = full_row(candidate, tok, a.max_len)
        if row is None:
            raise ValueError("Complete target exceeds --max-len: " + candidate["task"])
        sets["train" if row["task"] in train_ids else "validation"].append(
            {**row, "teacher_row_sha256": candidate["teacher_row_sha256"]})
    check_disjoint(sets["train"], sets["validation"])
    sets["overfit_two"] = select_smoke(sets["train"])
    panel_dir = out / "panel"
    artifacts = {"challenges.json": {t: tasks[t] for t in ids},
                 "host/solutions.json": {t: solutions[t] for t in ids},
                 "host/excluded_eval120_ids.json": sorted(evaluation)}
    for name, value in artifacts.items():
        write_json(panel_dir / name, value)
    panel = {"schema": SCHEMA, "created_ct": now(), "task_ids": ids, "task_ids_sha256": digest(ids),
             "roles": roles, "role_ids_sha256": {k: digest(v) for k, v in roles.items()},
             "files_sha256": {name: file_hash(panel_dir / name) for name in artifacts},
             "purpose": "C1b verified teacher adapter checks; no additional solve-pilot role"}
    write_json(panel_dir / "manifest.json", panel)
    receipt = {"schema": "arc2-opsd-c1b-data-v1", "created_ct": now(), "seed": a.seed,
               "verified_teacher_tasks": len(targets), "source_hashes": SOURCE_HASHES,
               "teacher_targets_sha256": file_hash(a.targets), "teacher_manifest_sha256": file_hash(a.manifest),
               "delivery_receipt_sha256": file_hash(a.delivery_receipt), "template_sha256": file_hash(a.template),
               "panel_manifest_sha256": file_hash(panel_dir / "manifest.json"),
               "tokenizer": str(Path(a.tokenizer).resolve()), "tokenizer_files_sha256": {},
               "program_text_in_sft": False, "effort": "xhigh", "grid_format": "json",
               "max_len": a.max_len, "truncated_rows": 0, "eval120_intersection": [], "sets": {}}
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json", "config.json"):
        path = Path(a.tokenizer) / name
        if path.is_file():
            receipt["tokenizer_files_sha256"][name] = file_hash(path)
    for name, rows in sets.items():
        path = out / (name + ".jsonl")
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        tids = sorted({r["task"] for r in rows})
        receipt["sets"][name] = {"rows": len(rows), "tasks": len(tids), "task_ids": tids,
            "task_ids_sha256": digest(tids), "sha256": file_hash(path),
            "total_tokens": sum(len(r["input_ids"]) for r in rows),
            "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
            "target_tokens": sum(r["target_tokens"] for r in rows),
            "min_len": min(len(r["input_ids"]) for r in rows),
            "max_len": max(len(r["input_ids"]) for r in rows)}
    write_json(out / "dataset_receipt.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
