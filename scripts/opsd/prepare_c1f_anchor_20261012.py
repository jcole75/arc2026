#!/usr/bin/env python3
"""CPU-only provenance check and proof panel for the inherited C1f anchor control."""
import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.direct_arm import build_prompt, parse_grid
from scripts.opsd.common import SCHEMA, SOURCE_HASHES, digest, file_hash, load_panel, now, output_path, read_json, write_json
from scripts.opsd.dataset import full_row
from scripts.opsd.hinted_dataset import lengths
from scripts.rft.trace_rows import check_disjoint, read_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--training-stage", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--eval-challenges", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    stage, pool, out = Path(a.training_stage), Path(a.pool), output_path(a.out)
    if out.exists():
        raise ValueError("Use a fresh C1f intake directory")
    if file_hash(a.eval_challenges) != SOURCE_HASHES["eval_challenges"]:
        raise ValueError("Eval120 input hash mismatch")
    if file_hash(a.template) != "065e42f724bcfe3a735ded38d92b34a6a942604e653a0584cc08b1de9bdf70cc":
        raise ValueError("Native unhinted template mismatch")
    tasks, solutions = read_json(pool / "challenges.json"), read_json(pool / "solutions.json")
    evaluation = read_json(a.eval_challenges)  # Inputs only; no eval120 solutions are opened.
    if len(tasks) != 540 or set(tasks) != set(solutions):
        raise ValueError("Wrong rebuilt NVARC v2 pool")
    forbidden = {digest(p["input"]) for t in evaluation.values() for p in t["train"] + t["test"]}
    overlapping = [tid for tid, task in tasks.items()
                   if any(digest(p["input"]) in forbidden for p in task["train"] + task["test"])]
    if overlapping or set(tasks) & set(evaluation):
        raise ValueError("Pool overlaps eval120 inputs or IDs")
    row_paths = {role: stage / (role + "_anchor_24k.jsonl") for role in ("train", "validation")}
    rows = {role: read_rows(path, 24576, True) for role, path in row_paths.items()}
    check_disjoint(rows["train"], rows["validation"])
    build = read_json(stage / "row_build.json")
    if [len(rows[r]) for r in ("train", "validation")] != [122, 12] or any(
            build[r] != len(rows[r]) for r in rows):
        raise ValueError("Inherited anchor row count drift")
    traces_path = stage / "anchor_traces_20261012.jsonl.gz"
    with gzip.open(traces_path, "rt") as f:
        trace_rows = [json.loads(line) for line in f if line.strip()]
    traces = {(t["task"], t["test_index"], t["attempt"]): t for t in trace_rows}
    if len(traces) != len(trace_rows):
        raise ValueError("Duplicate source traces")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True, trust_remote_code=True)
    template = Path(a.template).read_text()
    sets, trace_hashes = {}, {}
    for role, rs in rows.items():
        for r in rs:
            key = (r["task"], r["test_index"], r["attempt"])
            t = traces[key]
            expected_messages = [{"role": "user", "content": build_prompt(template, tasks[r["task"]], r["test_index"])}]
            if (r["kind"] != "anchor_own_correct" or r["attempt"] != 1 or t.get("finish") != "stop"
                    or t["messages"] != expected_messages or r["student_prompt_sha256"] != hashlib.sha256(
                        json.dumps(expected_messages, sort_keys=True).encode()).hexdigest()
                    or parse_grid(t["content"]) != solutions[r["task"]][r["test_index"]]):
                raise ValueError("Anchor is not a correct unhinted first trace: " + str(key))
            candidate = {**r, "messages": expected_messages, "reasoning": t["reasoning"], "content": t["content"]}
            encoded = full_row(candidate, tokenizer, 24576)
            if encoded is None or any(encoded[k] != r[k] for k in
                    ("input_ids", "loss_mask", "prompt_tokens", "target_tokens")):
                raise ValueError("Anchor row differs from its complete original prompt/target: " + str(key))
            trace_hashes["/".join(map(str, key))] = digest(t)
        sets[role] = {"rows": len(rs), "tasks": len({r["task"] for r in rs}),
                      "path": str(row_paths[role]), "sha256": file_hash(row_paths[role]),
                      "input_tokens": sum(len(r["input_ids"]) for r in rs),
                      "target_tokens": sum(sum(r["loss_mask"][1:]) for r in rs),
                      "lengths": lengths([len(r["input_ids"]) for r in rs])}
    proof_rows, seen = [], set()
    for r in sorted(rows["train"], key=lambda r: (len(r["input_ids"]), r["candidate_sha256"])):
        if r["task"] not in seen and len(r["input_ids"]) <= 8192:
            proof_rows.append(r); seen.add(r["task"])
            if len(proof_rows) == 2:
                break
    if len(proof_rows) != 2:
        raise ValueError("Need two complete short anchor proof rows from different training tasks")
    roles = {role: sorted({r["task"] for r in rs}) for role, rs in rows.items()}
    roles["pilot"] = []
    ids = sorted(set(roles["train"] + roles["validation"]))
    panel = out / "anchor_panel"
    write_json(panel / "challenges.json", {t: tasks[t] for t in ids})
    write_json(panel / "host/solutions.json", {t: solutions[t] for t in ids})
    write_json(panel / "host/excluded_eval120_ids.json", sorted(evaluation))
    names = ("challenges.json", "host/solutions.json", "host/excluded_eval120_ids.json")
    manifest = {"schema": SCHEMA, "created_ct": now(), "task_ids": ids, "task_ids_sha256": digest(ids),
                "roles": roles, "role_ids_sha256": {k: digest(v) for k, v in roles.items()},
                "files_sha256": {name: file_hash(panel / name) for name in names},
                "purpose": "C1f own-correct unhinted anchor deployment proof; no solve pilot"}
    write_json(panel / "manifest.json", manifest)
    load_panel(panel)
    proof_path = out / "proof_two.jsonl"
    with proof_path.open("x") as f:
        f.write("".join(json.dumps(r) + "\n" for r in proof_rows))
    receipt = {"created_ct": now(), "sets": sets, "cap": 24576, "task_disjoint": True,
               "original_targets_and_masks_verified": True, "native_unhinted_prompts_verified": True,
               "pool_tasks": len(tasks), "eval120_input_overlap_tasks": overlapping,
               "evaluation_solutions_opened": False, "panel": str(panel),
               "panel_task_ids_sha256": manifest["task_ids_sha256"],
               "proof_rows": [{k: r[k] for k in ("task", "test_index", "candidate_sha256", "prompt_tokens", "target_tokens")}
                              for r in proof_rows], "proof_rows_sha256": file_hash(proof_path),
               "row_build": build, "row_build_sha256": file_hash(stage / "row_build.json"),
               "launch_sha256": file_hash(stage / "launch.sh"),
               "trace_archive_sha256": file_hash(traces_path), "selected_trace_sha256": trace_hashes,
               "inherited_prompt_hash_serialization": "json.dumps(messages, sort_keys=True), default separators",
               "pool_files_sha256": {name: file_hash(pool / name) for name in ("challenges.json", "solutions.json", "manifest.json")},
               "eval_challenges_sha256": file_hash(a.eval_challenges), "template_sha256": file_hash(a.template),
               "proof_selection": "Two shortest complete training rows at/below 8192, from distinct tasks; frozen before serving"}
    write_json(out / "intake.json", receipt)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
