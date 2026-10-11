#!/usr/bin/env python3
"""C1c: freeze verified hints, then distill complete student reasoning into unhinted rows."""
import argparse
import gzip
import hashlib
import json
import math
import re
import shutil
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.direct_arm import build_prompt, hinted_prompt, parse_grid
from scripts.opsd.common import SOURCE_HASHES, digest, file_hash, load_panel, now, output_path, read_json, write_json
from scripts.opsd.dataset import full_row, target_text
from scripts.opsd.teacher_dataset import TEMPLATE_SHA256, load_targets, select_smoke, split_tasks
from scripts.rft.trace_rows import check_disjoint


def lengths(values):
    ordered = sorted(values)
    return {"count": len(values), "sum": sum(values), "min": min(values) if values else None,
            "median": statistics.median(values) if values else None,
            "p90": ordered[max(0, math.ceil(len(values) * .9) - 1)] if values else None,
            "max": max(values) if values else None}


def content_through_grid(content):
    """Preserve generated content through its final parsed grid; never rewrite the grid."""
    expected = parse_grid(content)
    if expected is None:
        raise ValueError("No final grid")
    end = None
    for match in re.finditer(r"\[\s*\[[\d,\s\[\]]*\]\s*\]", content):
        try:
            grid = json.loads(match.group())
        except ValueError:
            continue
        if grid == expected:
            end = match.end()
    if end is None:
        raise ValueError("Grid span missing")
    return content[:end].strip()


def candidate_token_lengths(candidate, tokenizer):
    """Count token IDs explicitly; chat-template tokenization may return a mapping."""
    prompt = tokenizer.apply_chat_template(candidate["messages"], tokenize=False, add_generation_prompt=True,
                                           reasoning_effort="xhigh")
    return {"prompt_tokens": len(tokenizer(prompt, add_special_tokens=False)["input_ids"]),
            "target_tokens": len(tokenizer(target_text(candidate), add_special_tokens=False)["input_ids"])}


def trace_candidate(trace, task, solution, template, rule, source_hash):
    tid, index, attempt = trace["task"], trace["test_index"], trace["attempt"]
    messages = [{"role": "user", "content": build_prompt(template, task, index)}]
    expected = [{"role": "user", "content": hinted_prompt(messages[0]["content"], rule)}]
    if trace["messages"] != expected:
        raise ValueError("Generated prompt is not the frozen RULE_HINT path")
    if trace.get("hint_sha256") != hashlib.sha256(rule.encode()).hexdigest():
        raise ValueError("Hint hash drift")
    count = (trace.get("usage") or {}).get("completion_tokens")
    if trace.get("max_tokens") != 65536 or trace.get("seed") != 20260910 + attempt - 1:
        raise ValueError("Generation cap/seed drift")
    if trace.get("finish") != "stop" or type(count) is not int or count >= 65536:
        return None, "unfinished_or_capped"
    grid = parse_grid(trace.get("content") or "")
    if grid != solution:
        return None, "unparsed" if grid is None else "grid_mismatch"
    if not trace.get("reasoning") or not trace["reasoning"].strip():
        return None, "missing_reasoning"
    content = content_through_grid(trace["content"])
    candidate = {"task": tid, "parent_task": tid, "test_index": index, "attempt": attempt,
                 "kind": "hinted_student", "messages": messages, "reasoning": trace["reasoning"],
                 "content": content, "finish": trace["finish"], "source_sha256": source_hash,
                 "student_prompt_sha256": digest(messages), "completion_tokens": count,
                 "hint_sha256": trace["hint_sha256"],
                 "trailing_content_removed_chars": len(trace["content"].strip()) - len(content)}
    text = target_text(candidate)
    if "<|im_start|>" in text or "<|im_end|>" in text[:-len("<|im_end|>\n")]:
        return None, "chat_control_token"
    # Keep the model's own hint-conditioned reasoning verbatim, including references to a rule.
    # Such references are counted in the audit; they are never silently edited out.
    candidate["hint_reference_in_reasoning"] = bool(re.search(r"\b(hint|provided rule|given rule)\b", trace["reasoning"], re.I))
    candidate["candidate_sha256"] = digest(candidate)
    return candidate, None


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


def build(a):
    out = output_path(a.out)
    if out.exists():
        raise ValueError("Use a fresh frozen dataset directory")
    manifest, tasks, solutions = load_panel(a.panel)
    hint_receipt = read_json(Path(a.hints).with_name("receipt.json"))
    hints = read_json(a.hints)
    if (file_hash(a.hints) != hint_receipt["hints_sha256"] or set(hints) != set(tasks)
            or file_hash(a.template) != TEMPLATE_SHA256
            or file_hash(Path(a.panel) / "manifest.json") != hint_receipt["panel_manifest_sha256"]):
        raise ValueError("Frozen generation inputs drift")
    template = Path(a.template).read_text()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    direct = Path(a.direct)
    records = [json.loads(line) for line in (direct / "records.jsonl").read_text().splitlines() if line.strip()]
    launched = [json.loads(line) for line in (direct / "requests.jsonl").read_text().splitlines() if line.strip()]
    record_map = {(r["task"], r["test_index"], r["attempt"]): r for r in records}
    if len(record_map) != len(records):
        raise ValueError("Duplicate generation records")
    sets = {"train": [], "validation": []}
    rejected, candidates, dropped, seen = [], [], [], set()
    source_hashes = {}
    for path in sorted((direct / "traces").glob("*_a*.json.gz")):
        trace = json.loads(gzip.open(path, "rt").read())
        t, j, attempt = trace["task"], trace["test_index"], trace["attempt"]
        if t not in tasks or type(j) is not int or not 0 <= j < len(tasks[t]["test"]) or attempt not in (1, 2):
            raise ValueError("Generation crossed the frozen training boundary")
        key = (t, j, attempt)
        if key in seen or key not in record_map or trace["usage"] != record_map[key].get("usage"):
            raise ValueError("Trace/record identity or usage drift")
        seen.add(key)
        source_hashes[path.name] = file_hash(path)
        c, error = trace_candidate(trace, tasks[t], solutions[t][j], template, hints[t], source_hashes[path.name])
        if error:
            rejected.append({"task": t, "test_index": j, "attempt": attempt, "reason": error})
            continue
        candidates.append(c)
        row = full_row(c, tokenizer, a.max_len)
        if row is None:
            measured = candidate_token_lengths(c, tokenizer)
            n = measured["prompt_tokens"] + measured["target_tokens"]
            dropped.append({"task": t, "test_index": j, "attempt": attempt, "total_tokens": n,
                            **measured,
                            "completion_tokens": c["completion_tokens"], "reason": "over_max_len"})
            continue
        row.update({k: c[k] for k in ("attempt", "source_sha256", "hint_sha256", "completion_tokens")})
        sets["train" if t in manifest["roles"]["train"] else "validation"].append(row)
    check_disjoint(sets["train"], sets["validation"])
    sets["overfit_two"] = select_smoke(sets["train"], a.max_len) if len({r["task"] for r in sets["train"]}) >= 2 else []
    out.mkdir(parents=True)
    shutil.copytree(a.panel, out / "panel")
    usable = sets["train"] + sets["validation"]
    passed = (len(candidates) >= 60 and len({c["task"] for c in candidates}) >= 40
              and len(usable) >= 60 and len({r["task"] for r in usable}) >= 40
              and bool(sets["validation"]) and len(sets["overfit_two"]) == 2)
    stats = {"expected_requests": sum(len(t["test"]) for t in tasks.values()) * 2,
             "launched_requests": len(launched), "completed_records": len(records), "saved_traces": len(seen),
             "launched_without_terminal_record": len(launched) - len(records),
             "api_errors": sum(bool(r.get("error")) for r in records),
             "finish_stop": sum(r.get("finish") == "stop" for r in records),
             "finish_length": sum(r.get("finish") == "length" for r in records),
             "completed_completion_tokens": sum((r.get("usage") or {}).get("completion_tokens", 0) for r in records),
             "completed_prompt_tokens": sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in records),
             "kept_before_length_rows": len(candidates), "kept_before_length_tasks": len({c["task"] for c in candidates}),
             "kept_completion_lengths": lengths([c["completion_tokens"] for c in candidates]),
             "usable_completion_lengths": lengths([r["completion_tokens"] for r in usable]),
             "usable_rows": len(usable), "usable_tasks": len({r["task"] for r in usable}),
             "dropped_over_max_len": dropped, "rejected": rejected,
             "hint_references_in_kept_reasoning": sum(c["hint_reference_in_reasoning"] for c in candidates),
             "trailing_content_removed_rows": sum(c["trailing_content_removed_chars"] > 0 for c in candidates)}
    receipt = {"schema": "arc2-opsd-c1c-data-v1", "created_ct": now(), "max_len": a.max_len,
               "truncated_rows": 0, "hint_in_sft_prompt": False, "reasoning_shortened": False,
               "eval120_intersection": [], "evaluation_solutions_opened": False, "task_disjoint": True,
               "split_seed": hint_receipt["split_seed"], "roles": manifest["roles"], "stats": stats,
               "passed_yield_gate": passed, "sets": {}, "generation_inputs": hint_receipt,
               "generation_records_sha256": file_hash(direct / "records.jsonl"),
               "generation_requests_sha256": file_hash(direct / "requests.jsonl"),
               "trace_files_sha256": source_hashes,
               "tokenizer_files_sha256": {n: file_hash(Path(a.tokenizer) / n) for n in
                   ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json")}}
    for name, rows in sets.items():
        path = out / (name + ".jsonl")
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        tids = sorted({r["task"] for r in rows})
        receipt["sets"][name] = {"rows": len(rows), "tasks": len(tids), "task_ids": tids,
            "task_ids_sha256": digest(tids), "sha256": file_hash(path),
            "total_tokens": sum(len(r["input_ids"]) for r in rows),
            "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
            "target_tokens": sum(r["target_tokens"] for r in rows),
            "lengths": lengths([len(r["input_ids"]) for r in rows])}
    write_json(out / "dataset_receipt.json", receipt)
    sample = sorted(candidates, key=lambda c: (c["completion_tokens"], c["candidate_sha256"]))
    picks = [sample[i] for i in sorted({0, len(sample) // 2, len(sample) - 1})] if sample else []
    write_json(out / "kept_examples.json", picks)
    print(json.dumps({k: v for k, v in receipt.items() if k != "trace_files_sha256"}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    for name in ("inputs", "panel", "c1b-receipt", "template", "out"):
        p.add_argument("--" + name, required=True)
    p = sub.add_parser("build")
    for name in ("panel", "direct", "hints", "tokenizer", "template", "out"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--max-len", type=int, default=49152)
    a = ap.parse_args()
    (prepare if a.command == "prepare" else build)(a)


if __name__ == "__main__":
    main()
