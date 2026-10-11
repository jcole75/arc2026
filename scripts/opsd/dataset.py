#!/usr/bin/env python3
"""Audit feedback-corrected targets, then build complete, prompt-only, balanced SFT rows.

An audit packet is a review artifact, never a training input. Its 20 targets must receive explicit
semantic reviews. Regex screening alone cannot establish independence or complete premises.
"""
import argparse
import gzip
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.direct_arm import build_prompt, parse_grid
from scripts.opsd.common import SCHEMA, digest, file_hash, load_panel, now, output_path, read_json, write_json

CHECKS = ("feedback_free", "independent_of_wrong_trace", "premises_complete", "not_truncated")
LEAK = re.compile(r"\b(feedback|ground.truth|gold (grid|answer)|wrong cells|given hint)\b|"
                  r"\b(previous|earlier|prior|my first) (answer|attempt|response|trace|solution)\b|"
                  r"\bas (discussed|explained|mentioned) (above|before)\b|"
                  r"\b(answer above|correct output at these cells|you (said|told|indicated))\b", re.I)


def target_text(trace):
    reasoning = (trace.get("reasoning") or "").strip("\n")
    content = (trace.get("content") or "").strip()
    if not reasoning or not content:
        raise ValueError("Missing reasoning or final answer")
    return reasoning + "\n</think>\n\n" + content + "<|im_end|>\n"


def screen(trace):
    errors = []
    if trace.get("finish") != "stop":
        errors.append("unfinished/truncated target")
    try:
        text = target_text(trace)
    except ValueError as exc:
        return errors + [str(exc)]
    if LEAK.search(text):
        errors.append("feedback/prior-trace reference")
    if "<|im_start|>" in text or "<|im_end|>" in text[:-len("<|im_end|>\n")]:
        errors.append("chat control token in target")
    return errors


def trace_files(roots, pattern):
    roots = [roots] if isinstance(roots, (str, Path)) else roots
    result = {}
    for root in roots:
        for path in sorted(Path(root).glob(pattern)):
            if path.name in result and file_hash(path) != file_hash(result[path.name]):
                raise ValueError("Conflicting duplicate trace: " + path.name)
            result[path.name] = path
    return result


def collect(panel, first_dir, feedback_dir, template_path):
    manifest, tasks, solutions = load_panel(panel)
    template = Path(template_path).read_text()
    if file_hash(template_path) != "065e42f724bcfe3a735ded38d92b34a6a942604e653a0584cc08b1de9bdf70cc":
        raise ValueError("C1 requires the original ARC Prize student template")
    allowed = set(tasks); excluded = set(read_json(Path(panel) / "host/excluded_eval120_ids.json"))
    role = {t: r for r, ids in manifest["roles"].items() for t in ids}
    candidates, seen, stats = [], set(), {"first_seen": 0, "first_correct": 0, "corrected": 0, "rejected": []}
    feedback_paths = trace_files(feedback_dir, "*_feedback.json.gz")
    for path in sorted(trace_files(first_dir, "*_a1.json.gz").values()):
        tid = path.name.split("_")[0]
        if tid in excluded:
            raise ValueError("Evaluation trace directory supplied to training pipeline")
        if tid not in allowed:
            continue
        first = json.loads(gzip.open(path, "rt").read())
        t, j = first["task"], first["test_index"]
        if t != tid or type(j) is not int or not 0 <= j < len(tasks[t]["test"]):
            raise ValueError("Trace identity/index mismatch")
        if (t, j) in seen or first.get("attempt") != 1:
            raise ValueError("Source must contain unique first attempts")
        seen.add((t, j)); stats["first_seen"] += 1
        expected_prompt = [{"role": "user", "content": build_prompt(template, tasks[t], j)}]
        if first["messages"] != expected_prompt:
            raise ValueError("First trace is not the original standalone student prompt: " + path.name)
        first_grid = parse_grid(first.get("content") or "")
        correct = first_grid == solutions[t][j] and first.get("finish") == "stop"
        stats["first_correct"] += correct
        trace, source, kind = first, path, "first_correct"
        if not correct:
            if first_grid is None or first.get("finish") != "stop":
                continue
            source = feedback_paths.get(f"{t}_{j}_feedback.json.gz")
            if source is None:
                continue
            trace = json.loads(gzip.open(source, "rt").read())
            if (trace.get("task"), trace.get("test_index"), trace.get("prompt_mode")) != (t, j, "feedback"):
                raise ValueError("Correction identity/mode mismatch")
            if trace.get("source_trace_sha256") != file_hash(path) or trace.get("original_messages") != expected_prompt:
                raise ValueError("Correction's original student prompt/trace hash mismatch")
            history = trace.get("messages", [])
            if (len(history) != 3 or history[0] != expected_prompt[0] or history[1] != {
                    "role": "assistant", "content": first.get("content"), "reasoning_content": first.get("reasoning")}
                    or history[2].get("role") != "user" or not history[2].get("content", "").startswith("Your answer above is wrong.")):
                raise ValueError("Correction is not a replay of its recorded first attempt")
            if parse_grid(trace.get("content") or "") != solutions[t][j] or trace.get("finish") != "stop":
                continue
            kind = "correction"; stats["corrected"] += 1
        if role[t] == "pilot":  # pilot data can be scored, but never supplies a target or validation loss
            continue
        errors = screen(trace)
        item = {"task": t, "parent_task": t, "test_index": j, "role": role[t], "kind": kind,
                "messages": expected_prompt, "reasoning": trace.get("reasoning"), "content": trace.get("content"),
                "finish": trace.get("finish"), "source_sha256": file_hash(source), "first_trace_sha256": file_hash(path),
                "student_prompt_sha256": digest(expected_prompt), "screen_errors": errors}
        item["candidate_sha256"] = digest(item)
        if errors:
            stats["rejected"].append({"task": t, "test_index": j, "kind": kind, "errors": errors})
        candidates.append(item)
    if not stats["first_seen"]:
        raise ValueError("No panel first attempts")
    stats["plain_accuracy"] = stats["first_correct"] / stats["first_seen"]
    stats["plain_plus_observed_feedback_accuracy"] = (stats["first_correct"] + stats["corrected"]) / stats["first_seen"]
    stats["observed_gap"] = stats["corrected"] / stats["first_seen"]
    stats["feedback_completeness_caveat"] = "Union with observed corrections; missing/capped feedback is not assumed solved"
    return manifest, candidates, stats


def audit_packet(manifest, candidates, stats):
    corrections = sorted((c for c in candidates if c["kind"] == "correction" and c["role"] == "train"),
                         key=lambda c: c["candidate_sha256"])
    # Require 20 different tasks, rather than over-auditing several outputs of one puzzle.
    sample, seen = [], set()
    for c in corrections:
        if c["task"] not in seen:
            sample.append(c); seen.add(c["task"])
        if len(sample) == 20:
            break
    if len(sample) != 20:
        raise ValueError(f"Only {len(sample)} corrected training tasks; need 20 before corpus-scale work")
    return {"schema": SCHEMA, "created_ct": now(), "panel_task_ids_sha256": manifest["task_ids_sha256"],
            "stats": stats, "sample": sample,
            "reviews_template": [{"candidate_sha256": c["candidate_sha256"], "reviewer": "", "notes": "",
                                  **{k: None for k in CHECKS}} for c in sample]}


def review_packet(packet, reviews):
    if len(packet["sample"]) != 20 or len({c["task"] for c in packet["sample"]}) != 20:
        raise ValueError("Audit requires 20 distinct corrected training tasks")
    by_hash = {r["candidate_sha256"]: r for r in reviews}
    if len(by_hash) != len(reviews) or set(by_hash) != {c["candidate_sha256"] for c in packet["sample"]}:
        raise ValueError("Missing/duplicate/unknown semantic reviews")
    for item in packet["sample"]:
        r = by_hash[item["candidate_sha256"]]
        if item["screen_errors"] or not all(r.get(k) is True for k in CHECKS):
            raise ValueError("Unsafe, dependent, incomplete, or unreviewed corrected target")
        if not r.get("reviewer", "").strip() or len(r.get("notes", "").strip()) < 40:
            raise ValueError("Semantic review must identify reviewer and give concrete evidence")
    return {"schema": SCHEMA, "created_ct": now(), "passed": True, "targets_audited": 20,
            "panel_task_ids_sha256": packet["panel_task_ids_sha256"], "packet_sha256": digest(packet),
            "sample_sha256": sorted(by_hash), "reviews_sha256": digest(reviews)}


def full_row(candidate, tokenizer, max_len):
    prompt = tokenizer.apply_chat_template(candidate["messages"], tokenize=False, add_generation_prompt=True,
                                            reasoning_effort="xhigh")
    if not prompt.endswith("<think>\n"):
        raise ValueError("Tokenizer generation prompt does not match the xhigh trace rendering")
    p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    g = tokenizer(target_text(candidate), add_special_tokens=False)["input_ids"]
    if len(p) + len(g) > max_len:
        return None  # Never manufacture a target window with missing preceding premises or final answer.
    return {"input_ids": p + g, "loss_mask": [0] * len(p) + [1] * len(g),
            **{k: candidate[k] for k in ("task", "parent_task", "test_index", "kind", "candidate_sha256")},
            "student_prompt_sha256": candidate["student_prompt_sha256"], "prompt_tokens": len(p), "target_tokens": len(g)}


def balanced(candidates):
    corrections = sorted((c for c in candidates if c["kind"] == "correction"), key=lambda c: c["candidate_sha256"])
    easy = sorted((c for c in candidates if c["kind"] == "first_correct"), key=lambda c: c["candidate_sha256"])
    if not corrections or not easy:
        raise ValueError("Each split needs both corrections and correct first attempts")
    return corrections + easy[:len(corrections)]


def require_audit(audit, manifest, candidates):
    if audit.get("schema") != SCHEMA or audit.get("passed") is not True or audit.get("targets_audited") != 20:
        raise ValueError("The 20-target semantic audit has not passed")
    if audit["panel_task_ids_sha256"] != manifest["task_ids_sha256"]:
        raise ValueError("Audit belongs to a different task panel")
    current = {c["candidate_sha256"] for c in candidates if not c["screen_errors"] and c["kind"] == "correction"}
    if len(audit["sample_sha256"]) != 20 or not set(audit["sample_sha256"]) <= current:
        raise ValueError("Audited corrected targets changed or are missing")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("audit-packet", "build"):
        p = sub.add_parser(name)
        p.add_argument("--panel", required=True); p.add_argument("--first-traces", nargs="+", required=True)
        p.add_argument("--feedback-traces", nargs="+", required=True); p.add_argument("--template", required=True)
        p.add_argument("--out", required=True)
        if name == "build":
            p.add_argument("--audit", required=True); p.add_argument("--tokenizer", required=True)
            p.add_argument("--mode", choices=["smoke", "corpus"], required=True)
            p.add_argument("--proof", help="Mandatory NVFP4+MTP overfit-two adapter proof for corpus mode")
            p.add_argument("--max-len", type=int, default=49152)
    review = sub.add_parser("audit-review")
    review.add_argument("--packet", required=True); review.add_argument("--reviews", required=True)
    review.add_argument("--out", required=True)
    a = ap.parse_args(); out = output_path(a.out)
    if a.command == "audit-review":
        value = review_packet(read_json(a.packet), read_json(a.reviews))
        value.update(packet_file_sha256=file_hash(a.packet), reviews_file_sha256=file_hash(a.reviews))
        write_json(out, value); print(json.dumps(value)); return
    manifest, candidates, stats = collect(a.panel, a.first_traces, a.feedback_traces, a.template)
    if a.command == "audit-packet":
        write_json(out, audit_packet(manifest, candidates, stats)); print(json.dumps(stats)); return
    audit = read_json(a.audit); require_audit(audit, manifest, candidates)
    if a.mode == "corpus":
        if not a.proof:
            raise ValueError("Overfit-two NVFP4+MTP adapter proof required before corpus work")
        proof = read_json(a.proof)
        if (proof.get("schema") != SCHEMA or proof.get("passed") is not True or proof.get("purpose") != "overfit"
                or len(proof.get("rows", [])) != 2
                or proof.get("panel_task_ids_sha256") != manifest["task_ids_sha256"]
                or not all(r["mean_abs_diff"] > 1e-3 and r["target_mean_logprob_gain"] > 0 for r in proof["rows"])):
            raise ValueError("Adapter proof is missing, ineffective, or belongs to another panel")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    usable, too_long = [], []
    for c in candidates:
        if c["screen_errors"]:
            continue
        row = full_row(c, tok, a.max_len)
        if row is None:
            too_long.append({"task": c["task"], "test_index": c["test_index"], "kind": c["kind"]})
        else:
            usable.append((c, row))
    rows_by_hash = {c["candidate_sha256"]: r for c, r in usable}
    if a.mode == "smoke":
        smoke = sorted((r for c, r in usable if c["candidate_sha256"] in audit["sample_sha256"]),
                       key=lambda r: (len(r["input_ids"]), r["candidate_sha256"]))[:2]
        if len(smoke) != 2:
            raise ValueError("Need two complete audited rows that fit the smoke limit")
        sets = {"overfit_two.jsonl": smoke}
    else:
        sets = {f"{role}.jsonl": [rows_by_hash[c["candidate_sha256"]] for c in balanced(
            [c for c, r in usable if c["role"] == role])] for role in ("train", "validation")}
    receipt = {"schema": SCHEMA, "created_ct": now(), "mode": a.mode, "stats": stats,
               "panel_task_ids_sha256": manifest["task_ids_sha256"], "audit_file_sha256": file_hash(a.audit),
               "proof_file_sha256": file_hash(a.proof) if a.proof else None, "too_long_rejected": too_long,
               "max_len": a.max_len, "tokenizer": a.tokenizer, "sets": {}}
    for name, rows in sets.items():
        path = out / name
        if path.exists():
            raise ValueError("Refusing to replace dataset")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        receipt["sets"][name] = {"rows": len(rows), "tasks": len({r["task"] for r in rows}),
            "task_ids": sorted({r["task"] for r in rows}), "task_ids_sha256": digest(sorted({r["task"] for r in rows})),
            "input_tokens": sum(len(r["input_ids"]) for r in rows),
            "trained_tokens": sum(sum(r["loss_mask"]) for r in rows), "sha256": file_hash(path),
            "correct_first_rows": sum(r["kind"] == "first_correct" for r in rows),
            "correction_rows": sum(r["kind"] == "correction" for r in rows),
            "trained_tokens_by_kind": {k: sum(sum(r["loss_mask"]) for r in rows if r["kind"] == k)
                                       for k in ("first_correct", "correction")}}
    write_json(out / "dataset_receipt.json", receipt); print(json.dumps(receipt))


if __name__ == "__main__":
    main()
