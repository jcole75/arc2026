#!/usr/bin/env python3
"""CPU-only C1c module, mask, and prior-format audits; no evaluation labels."""
import argparse
import ast
import gzip
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.opsd.common import file_hash, now, output_path, read_json, write_json
from scripts.opsd.hinted_dataset import lengths
from scripts.opsd.dataset import target_text


def diagnosis(a):
    from transformers import AutoTokenizer
    from scripts.direct_arm import parse_grid
    old = Path(a.c1b)
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    explanations = {r["task_id"]: r["explanation"].strip() for r in
                    map(json.loads, (Path(a.inputs) / "all_verified_targets.jsonl").read_text().splitlines())}
    checked = 0
    target_lengths = []
    for name in ("train", "validation"):
        for row in map(json.loads, (old / "data" / (name + ".jsonl")).read_text().splitlines()):
            text = tok.decode(row["input_ids"][row["prompt_tokens"]:], skip_special_tokens=False)
            actual = text.split("\n</think>\n\n")[0]
            if actual != explanations[row["task"]]:
                raise ValueError("C1b target is not the teacher explanation")
            target_lengths.append(len(tok(actual, add_special_tokens=False)["input_ids"]))
            checked += 1
    direct = old / "gate4_restart/run/direct"
    records = [json.loads(l) for l in (direct / "records.jsonl").read_text().splitlines()]
    reason_lengths, completed, parsed, details = [], [], 0, []
    for r in records:
        if r.get("error"):
            continue
        path = direct / "traces" / f'{r["task"]}_{r["test_index"]}_a1.json.gz'
        trace = json.loads(gzip.open(path, "rt").read())
        n = len(tok(trace.get("reasoning") or "", add_special_tokens=False)["input_ids"])
        reason_lengths.append(n)
        completed.append(r["usage"]["completion_tokens"])
        parsed += parse_grid(trace.get("content") or "") is not None
        details.append({"task": r["task"], "test_index": r["test_index"], "reasoning_tokens": n,
                        "completion_tokens": r["usage"]["completion_tokens"]})
    reference = [json.loads(l) for l in (old / "reference_arm_e/records.jsonl").read_text().splitlines()]
    result = {"created_ct": now(), "c1b_rows_checked": checked, "all_targets_are_teacher_explanation": True,
              "teacher_reasoning_lengths": lengths(target_lengths), "c1b_records": len(records),
              "c1b_errors": sum(bool(r.get("error")) for r in records),
              "c1b_finish_counts": dict(Counter(r.get("finish", "error") for r in records)),
              "c1b_parsed_traces": parsed, "c1b_reasoning_lengths": lengths(reason_lengths),
              "c1b_completion_lengths": lengths(completed),
              "arm_e_completion_lengths": lengths([r["usage"]["completion_tokens"] for r in reference if not r.get("error")]),
              "prior_host_scoring": read_json(old / "eval120_additional_audit.json")["uncapped_paired"],
              "row_details": details, "labels_opened": False,
              "record_sha256": file_hash(direct / "records.jsonl")}
    write_json(output_path(a.out), result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("row_details", "prior_host_scoring")}, indent=2))


def modules(a):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rft"))
    import train_trace_lora as trainer
    trainer.setup_kernels("torch_segmented")
    tree = ast.parse(Path(trainer.__file__).read_text())
    target_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                    and any(isinstance(x, ast.Name) and x.id == "targets" for x in n.targets)]
    assert len(target_nodes) == 1
    targets = ast.literal_eval(target_nodes[0].value)
    config = AutoConfig.from_pretrained(a.tokenizer, local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
        present = {n.split(".")[-1] for n, _ in model.named_modules()}
        selected = [n for n in targets if n in present]
        model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0,
            target_modules=selected, exclude_modules=r".*mtp.*|.*visual.*", task_type="CAUSAL_LM"))
    params = [{"name": n, "shape": list(p.shape), "numel": p.numel()} for n, p in model.named_parameters() if p.requires_grad]
    families = Counter()
    for p in params:
        families[p["name"].split(".lora_")[0].rsplit(".", 1)[-1]] += p["numel"]
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p["numel"] for p in params)
    assert all(families[n] > 0 for n in ("gate_proj", "up_proj", "down_proj"))
    result = {"created_ct": now(), "model_class": model.get_base_model().__class__.__name__,
              "selected_modules": selected, "exact_trainable_parameters": params,
              "parameter_count_by_module": dict(families), "trainable_parameters": trainable,
              "total_parameters_including_adapter": total, "estimated_fp32_adapter_bytes": trainable * 4,
              "supported_mlp_included": True, "deltanet_selection_changed": False,
              "kernel_info": trainer.KERNEL_INFO, "trainer_source_sha256": file_hash(trainer.__file__),
              "gpu_allocated": False}
    write_json(output_path(a.out), result)
    print(json.dumps({k: v for k, v in result.items() if k != "exact_trainable_parameters"}, indent=2))


def masks(a):
    from transformers import AutoTokenizer
    from scripts.direct_arm import build_prompt
    from scripts.opsd.common import digest, load_panel
    from scripts.opsd.hinted_dataset import trace_candidate
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    _, tasks, solutions = load_panel(a.panel)
    hints = read_json(a.hints)
    template = Path(a.template).read_text()
    rows = [json.loads(l) for l in Path(a.rows).read_text().splitlines() if l.strip()]
    if len(rows) != 2:
        raise ValueError("Print the actual two complete proof-row loss masks")
    result = {"created_ct": now(), "rows_file_sha256": file_hash(a.rows), "rows": [], "passed": True}
    for row in rows:
        t, j, attempt = row["task"], row["test_index"], row["attempt"]
        path = Path(a.direct) / "traces" / f"{t}_{j}_a{attempt}.json.gz"
        trace = json.loads(gzip.open(path, "rt").read())
        c, error = trace_candidate(trace, tasks[t], solutions[t][j], template, hints[t], file_hash(path))
        assert error is None and c["candidate_sha256"] == row["candidate_sha256"]
        expected = [{"role": "user", "content": build_prompt(template, tasks[t], j)}]
        p = tok.apply_chat_template(expected, tokenize=False, add_generation_prompt=True, reasoning_effort="xhigh")
        n = row["prompt_tokens"]
        assert tok.decode(row["input_ids"][:n], skip_special_tokens=False) == p
        assert tok.decode(row["input_ids"][n:], skip_special_tokens=False) == target_text(c)
        assert row["loss_mask"] == [0] * n + [1] * row["target_tokens"]
        assert digest(expected) == row["student_prompt_sha256"]
        value = {"task": t, "test_index": j, "attempt": attempt, "prompt_tokens": n,
                 "target_tokens": row["target_tokens"], "loss_mask": row["loss_mask"],
                 "mask_rle": [[0, n], [1, row["target_tokens"]]],
                 "boundary_tokens": [{"position": i, "token": tok.decode([row["input_ids"][i]]), "mask": row["loss_mask"][i]}
                                     for i in range(max(0, n - 6), min(len(row["input_ids"]), n + 6))],
                 "prompt_has_hint": False, "complete_reasoning_preserved": True,
                 "target_tail": tok.decode(row["input_ids"][-12:]),
                 "opening_think_is_generation_prefix_masked": True}
        result["rows"].append(value)
        print(json.dumps(value))  # Deliberately print the actual mask, not merely a masking option.
    write_json(output_path(a.out), result)


def live_masks(a):
    """Audit two real, host-correct completed rows while generation continues."""
    from transformers import AutoTokenizer
    from scripts.opsd.common import load_panel
    from scripts.opsd.hinted_dataset import trace_candidate
    from scripts.opsd.dataset import full_row
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    manifest, tasks, solutions = load_panel(a.panel)
    hints = read_json(a.hints)
    template = Path(a.template).read_text()
    rows, seen = [], set()
    for path in sorted((Path(a.direct) / "traces").glob("*_a*.json.gz")):
        trace = json.loads(gzip.open(path, "rt").read())
        t, j = trace["task"], trace["test_index"]
        if t not in manifest["roles"]["train"] or t in seen:
            continue
        c, error = trace_candidate(trace, tasks[t], solutions[t][j], template, hints[t], file_hash(path))
        if error:
            continue
        row = full_row(c, tok, 49152)
        if row is None:
            continue
        row.update({k: c[k] for k in ("attempt", "source_sha256", "hint_sha256", "completion_tokens")})
        rows.append(row); seen.add(t)
        if len(rows) == 2:
            break
    if len(rows) != 2:
        raise ValueError("Fewer than two complete host-correct train rows so far")
    path = output_path(a.out).with_name("live_mask_rows.jsonl")
    if path.exists():
        raise ValueError("Refusing to overwrite the audit row snapshot")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    a.rows = str(path)
    masks(a)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("diagnosis")
    for key in ("tokenizer", "inputs", "c1b", "out"):
        p.add_argument("--" + key, required=True)
    p = sub.add_parser("modules")
    for key in ("tokenizer", "out"):
        p.add_argument("--" + key, required=True)
    for name in ("masks", "live-masks"):
        p = sub.add_parser(name)
        for key in ("tokenizer", "panel", "hints", "template", "direct", "out"):
            p.add_argument("--" + key, required=True)
        if name == "masks":
            p.add_argument("--rows", required=True)
    a = ap.parse_args()
    {"diagnosis": diagnosis, "modules": modules, "masks": masks, "live-masks": live_masks}[a.command](a)


if __name__ == "__main__":
    main()
