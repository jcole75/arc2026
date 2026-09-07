#!/usr/bin/env python3
"""Challenges-only CodeT5-large grouped TTT + AIRV generator.

TTT uses AIRV-augmented leave-one-out training pairs only. Inference uses AIRV
views, inverse-decodes, and votes. Test rows may contain only an input grid.
lm_head is never tied to the shared embedding table.
"""

from __future__ import annotations

from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch.optim import AdamW
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.modules.augmentation_framework import (  # noqa: E402
    apply_decoder_description_flexible,
    get_n_augs_flexible,
)
from src.modules.grid_utils import (  # noqa: E402
    grid_to_string,
    is_grid,
    makeprompt,
    output_prefix,
    output_to_grid,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ttt-items", type=int, default=42000)
    parser.add_argument("--airv-items", type=int, default=20000)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-input-length", type=int, default=2100)
    parser.add_argument("--max-target-length", type=int, default=550)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    return parser


def challenges_only(task: dict[str, Any], task_id: str) -> dict[str, Any]:
    train = []
    for row in task.get("train") or []:
        if not is_grid(row.get("input")) or not is_grid(row.get("output")):
            raise ValueError(f"invalid train pair in {task_id}")
        train.append({"input": row["input"], "output": row["output"]})
    tests = []
    for index, row in enumerate(task.get("test") or []):
        if set(row) != {"input"}:
            raise ValueError(f"test output key present: {task_id}/{index}")
        if not is_grid(row.get("input")):
            raise ValueError(f"invalid test input in {task_id}/{index}")
        tests.append({"input": row["input"]})
    if not train or not tests:
        raise ValueError(f"empty train or test in {task_id}")
    return {"train": train, "test": tests}


def ttt_rows_from_aug(aug_task: dict[str, Any]) -> list[dict[str, str]]:
    train = [
        example
        for example in aug_task.get("train") or []
        if is_grid(example.get("input")) and is_grid(example.get("output"))
    ]
    rows = []
    for held in range(len(train)):
        support = [pair for index, pair in enumerate(train) if index != held] or train[:1]
        prompt = makeprompt(
            {"train": support, "test": [{"input": train[held]["input"]}]},
            style="legacy",
        ).rstrip() + " "
        target = " " + output_prefix(train[held]["output"]) + grid_to_string(train[held]["output"]) + "."
        rows.append({"prompt": prompt, "target": target})
    return rows


def build_ttt_items(tasks: dict[str, dict[str, Any]], n_items: int) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    task_ids = list(tasks)
    pool = list(tasks.values())
    while len(items) < n_items:
        progressed = False
        for task_id in task_ids:
            augs, _, _ = get_n_augs_flexible(tasks[task_id], 1, "ttt", pool)
            if not augs:
                continue
            rows = ttt_rows_from_aug(augs[0])
            if not rows:
                continue
            progressed = True
            for row in rows:
                items.append(row)
                if len(items) >= n_items:
                    return items
        if not progressed:
            raise RuntimeError("AIRV TTT augmentation produced no items")
    return items


def encode_rows(tokenizer, rows: list[dict[str, str]], *, max_input: int, max_target: int) -> list[dict[str, Any]]:
    encoded = []
    for row in rows:
        model_inputs = tokenizer(row["prompt"], max_length=max_input, truncation=True, padding=False)
        labels = tokenizer(text_target=row["target"], max_length=max_target, truncation=True, padding=False)
        item = {key: value for key, value in model_inputs.items() if key != "token_type_ids"}
        item["labels"] = labels["input_ids"]
        encoded.append(item)
    return encoded


def load_codet5_untied(model_path: Path, device: torch.device):
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    config.tie_word_embeddings = False
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, local_files_only=True)
    except TypeError:
        from transformers import PreTrainedTokenizerFast

        tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path, local_files_only=True)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path,
        config=config,
        torch_dtype=dtype,
        local_files_only=True,
    )
    shared = getattr(model, "shared", None)
    lm_head = getattr(model, "lm_head", None)
    if shared is not None and lm_head is not None and shared.weight.data_ptr() == lm_head.weight.data_ptr():
        lm_head.weight = torch.nn.Parameter(shared.weight.detach().clone())
    if shared is not None:
        for emb in (
            getattr(getattr(model, "encoder", None), "embed_tokens", None),
            getattr(getattr(model, "decoder", None), "embed_tokens", None),
        ):
            if emb is not None and emb.weight.data_ptr() != shared.weight.data_ptr():
                emb.weight = shared.weight
    model.config.tie_word_embeddings = False
    model.to(device)
    return tokenizer, model


def generate_grid(model, tokenizer, prompt: str, *, max_input: int, max_target: int, device) -> list[list[int]] | None:
    tokenized = tokenizer(prompt, return_tensors="pt", max_length=max_input, truncation=True)
    tokenized.pop("token_type_ids", None)
    tokenized = {key: value.to(device) for key, value in tokenized.items()}
    with torch.inference_mode():
        output_ids = model.generate(**tokenized, max_new_tokens=max_target, num_beams=1, do_sample=False)
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    grid = output_to_grid(text)
    return grid if is_grid(grid) else None


def vote_grids(grids: list[list[list[int]]]) -> tuple[list[list[int]], list[list[int]]]:
    counts: Counter[tuple[tuple[int, ...], ...]] = Counter()
    for grid in grids:
        counts[tuple(tuple(int(cell) for cell in row) for row in grid)] += 1
    ranked = [ [list(row) for row in key] for key, _ in counts.most_common() ]
    first = ranked[0] if ranked else [[0]]
    second = ranked[1] if len(ranked) > 1 else first
    return first, second


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if "solutions" in {action.dest for action in parser._actions}:
        raise SystemExit("this generator does not accept a solutions argument")

    plan = load(args.plan)
    challenges = load(args.challenges)
    task_ids = [str(value) for value in plan["panel"]["task_ids"]]
    expected_queries = int(plan["panel"]["query_count"])
    ttt_items = int(plan.get("model", {}).get("ttt_items") or args.ttt_items)
    airv_items = int(plan.get("model", {}).get("airv_items") or args.airv_items)
    grad_accum = int(plan.get("model", {}).get("grad_accum") or args.grad_accum)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = {task_id: challenges_only(challenges[task_id], task_id) for task_id in task_ids}
    query_count = sum(len(task["test"]) for task in tasks.values())
    if query_count != expected_queries:
        raise SystemExit(f"query-count mismatch: {query_count} != {expected_queries}")

    protocol = {
        "protocol": plan.get("protocol"),
        "query_labels_used_for_training": False,
        "solution_file_argument_supported": False,
        "test_outputs_used_for_generation": False,
        "ttt_uses_airv": True,
        "inference_uses_airv": True,
        "tie_word_embeddings": False,
        "task_ids": task_ids,
        "ttt_items": ttt_items,
        "airv_items": airv_items,
        "grad_accum": grad_accum,
        "plan_sha256": sha256(args.plan),
        "challenges_sha256": sha256(args.challenges),
        "model_path": str(args.model),
    }
    atomic_json(output_dir / "protocol.json", protocol)

    print(f"building {ttt_items} AIRV TTT items across {len(task_ids)} tasks", flush=True)
    raw_ttt = build_ttt_items(tasks, ttt_items)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_codet5_untied(args.model, device)
    if getattr(model.config, "tie_word_embeddings", True) is not False:
        raise SystemExit("tie_word_embeddings must be false before TTT")
    if model.lm_head.weight.data_ptr() == model.shared.weight.data_ptr():
        raise SystemExit("lm_head is still tied to shared embeddings")
    encodings = encode_rows(
        tokenizer, raw_ttt, max_input=args.max_input_length, max_target=args.max_target_length
    )
    model.train()
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.03)
    started = time.time()
    optimizer.zero_grad(set_to_none=True)
    for step, row in enumerate(encodings, start=1):
        batch = {key: torch.tensor([value], device=device) for key, value in row.items()}
        loss = model(**batch).loss / grad_accum
        loss.backward()
        if step % grad_accum == 0 or step == len(encodings):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if step % 1000 == 0:
            print(f"ttt_step={step}/{len(encodings)} loss={float(loss.detach()) * grad_accum:.4f}", flush=True)
    model.eval()
    optimizer_updates = (len(encodings) + grad_accum - 1) // grad_accum
    print(f"finished TTT items={len(encodings)} optimizer_updates={optimizer_updates}", flush=True)

    per_task_airv = max(1, airv_items // max(1, query_count))
    submission: dict[str, list[dict[str, Any]]] = {}
    per_query: dict[str, Any] = {}
    for task_id, task in tasks.items():
        guesses = []
        for test_index, test_row in enumerate(task["test"]):
            source = {"train": task["train"], "test": [test_row]}
            augs, decoders, _ = get_n_augs_flexible(source, per_task_airv, "inference", list(tasks.values()))
            recovered: list[list[list[int]]] = []
            for aug, decoder in zip(augs, decoders):
                prompt = makeprompt(aug, style="legacy").rstrip() + " "
                pred = generate_grid(
                    model,
                    tokenizer,
                    prompt,
                    max_input=args.max_input_length,
                    max_target=args.max_target_length,
                    device=device,
                )
                if pred is None:
                    continue
                try:
                    recovered.append(apply_decoder_description_flexible(pred, decoder))
                except Exception:
                    continue
            attempt_1, attempt_2 = vote_grids(recovered)
            guesses.append({"attempt_1": attempt_1, "attempt_2": attempt_2})
            per_query[f"{task_id}_{test_index}"] = {
                "airv_views": len(augs),
                "parsed_views": len(recovered),
            }
        submission[task_id] = guesses
        atomic_json(output_dir / "submission.json", submission)

    atomic_json(output_dir / "run.json", {
        "status": "complete",
        "query_labels_used_for_training": False,
        "ttt_uses_airv": True,
        "inference_uses_airv": True,
        "tie_word_embeddings": False,
        "lm_head_tied_to_shared": False,
        "task_ids": task_ids,
        "query_count": query_count,
        "ttt_items": len(encodings),
        "optimizer_updates": optimizer_updates,
        "airv_views_per_query": per_task_airv,
        "per_query": per_query,
        "wall_seconds": time.time() - started,
    })
    (output_dir / "COMPLETE").write_text(f"{time.time()}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
