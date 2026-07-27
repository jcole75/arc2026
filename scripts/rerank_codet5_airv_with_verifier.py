#!/usr/bin/env python3
"""Apply a frozen support-trained correctness head to saved AIRV candidates."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
from typing import Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_codet5_postttt_rl import (
    CorrectnessHead,
    _encode_targets,
    _target_text,
    _token_log_probs,
)
from src.modules.grid_utils import is_grid, makeprompt


def parse_run(value: str) -> tuple[str, Path]:
    label, separator, path = value.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError("runs must use LABEL=/path/to/run.json")
    return label, Path(path)


def load_pool(path: Path) -> dict[str, dict[str, Any]]:
    with path.open() as handle:
        payload = json.load(handle)
    metadata = payload["scoring_results"]["vote_metadata"]
    pool = {
        task_key: {
            "counts": {str(key): int(value) for key, value in row["vote_counts"].items()},
            "total": int(row["total_predictions"]),
        }
        for task_key, row in metadata.items()
    }
    del payload, metadata
    gc.collect()
    return pool


def task_prompt(challenges: dict, task_key: str) -> str:
    base, _, index_text = task_key.rpartition("_")
    index = int(index_text)
    task = challenges[base]
    prompt_task = {"train": task["train"], "test": [task["test"][index]]}
    return makeprompt(prompt_task, style="legacy").rstrip() + " "


@torch.no_grad()
def likelihood_features(
    model,
    tokenizer,
    prompt: str,
    candidate_keys: list[str],
    device: torch.device,
    batch_size: int,
) -> dict[str, tuple[float, float, float, int, int]]:
    result = {}
    for start in range(0, len(candidate_keys), batch_size):
        keys = candidate_keys[start : start + batch_size]
        grids = [json.loads(key) for key in keys]
        prompts = tokenizer(
            [prompt] * len(keys),
            padding=True,
            truncation=True,
            max_length=3200,
            return_tensors="pt",
        ).to(device)
        targets = [_target_text(grid) for grid in grids]
        labels = _encode_targets(tokenizer, targets, device)["labels"]
        outputs = model(**prompts, labels=labels, use_cache=False)
        token_log_probs, lengths = _token_log_probs(outputs.logits, labels)
        means = token_log_probs.sum(-1) / lengths
        minimums = token_log_probs.masked_fill(labels.eq(-100), float("inf")).min(-1).values
        for key, grid, mean, minimum, length in zip(
            keys, grids, means.tolist(), minimums.tolist(), lengths.tolist(), strict=True
        ):
            height = len(grid) if is_grid(grid) else 0
            width = len(grid[0]) if is_grid(grid) else 0
            result[key] = (float(mean), float(minimum), min(int(length), 800) / 800.0, height, width)
    return result


def head_logits(
    head: CorrectnessHead,
    base_features: dict[str, tuple[float, float, float, int, int]],
    counts: dict[str, int],
    total: int,
    device: torch.device,
) -> dict[str, float]:
    keys = list(counts)
    rows = []
    for key in keys:
        mean, minimum, length, height, width = base_features[key]
        rows.append(
            [mean, minimum, length, 1.0, height / 30.0, width / 30.0, counts[key] / max(total, 1)]
        )
    with torch.no_grad():
        logits = head(torch.tensor(rows, dtype=torch.float32, device=device)).cpu().tolist()
    return dict(zip(keys, (float(value) for value in logits), strict=True))


def order_candidates(counts: dict[str, int], logits: dict[str, float], method: str) -> list[str]:
    first_seen = {key: index for index, key in enumerate(counts)}

    def score(key: str) -> tuple[float, ...]:
        vote = counts[key]
        if method == "vote":
            return (float(vote), -float(first_seen[key]))
        if method == "verifier":
            return (logits[key], float(vote), -float(first_seen[key]))
        if method.startswith("blend_"):
            weight = float(method.split("_", 1)[1])
            vote_term = math.log(max(vote, 1))
            return (logits[key] + weight * vote_term, float(vote), -float(first_seen[key]))
        raise ValueError(method)

    return sorted(counts, key=score, reverse=True)


def score_orders(orders: dict[str, list[str]], solutions: dict) -> dict[str, Any]:
    top1 = top2 = oracle = 0
    ranks = []
    for task_id, answers in solutions.items():
        for index, correct in enumerate(answers):
            order = orders[f"{task_id}_{index}"]
            key = str(correct)
            top1 += int(key in order[:1])
            top2 += int(key in order[:2])
            oracle += int(key in order)
            if key in order:
                ranks.append(order.index(key) + 1)
    return {
        "top1": top1,
        "top2": top2,
        "oracle": oracle,
        "mean_correct_rank": sum(ranks) / len(ranks) if ranks else None,
    }


def score_control_first_verifier_second(
    control_orders: dict[str, list[str]],
    verifier_orders: dict[str, list[str]],
    solutions: dict,
) -> dict[str, int]:
    top1 = top2 = 0
    for task_id, answers in solutions.items():
        for index, correct in enumerate(answers):
            task_key = f"{task_id}_{index}"
            first = control_orders[task_key][0]
            second = next((key for key in verifier_orders[task_key] if key != first), first)
            correct_key = str(correct)
            top1 += int(first == correct_key)
            top2 += int(correct_key in (first, second))
    return {"top1": top1, "top2": top2}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--head-path", required=True, type=Path)
    parser.add_argument("--run", required=True, action="append", type=parse_run)
    parser.add_argument("--challenges", required=True, type=Path)
    parser.add_argument("--solutions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    pools = {label: load_pool(path) for label, path in args.run}
    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    saved = torch.load(args.head_path, map_location=device, weights_only=True)
    head = CorrectnessHead(int(saved["feature_count"])).to(device)
    head.load_state_dict(saved["state_dict"])
    head.eval()

    labels = tuple(pools)
    per_task_features = {}
    for task_index, task_key in enumerate(next(iter(pools.values()))):
        union_keys = list(
            dict.fromkeys(key for label in labels for key in pools[label][task_key]["counts"])
        )
        per_task_features[task_key] = likelihood_features(
            model,
            tokenizer,
            task_prompt(challenges, task_key),
            union_keys,
            device,
            args.batch_size,
        )
        if (task_index + 1) % 5 == 0:
            print(f"scored {task_index + 1}/100 tasks", flush=True)

    methods = ("vote", "verifier", "blend_0.25", "blend_0.5", "blend_1.0")
    results = []
    orders_by_name = {}
    for subset in [(label,) for label in labels] + [labels]:
        name = "+".join(subset)
        for method in methods:
            orders = {}
            for task_key, base_features in per_task_features.items():
                counts = {}
                total = 0
                for label in subset:
                    total += pools[label][task_key]["total"]
                    for key, value in pools[label][task_key]["counts"].items():
                        counts[key] = counts.get(key, 0) + value
                logits = head_logits(head, base_features, counts, total, device)
                orders[task_key] = order_candidates(counts, logits, method)
            row = {"pool": name, "method": method, **score_orders(orders, solutions)}
            results.append(row)
            orders_by_name[(name, method)] = orders
            print(json.dumps(row, sort_keys=True), flush=True)

    control_vote = orders_by_name.get(("control", "vote"))
    slot_results = []
    if control_vote:
        for (name, method), orders in orders_by_name.items():
            if method == "vote" and name == "control":
                continue
            row = {
                "first": "control_vote_rank1",
                "second": f"{name}_{method}_best_distinct",
                **score_control_first_verifier_second(control_vote, orders, solutions),
            }
            slot_results.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"results": results, "slot_results": slot_results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
