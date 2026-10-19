#!/usr/bin/env python3
"""Generate one held-out training grid per ARC task and score host-side.

All model calls finish and are durably recorded before the label file is read.
The model receives visible training pairs and exactly one held-out training
input, represented as the task's sole test input.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.request


PROMPT = (
    "Infer the single transformation from the ARC training pairs and apply it "
    "to the test input. Return only the predicted output grid as a JSON array "
    "of integer rows, with no prose or markdown. TASK_JSON="
)
FENCE = re.compile(r"^```(?:json)?\s*\n(.*?)\n```\s*$", re.DOTALL | re.IGNORECASE)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def parse_grid(content: str) -> tuple[list[list[int]] | None, str]:
    text = content.strip()
    match = FENCE.fullmatch(text)
    if match:
        text = match.group(1).strip()
        mode = "outer_json_fence"
    else:
        mode = "raw_json"
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None, "parse_error"
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(row, list) and row for row in value)
        or len({len(row) for row in value}) != 1
    ):
        return None, "invalid_grid"
    cells = [cell for row in value for cell in row]
    if not all(
        (isinstance(cell, int) and 0 <= cell <= 9)
        or (isinstance(cell, str) and len(cell) == 1 and cell.isdigit())
        for cell in cells
    ):
        return None, "invalid_grid"
    if any(isinstance(cell, str) for cell in cells):
        value = [[int(cell) for cell in row] for row in value]
        mode += "_numeric_strings"
    return value, mode


def request(base_url: str, model: str, prompt: str, seed: int, max_tokens: int) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "seed": seed,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    started = time.time()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as response:
        result = json.loads(response.read())
    choice = result["choices"][0]
    content = str((choice.get("message") or {}).get("content") or "").strip()
    return {
        "completion": content,
        "completion_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "finish_reason": choice.get("finish_reason"),
        "usage": result.get("usage") or {},
        "request_seconds": time.time() - started,
    }


def score(prediction: list[list[int]] | None, target: list[list[int]]) -> dict[str, Any]:
    shape = (
        prediction is not None
        and len(prediction) == len(target)
        and all(len(a) == len(b) for a, b in zip(prediction, target, strict=True))
    )
    total = sum(len(row) for row in target)
    matched = 0
    if shape:
        matched = sum(
            a == b
            for predicted_row, target_row in zip(prediction, target, strict=True)
            for a, b in zip(predicted_row, target_row, strict=True)
        )
    return {
        "exact": bool(shape and prediction == target),
        "shape_match": bool(shape),
        "matched_pixels": matched,
        "total_pixels": total,
        "pixel_accuracy": matched / total,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=15)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20260923)
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    challenges = json.loads(args.challenges.read_text())
    task_ids = sorted(challenges)
    prompts = {
        task_id: PROMPT + json.dumps(challenges[task_id], separators=(",", ":"))
        for task_id in task_ids
    }
    atomic_json(
        output / "generation_plan.json",
        {
            "schema": "arc2-loo-direct-grid-v1",
            "status": "generation_started",
            "challenge_sha256": sha256_file(args.challenges),
            "solution_path_not_opened": True,
            "task_ids": task_ids,
            "concurrency": args.concurrency,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "started_unix": time.time(),
        },
    )
    started = time.time()

    def run_one(item: tuple[int, str]) -> dict[str, Any]:
        index, task_id = item
        row = request(
            args.base_url,
            args.model,
            prompts[task_id],
            args.seed + index,
            args.max_tokens,
        )
        row.update(task_id=task_id, seed=args.seed + index)
        return row

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        rows = list(pool.map(run_one, enumerate(task_ids)))
    generation_seconds = time.time() - started
    with (output / "generation_attempts.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    (output / "GENERATION_COMPLETE").write_text(
        json.dumps(
            {
                "wall_seconds": generation_seconds,
                "attempts": len(rows),
                "solutions_opened_during_generation": False,
            },
            sort_keys=True,
        )
        + "\n"
    )

    solutions = json.loads(args.solutions.read_text())
    scored = []
    for row in rows:
        prediction, parse_mode = parse_grid(row["completion"])
        target_list = solutions[row["task_id"]]
        if len(target_list) != 1:
            raise RuntimeError("LOO panel must contain exactly one target per task")
        scored.append(
            {
                **row,
                "parse_mode": parse_mode,
                "prediction": prediction,
                "score": score(prediction, target_list[0]),
            }
        )
    with (output / "scored_attempts.jsonl").open("w") as handle:
        for row in scored:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    summary = {
        "schema": "arc2-loo-direct-grid-v1",
        "status": "COMPLETE",
        "task_count": len(scored),
        "challenge_sha256": sha256_file(args.challenges),
        "solution_sha256": sha256_file(args.solutions),
        "generation_seconds": generation_seconds,
        "completion_tokens": sum(int(row["usage"].get("completion_tokens") or 0) for row in rows),
        "parsed_grids": sum(row["prediction"] is not None for row in scored),
        "shape_matches": sum(row["score"]["shape_match"] for row in scored),
        "exact": sum(row["score"]["exact"] for row in scored),
        "mean_pixel_accuracy": sum(row["score"]["pixel_accuracy"] for row in scored) / len(scored),
        "label_safety": {
            "generation_input": "visible_training_pairs_plus_one_heldout_training_input",
            "solutions_opened_after_generation_complete": True,
            "heldout_output_sent_to_model": False,
        },
    }
    atomic_json(output / "summary.json", summary)
    (output / "COMPLETE").write_text(json.dumps({"status": "COMPLETE"}) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
