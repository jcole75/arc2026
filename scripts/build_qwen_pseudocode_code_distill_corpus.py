#!/usr/bin/env python3
"""Build exact-only pseudocode/code SFT rows from 27B ARC teacher records."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any

try:
    from build_verified_opencode_teacher_corpus import (
        atomic_json,
        canonicalize_and_audit,
        compare_outputs,
        execute_canonical_solver,
        sha256,
        text_sha256,
    )
except ModuleNotFoundError:  # imported as scripts.* by tests
    from scripts.build_verified_opencode_teacher_corpus import (
        atomic_json,
        canonicalize_and_audit,
        compare_outputs,
        execute_canonical_solver,
        sha256,
        text_sha256,
    )


SCHEMA = "qwen-pseudocode-code-distill-corpus-v1"
QUERY_MARKERS = (
    "applying this to the query",
    "applying the transformation to the query",
    "applied to the query",
    "query output:",
    "test output:",
)
QUERY_APPLICATION_RE = re.compile(
    r"(?im)^[^\n]*(?:"
    r"\bquery(?:\s+\d+)?(?:\s+input)?\b[^\n]*\b(?:outputs?|result|produces?)\b"
    r"|\b(?:apply|applied|applying)\b[^\n]*\bquery\b"
    r")[^\n]*$"
)
TRAILING_GRID_FENCE_RE = re.compile(
    r"(?ms)\n```(?:text)?\s*\n(?:[0-9]{3,}\s*\n){2,}[0-9]{3,}\s*\n```\s*$"
)


def trim_pseudocode(text: str) -> str:
    """Remove direct query rendering while retaining the inferred rule."""
    value = text.strip()
    lowered = value.lower()
    stops = [lowered.find(marker) for marker in QUERY_MARKERS if marker in lowered]
    stops.extend(match.start() for match in QUERY_APPLICATION_RE.finditer(value))
    if stops:
        value = value[: min(stops)].rstrip()
    # Defense in depth for a bare compact-grid rendering with no explanatory
    # marker.  Keep numeric snippets in the rule, but remove a fenced matrix at
    # the very end when it has at least three rows.
    value = TRAILING_GRID_FENCE_RE.sub("", value).rstrip()
    value = re.sub(r"\n{3,}", "\n\n", value).strip()
    return value


def iter_attempts(payload: dict[str, Any]) -> list[dict[str, Any]]:
    metadata = payload.get("metadata") or {}
    attempts = metadata.get("outer_airv_attempts") or []
    if attempts:
        return [attempt for attempt in attempts if isinstance(attempt, dict)]
    return [
        {"attempt_index": index, "task_id": row.get("task_id"), "raw_records": [row]}
        for index, row in enumerate(payload.get("records") or [])
    ]


def stage_text(record: dict[str, Any], name: str, field: str = "content") -> str:
    for stage in record.get("stages") or []:
        if stage.get("name") == name and isinstance(stage.get(field), str):
            return stage[field]
    return ""


def prompt_for_task(task: dict[str, Any]) -> str:
    payload = {
        "train": [{"input": row["input"], "output": row["output"]} for row in task["train"]],
        "test": [{"input": row["input"]} for row in task["test"]],
    }
    return (
        "Infer the general ARC transformation. Respond with concise pseudocode followed by one "
        "complete deterministic Python function def transform(grid). The argument and return "
        "value are rectangular list[list[int]] grids whose cells are integer color IDs from 0 "
        "through 9. The same function must handle every query independently. Do not use task "
        "IDs, test indices, files, network access, or lookup tables over complete grids. Put the "
        "function in a Python code fence. Do not execute the function or render query outputs."
        "\nTASK_JSON="
        + json.dumps(payload, separators=(",", ":"), sort_keys=True)
    )


def assistant_target(pseudocode: str, source: str, reasoning: str = "") -> str:
    answer = f"PSEUDOCODE\n{pseudocode}\n\nPYTHON\n```python\n{source.rstrip()}\n```"
    if not reasoning:
        return answer
    clean_reasoning = reasoning.replace("<think>", "").replace("</think>", "").strip()
    return f"<think>\n{clean_reasoning}\n</think>\n\n{answer}"


def panel_ids(path: Path) -> set[str]:
    value = json.loads(path.read_text())
    keys = ("development_ids", "confirmation_ids", "dev_task_ids", "confirm_task_ids")
    return {str(task_id) for key in keys for task_id in value.get(key, [])}


def transform_grid(grid: list[list[int]], view: str) -> list[list[int]]:
    """Apply the same geometric view used by outer AIRV generation."""
    value = [list(row) for row in grid]
    if view == "identity":
        return value
    if view == "rot90":
        return [list(row) for row in zip(*value[::-1], strict=False)]
    if view == "rot180":
        return [row[::-1] for row in value[::-1]]
    if view == "rot270":
        return [list(row) for row in zip(*value, strict=False)][::-1]
    if view == "hmirror":
        return value[::-1]
    if view == "vmirror":
        return [row[::-1] for row in value]
    if view == "dmirror":
        return [list(row) for row in zip(*value, strict=False)]
    if view == "cmirror":
        return [
            list(row)
            for row in zip(*(row[::-1] for row in value[::-1]), strict=False)
        ]
    raise ValueError(f"unknown AIRV view: {view}")


def transform_task(task: dict[str, Any], view: str) -> dict[str, Any]:
    return {
        "train": [
            {
                "input": transform_grid(row["input"], view),
                "output": transform_grid(row["output"], view),
            }
            for row in task["train"]
        ],
        "test": [
            {"input": transform_grid(row["input"], view)}
            for row in task["test"]
        ],
    }


def main() -> int:  # noqa: PLR0912,PLR0915
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, action="append", required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--forbidden-panel", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    parser.add_argument("--max-per-task", type=int, default=2)
    parser.add_argument(
        "--include-reasoning", action="store_true",
        help="Train on the teacher's sanitized pseudocode-stage reasoning before its visible answer.",
    )
    parser.add_argument(
        "--prefer-later-records", action="store_true",
        help="Prefer exact candidates from later --records inputs using one global source-order rule.",
    )
    parser.add_argument(
        "--reasoning-from-pseudocode", action="store_true",
        help="Use the verified concise pseudocode as the hidden reasoning target instead of the long teacher trace.",
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite {args.output_dir}")
    if args.max_per_task < 1:
        raise SystemExit("--max-per-task must be positive")
    if args.include_reasoning and args.reasoning_from_pseudocode:
        raise SystemExit("choose either --include-reasoning or --reasoning-from-pseudocode")

    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    forbidden = panel_ids(args.forbidden_panel)
    if set(challenges) != set(solutions):
        raise SystemExit("challenge and solution IDs differ")
    if forbidden & (set(challenges) - set(solutions)):
        raise AssertionError("invalid forbidden set")

    counts: Counter[str] = Counter()
    candidates: dict[tuple[str, str, str], dict[str, Any]] = {}
    provenance = []
    rejections: list[dict[str, Any]] = []
    for record_index, record_path in enumerate(args.records):
        payload = json.loads(record_path.read_text())
        provenance.append({"path": str(record_path.resolve()), "sha256": sha256(record_path)})
        for attempt in iter_attempts(payload):
            counts["attempts"] += 1
            task_id = str(attempt.get("task_id") or "")
            rows = attempt.get("raw_records") or []
            record = rows[0] if rows and isinstance(rows[0], dict) else {}
            view = str(attempt.get("view") or record.get("airv_view") or "identity")
            reason = None
            if task_id not in challenges:
                reason = "outside_collection"
            elif task_id in forbidden:
                reason = "benchmark_overlap"
            elif attempt.get("training_verified") is not True or record.get("training_ok_final") is not True:
                reason = "training_not_verified"
            elif (record.get("audit") or {}).get("protocol_clean") is not True:
                reason = "protocol_not_clean"
            pseudocode = trim_pseudocode(stage_text(record, "pseudocode_prepass"))
            if reason is None and len(pseudocode) < 20:
                reason = "missing_pseudocode"
            reasoning = trim_pseudocode(stage_text(record, "pseudocode_prepass", "reasoning"))
            if args.reasoning_from_pseudocode:
                reasoning = pseudocode
            if reason is None and (args.include_reasoning or args.reasoning_from_pseudocode) and len(reasoning) < 20:
                reason = "missing_reasoning"
            source = str(record.get("solver_source_final") or "")
            canonical = None
            static_reasons: list[str] = []
            if reason is None:
                try:
                    view_solutions = [
                        transform_grid(output, view) for output in solutions[task_id]
                    ]
                    prompt_task = transform_task(challenges[task_id], view)
                except ValueError:
                    reason = "unknown_airv_view"
            if reason is None:
                canonical, static_reasons = canonicalize_and_audit(
                    source, task_id=task_id, public_test_outputs=view_solutions
                )
                if canonical is None:
                    reason = "static_audit"
            if reason is not None:
                counts[f"rejected:{reason}"] += 1
                rejections.append({
                    "task_id": task_id,
                    "attempt_index": attempt.get("attempt_index"),
                    "reason": reason,
                    "details": static_reasons,
                })
                continue
            assert canonical is not None
            key = (task_id, view, text_sha256(canonical))
            candidate = {
                "task_id": task_id,
                "airv_view": view,
                "prompt_task": prompt_task,
                "pseudocode": pseudocode,
                "reasoning": reasoning,
                "source": canonical,
                "source_sha256": key[2],
                "attempt_index": attempt.get("attempt_index"),
                "record_index": record_index,
                "record_sha256": provenance[-1]["sha256"],
            }
            if key not in candidates or (args.prefer_later_records and record_index > candidates[key]["record_index"]):
                candidates[key] = candidate

    verified: list[dict[str, Any]] = []
    for candidate in candidates.values():
        task_id = candidate["task_id"]
        task = candidate["prompt_task"]
        train_outputs = [row["output"] for row in task["train"]]
        query_outputs = [
            transform_grid(output, candidate["airv_view"])
            for output in solutions[task_id]
        ]
        inputs = [row["input"] for row in task["train"]] + [row["input"] for row in task["test"]]
        execution = execute_canonical_solver(
            candidate["source"], inputs=inputs, timeout_seconds=args.timeout_seconds
        )
        comparison = compare_outputs(execution.get("outputs"), train_outputs, query_outputs)
        candidate["verification"] = {
            "sandboxed": True,
            "query_outputs_present_in_sandbox": False,
            "execution_ok": execution.get("ok") is True,
            **comparison,
        }
        if execution.get("ok") is True and comparison["all_exact"]:
            verified.append(candidate)
            counts["verified_exact_candidates"] += 1
        else:
            counts["rejected:host_exact_verification"] += 1
            rejections.append({
                "task_id": task_id,
                "attempt_index": candidate["attempt_index"],
                "reason": "host_exact_verification",
                "comparison": comparison,
            })

    reasoning_target = args.include_reasoning or args.reasoning_from_pseudocode
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in verified:
        by_task[row["task_id"]].append(row)
    selected = []
    for task_id, rows in sorted(by_task.items()):
        if args.prefer_later_records:
            ranking = lambda row: (-row["record_index"], len(assistant_target(row["pseudocode"], row["source"], row["reasoning"] if reasoning_target else "")), row["source_sha256"])
        else:
            ranking = lambda row: (len(row["source"]), row["source_sha256"])
        selected.extend(sorted(rows, key=ranking)[: args.max_per_task])

    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "sft.jsonl").open("w") as handle:
        for row in selected:
            value = {
                "schema": "qwen-reasoning-pseudocode-code-distill-corpus-v2" if reasoning_target else SCHEMA,
                "task_id": row["task_id"],
                "messages": [
                    {"role": "user", "content": prompt_for_task(challenges[row["task_id"]])},
                    {"role": "assistant", "content": assistant_target(row["pseudocode"], row["source"], row["reasoning"] if reasoning_target else "")},
                ],
                "airv_view": row["airv_view"],
                "solver_sha256": row["source_sha256"],
                "verification": row["verification"],
            }
            # Replace the original task with its frozen AIRV view. Keeping the
            # source and pseudocode in the coordinate system in which they were
            # generated avoids teaching contradictory directional rules.
            value["messages"][0]["content"] = prompt_for_task(row["prompt_task"])
            handle.write(json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n")
    with (args.output_dir / "accepted.jsonl").open("w") as handle:
        for row in selected:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    with (args.output_dir / "rejections.jsonl").open("w") as handle:
        for row in rejections:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    receipt = {
        "schema": SCHEMA,
        "status": "complete",
        "inputs": {
            "records": provenance,
            "challenges_sha256": sha256(args.challenges),
            "solutions_sha256": sha256(args.solutions),
            "forbidden_panel_sha256": sha256(args.forbidden_panel),
        },
        "policy": {
            "benchmark_overlap_allowed": False,
            "query_outputs_visible_to_teacher": False,
            "host_reexecution_required": True,
            "all_demonstrations_and_queries_exact": True,
            "max_per_task": args.max_per_task,
            "include_sanitized_teacher_reasoning": args.include_reasoning,
            "reasoning_from_verified_pseudocode": args.reasoning_from_pseudocode,
            "prefer_later_records": args.prefer_later_records,
            "candidate_quality_order": "later record source, then shortest full target" if args.prefer_later_records else "shortest canonical source",
        },
        "counts": dict(sorted(counts.items())),
        "selected_rows": len(selected),
        "selected_tasks": len(by_task),
        "selected_task_ids": sorted(by_task),
    }
    atomic_json(args.output_dir / "receipt.json", receipt)
    manifest = []
    for path in sorted(args.output_dir.iterdir()):
        if path.name != "SHA256SUMS":
            manifest.append(f"{sha256(path)}  {path.name}")
    (args.output_dir / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
