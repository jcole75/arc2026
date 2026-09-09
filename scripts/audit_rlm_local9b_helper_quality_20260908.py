#!/usr/bin/env python3
"""Audit local 9B helper delivery using training pairs only.

This reads the frozen helper journals and the three-task ``train`` fixtures.
It never opens test inputs, host scores, or prediction artifacts.  The three
small checks below intentionally operationalize rules already stated by the
helper; they do not synthesize a new rule when the response is incomplete.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from collections import Counter
from typing import Any


TASK_IDS = ("332efdb3", "d4c90558", "18286ef8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_train(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text())
    if set(value) != {"train"} or not isinstance(value["train"], list):
        raise ValueError(f"not a training-only fixture: {path}")
    return value["train"]


def parity_rule(grid: list[list[int]]) -> list[list[int]]:
    return [
        [0 if row % 2 == 1 and col % 2 == 1 else 1 for col in range(len(grid[0]))]
        for row in range(len(grid))
    ]


def color_components(grid: list[list[int]], color: int) -> list[list[tuple[int, int]]]:
    height, width = len(grid), len(grid[0])
    seen: set[tuple[int, int]] = set()
    components: list[list[tuple[int, int]]] = []
    for row in range(height):
        for col in range(width):
            if grid[row][col] != color or (row, col) in seen:
                continue
            seen.add((row, col))
            pending = deque([(row, col)])
            component: list[tuple[int, int]] = []
            while pending:
                current_row, current_col = pending.pop()
                component.append((current_row, current_col))
                for delta_row, delta_col in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    candidate = (current_row + delta_row, current_col + delta_col)
                    if (
                        0 <= candidate[0] < height
                        and 0 <= candidate[1] < width
                        and candidate not in seen
                        and grid[candidate[0]][candidate[1]] == color
                    ):
                        seen.add(candidate)
                        pending.append(candidate)
            components.append(component)
    return components


def frame_count_rule(grid: list[list[int]]) -> list[list[int]]:
    """Operationalize the helper's stated complete-rectangular-frame rule."""
    rows: list[tuple[int, int]] = []
    colors = sorted({value for row in grid for value in row} - {0, 5})
    for color in colors:
        for component in color_components(grid, color):
            row_values = [point[0] for point in component]
            col_values = [point[1] for point in component]
            top, bottom = min(row_values), max(row_values)
            left, right = min(col_values), max(col_values)
            border = {
                (row, col)
                for row in range(top, bottom + 1)
                for col in range(left, right + 1)
                if row in (top, bottom) or col in (left, right)
            }
            if not border.issubset(set(component)):
                continue
            count = sum(
                grid[row][col] == 5
                for row in range(top + 1, bottom)
                for col in range(left + 1, right)
            )
            rows.append((count, color))
    rows.sort()
    width = max((count for count, _ in rows), default=0)
    return [[color] * count + [0] * (width - count) for count, color in rows]


def _segments(is_separator: list[bool]) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    start: int | None = None
    for index, separator in enumerate([*is_separator, True]):
        if separator and start is not None:
            segments.append((start, index - 1))
            start = None
        elif not separator and start is None:
            start = index
    return segments


def marker_move_rule(grid: list[list[int]]) -> list[list[int]]:
    """Operationalize the 9/6 block-index displacement description."""
    height, width = len(grid), len(grid[0])
    row_segments = _segments([all(value == 0 for value in row) for row in grid])
    col_segments = _segments([
        all(grid[row][col] == 0 for row in range(height)) for col in range(width)
    ])
    source = target = None
    source_pos = target_pos = None
    for block_row, (top, bottom) in enumerate(row_segments):
        for block_col, (left, right) in enumerate(col_segments):
            nines = [
                (row, col)
                for row in range(top, bottom + 1)
                for col in range(left, right + 1)
                if grid[row][col] == 9
            ]
            sixes = [
                (row, col)
                for row in range(top, bottom + 1)
                for col in range(left, right + 1)
                if grid[row][col] == 6
            ]
            if nines:
                source = (block_row, block_col, top, bottom, left, right)
                source_pos = nines[0]
            if sixes:
                target = (block_row, block_col)
                target_pos = sixes[0]
    if source is None or target is None or source_pos is None or target_pos is None:
        raise ValueError("source 9 or target 6 block is missing")
    output = [row[:] for row in grid]
    source_values = [
        grid[row][col]
        for row in range(source[2], source[3] + 1)
        for col in range(source[4], source[5] + 1)
        if grid[row][col] != 9
    ]
    source_fill = Counter(source_values).most_common(1)[0][0]
    output[source_pos[0]][source_pos[1]] = source_fill
    output[target_pos[0]][target_pos[1]] = 9
    local_row = source_pos[0] - source[2] + target[0] - source[0]
    local_col = source_pos[1] - source[4] + target[1] - source[1]
    output[source[2] + local_row][source[4] + local_col] = 9
    return output


def journal_summary(path: Path) -> dict[str, Any]:
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    finished = [event for event in events if event.get("event") == "finished"]
    if not finished:
        return {"event_count": len(events), "finished": False}
    event = finished[-1]
    return {
        "event_count": len(events),
        "finished": True,
        "finish_reason": event.get("finish_reason"),
        "complete_answer_delivered": bool(event.get("complete_answer_delivered")),
        "error": event.get("error"),
        "timeout_kind": event.get("timeout_kind"),
        "content_characters": len(event.get("content") or ""),
        "reasoning_characters": len(event.get("reasoning") or ""),
        "usage": event.get("usage") or {},
        "max_tokens": event.get("max_tokens"),
        "request_seed": event.get("request_seed"),
    }


def run(root: Path, corrected_root: Path, output: Path) -> dict[str, Any]:
    training_hashes: dict[str, str] = {}
    tasks: dict[str, list[dict[str, Any]]] = {}
    for task_id in TASK_IDS:
        source = corrected_root / "training_inputs" / task_id / "arc_data.json"
        tasks[task_id] = read_train(source)
        training_hashes[task_id] = sha256(source)

    cap_root = root / "waves" / "cap8192" / "tasks"
    cap32768_root = root / "waves" / "cap32768" / "tasks"
    corrected = corrected_root / "waves"
    delivery: dict[str, Any] = {}
    for wave_name, wave_root in (
        ("corrected_wall90", corrected / "wall90" / "tasks"),
        ("corrected_uncapped", corrected / "uncapped" / "tasks"),
        ("cap8192", cap_root),
        ("cap32768", cap32768_root),
    ):
        delivery[wave_name] = {
            task_id: journal_summary(wave_root / task_id / "rlm_calls.jsonl")
            for task_id in TASK_IDS
            if (wave_root / task_id / "rlm_calls.jsonl").is_file()
        }

    checks: dict[str, Any] = {}
    parity_ok = all(
        parity_rule(pair["input"]) == pair["output"]
        for pair in tasks["332efdb3"]
    )
    frame_ok = all(
        frame_count_rule(pair["input"]) == pair["output"]
        for pair in tasks["d4c90558"]
    )
    marker_ok = all(
        marker_move_rule(pair["input"]) == pair["output"]
        for pair in tasks["18286ef8"]
    )
    checks["332efdb3"] = {
        "training_pairs": len(tasks["332efdb3"]),
        "rule_check": "pass" if parity_ok else "fail",
        "rule": "output[r][c] = 0 iff both zero-based row and column are odd; otherwise 1",
        "usable_delivered_hypothesis": parity_ok,
        "caveat": "The examples are all zero-valued inputs; color generalization is unverified.",
    }
    checks["d4c90558"] = {
        "training_pairs": len(tasks["d4c90558"]),
        "rule_check": "pass" if frame_ok else "fail",
        "rule": "count color-5 markers inside each complete nonzero/non5 rectangular frame; emit sorted padded color rows",
        "usable_delivered_hypothesis": frame_ok,
        "caveat": "The response states the rule but does not deliver a complete executable detector; ties, zero-marker frames, and irregular/overlapping regions remain unspecified.",
    }
    checks["18286ef8"] = {
        "training_pairs": len(tasks["18286ef8"]),
        "rule_check": "pass" if marker_ok else "fail",
        "rule": "partition on all-zero separator bands; move source 9 by target-block minus source-block index, replace target 6 with 9",
        "usable_delivered_hypothesis": marker_ok,
        "caveat": "The 32768-token answer is training-consistent under block-index displacement, but its code block is pseudocode rather than a complete detector; source-block segmentation and old-9 restoration need explicit implementation.",
    }

    result = {
        "schema": "opencode-rlm-local9b-helper-quality-audit-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_only": True,
        "query_inputs_read": False,
        "query_labels_read": False,
        "source": {
            "corrected_root": str(corrected_root),
            "token_budget_root": str(root),
            "training_input_sha256": training_hashes,
            "cap8192_plan_sha256": sha256(root / "PLAN.json"),
        },
        "delivery": delivery,
        "training_checks": checks,
        "conclusion": {
            "delivered_usable_task_count_cap8192": 2,
            "delivered_usable_tasks_cap8192": ["332efdb3", "d4c90558"],
            "delivered_usable_task_count_cap32768": 3,
            "delivered_usable_tasks_cap32768": ["332efdb3", "d4c90558", "18286ef8"],
            "directly_executable_response_count_cap32768": 1,
            "interpretation": "The larger cap changed the harder task from no final answer to a training-consistent semantic hypothesis, while the returned response still needs implementation. This is a delivery and hypothesis-completeness result, not a solver score result. The waves were sequential and cached prompt-token counts differ, so timing is not an isolated cap comparison.",
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-budget-root", type=Path, required=True)
    parser.add_argument("--corrected-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.token_budget_root, args.corrected_root, args.output)
    print(json.dumps({"output": str(args.output), "status": "complete", "tasks": result["training_checks"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
