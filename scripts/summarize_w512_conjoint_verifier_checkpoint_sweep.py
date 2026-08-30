#!/usr/bin/env python3
"""Score frozen W512 rankings under a preregistered dev/confirm contract."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> Any:
    return json.loads(path.read_text())


def _metric(task_rows: list[tuple[int, int]]) -> dict[str, float | int]:
    points = sum(hits / count for hits, count in task_rows)
    return {
        "official_points": points,
        "official_task_macro": points / len(task_rows),
        "fully_solved_tasks": sum(hits == count for hits, count in task_rows),
        "query_hits": sum(hits for hits, _ in task_rows),
        "task_count": len(task_rows),
        "query_count": sum(count for _, count in task_rows),
    }


def _score_checkpoint(
    archive: Path,
    task_ids: dict[str, list[str]],
    solutions: dict[str, list[list[list[int]]]],
    primary_source: str,
) -> dict[str, Any]:
    bank_path = archive / "candidate_bank.json"
    details_path = archive / "ranking" / "ranking_details.json"
    receipt_path = archive / "ranking" / "RANKING_RECEIPT.json"
    bank = _load(bank_path)
    details = _load(details_path)
    receipt = _load(receipt_path)
    assert bank["selection_used_solution_labels"] is False
    assert bank["solutions_present"] is False
    assert details["selection_used_solution_labels"] is False
    assert receipt["selection_used_solution_labels"] is False
    assert receipt["status"] == "ranking_frozen_without_query_labels"
    assert receipt["candidate_bank_sha256"] == _sha256(bank_path)
    assert details["candidate_bank_sha256"] == _sha256(bank_path)

    per_task: dict[str, dict[str, tuple[int, int]]] = {}
    for task_id in bank["task_ids"]:
        rows = {
            "primary_top1": [0, 0],
            "selected_top1": [0, 0],
            "selected_top2": [0, 0],
            "hybrid_top2": [0, 0],
            "candidate_oracle": [0, 0],
        }
        for query_index, bank_query in enumerate(bank["tasks"][task_id]):
            candidates = bank_query["candidates"]
            ranked = details["tasks"][task_id][query_index]["ranking"]
            ordered = [entry["grid"] for entry in ranked]
            primary = next(
                (
                    candidate["grid"]
                    for candidate in candidates
                    if any(
                        origin["source"] == primary_source
                        for origin in candidate["origins"]
                    )
                ),
                None,
            )
            if primary is None:
                primary = ordered[0] if ordered else bank_query["input"]
            selected_first = ordered[0] if ordered else bank_query["input"]
            selected_second = ordered[1] if len(ordered) > 1 else selected_first
            hybrid_second = next(
                (candidate for candidate in ordered if candidate != primary), primary
            )
            gold = solutions[task_id][query_index]
            checks = {
                "primary_top1": primary == gold,
                "selected_top1": selected_first == gold,
                "selected_top2": selected_first == gold or selected_second == gold,
                "hybrid_top2": primary == gold or hybrid_second == gold,
                "candidate_oracle": any(
                    candidate["grid"] == gold for candidate in candidates
                ),
            }
            for name, correct in checks.items():
                rows[name][0] += int(correct)
                rows[name][1] += 1
        per_task[task_id] = {
            name: (value[0], value[1]) for name, value in rows.items()
        }

    panels: dict[str, Any] = {}
    for panel_name, panel_task_ids in task_ids.items():
        panels[panel_name] = {
            metric_name: _metric(
                [per_task[task_id][metric_name] for task_id in panel_task_ids]
            )
            for metric_name in (
                "primary_top1",
                "selected_top1",
                "selected_top2",
                "hybrid_top2",
                "candidate_oracle",
            )
        }
    return {
        "archive": str(archive),
        "artifact_sha256": {
            "candidate_bank": _sha256(bank_path),
            "ranking_details": _sha256(details_path),
            "ranking_receipt": _sha256(receipt_path),
        },
        "checkpoint_sha256": details["checkpoint_sha256"],
        "ranking_frozen_before_solution_access": True,
        "panels": panels,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument(
        "--archive",
        action="append",
        required=True,
        help="STEP=PATH; repeat once per frozen checkpoint",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args = parser.parse_args()

    plan = _load(args.plan)
    split = _load(args.split)
    solutions = _load(args.solutions)
    assert plan["ranking_contract"]["paired_split_sha256"] == _sha256(args.split)
    assert plan["ranking_contract"]["query_solution_labels_mounted"] is False
    assert plan["selection_rule"]["confirmation_labels_not_used_for_selection"] is True
    checkpoint_contract = {
        int(row["step"]): row["sha256"] for row in plan["frozen_checkpoints"]
    }
    archives: dict[int, Path] = {}
    for value in args.archive:
        step_text, separator, path_text = value.partition("=")
        if not separator:
            raise ValueError(f"invalid --archive value: {value}")
        step = int(step_text)
        if step in archives:
            raise ValueError(f"duplicate checkpoint step: {step}")
        archives[step] = Path(path_text)
    if set(archives) != set(checkpoint_contract):
        raise ValueError(
            f"archive steps {sorted(archives)} do not match frozen steps "
            f"{sorted(checkpoint_contract)}"
        )

    panel_task_ids = {
        "dev15": split["dev_task_ids"],
        "confirm15": split["confirm_task_ids"],
        "full30": split["dev_task_ids"] + split["confirm_task_ids"],
    }
    results: dict[str, Any] = {}
    for step in sorted(archives):
        result = _score_checkpoint(
            archives[step], panel_task_ids, solutions, plan["primary_source"]
        )
        assert result["checkpoint_sha256"] == checkpoint_contract[step]
        result["step"] = step
        results[str(step)] = result

    def selection_key(step: int) -> tuple[float, int, int, int]:
        metric = results[str(step)]["panels"]["dev15"]["hybrid_top2"]
        return (
            metric["official_points"],
            metric["fully_solved_tasks"],
            metric["query_hits"],
            -step,
        )

    selected_step = max(sorted(archives), key=selection_key)
    payload = {
        "format_version": 1,
        "protocol": "w512-conjoint-verifier-checkpoint-sweep-score-v1",
        "plan_sha256": _sha256(args.plan),
        "split_sha256": _sha256(args.split),
        "solution_sha256": _sha256(args.solutions),
        "ranking_frozen_before_solution_access": True,
        "selection_panel": "dev15",
        "confirmation_labels_used_for_selection": False,
        "selection_metric": "hybrid_top2",
        "selected_step": selected_step,
        "selected_confirmation": results[str(selected_step)]["panels"]["confirm15"],
        "selected_full30": results[str(selected_step)]["panels"]["full30"],
        "checkpoints": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    lines = [
        "# W512 conjoint verifier checkpoint sweep",
        "",
        "The candidate rankings were frozen without query solutions. The checkpoint was selected only by dev15 hybrid top-2 official points; confirm15 was reported afterward.",
        "",
        "| Step | Dev hybrid | Confirm hybrid | Full30 hybrid | Full30 selected top2 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for step in sorted(archives):
        panels = results[str(step)]["panels"]
        lines.append(
            f"| {step} | {panels['dev15']['hybrid_top2']['official_points']:.3f}/15 "
            f"| {panels['confirm15']['hybrid_top2']['official_points']:.3f}/15 "
            f"| {panels['full30']['hybrid_top2']['official_points']:.3f}/30 "
            f"| {panels['full30']['selected_top2']['official_points']:.3f}/30 |"
        )
    lines.extend(
        [
            "",
            f"Selected checkpoint: **step {selected_step}**.",
            "",
        ]
    )
    args.output_markdown.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
