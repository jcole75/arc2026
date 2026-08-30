#!/usr/bin/env python3
"""Build an anonymized WikiSkill-style process layer from public ARC-2 traces.

The builder intentionally never emits task IDs, grids, prompts, reasoning,
generated code, or predictions.  Public training solutions are used only to
label whole-task top-1/top-2 outcomes before the structural process signals are
aggregated.  A supplied holdout challenge file is used as a fail-closed overlap
guard.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
from typing import Any


ALLOWED_TOOL_NAMES = {
    "bash",
    "edit",
    "glob",
    "grep",
    "opencode_harness",
    "read",
    "skill",
    "write",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _error_category(error: Any) -> str:
    text = str(error or "")
    if not text:
        return "none"
    if "NotImplementedError" in text or "implement transform(grid)" in text:
        return "untouched_solver_stub"
    if "SHAPE" in text:
        return "training_shape_failure"
    if "MISMATCH" in text:
        return "training_value_mismatch"
    return "other_runtime_or_training_failure"


def _grid_exact(candidate: Any, target: Any) -> bool:
    return isinstance(candidate, list) and candidate == target


def _anonymous_trace(
    rows: list[dict[str, Any]],
    targets: list[Any],
    *,
    trace_index: int,
) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: int(row["test_index"]))
    expected_indices = list(range(len(targets)))
    observed_indices = [int(row["test_index"]) for row in ordered]
    if observed_indices != expected_indices:
        raise ValueError(
            f"public trace query manifest mismatch: {observed_indices} != {expected_indices}"
        )
    representative = ordered[0]
    top1_hits = sum(
        _grid_exact(row.get("attempt_1"), targets[index])
        for index, row in enumerate(ordered)
    )
    top2_hits = sum(
        _grid_exact(row.get("attempt_1"), targets[index])
        or _grid_exact(row.get("attempt_2"), targets[index])
        for index, row in enumerate(ordered)
    )
    stages = []
    aggregate_tools: Counter[str] = Counter()
    for stage in representative.get("stages") or []:
        if not isinstance(stage, dict):
            continue
        tools: Counter[str] = Counter()
        for call in stage.get("tool_trace") or []:
            if not isinstance(call, dict):
                continue
            name = str(call.get("name") or "other")
            normalized = name if name in ALLOWED_TOOL_NAMES else "other"
            tools[normalized] += 1
            aggregate_tools[normalized] += 1
        stages.append(
            {
                "name": str(stage.get("name") or "unknown"),
                "seconds": round(float(stage.get("seconds") or 0.0), 3),
                "timed_out": bool(stage.get("timed_out")),
                "stop_reason": str(stage.get("stop_reason") or "none"),
                "tool_counts": dict(sorted(tools.items())),
            }
        )
    safe_payload = {
        "trace_index": trace_index,
        "query_count": len(targets),
        "top1_hits": top1_hits,
        "top2_hits": top2_hits,
        "exact_top1_task": top1_hits == len(targets),
        "exact_top2_task": top2_hits == len(targets),
        "training_ok_final": bool(representative.get("training_ok_final")),
        "error_category": _error_category(representative.get("error")),
        "no_write_rescue_ran": bool(representative.get("no_write_rescue_ran")),
        "no_write_rescue_training_ok_immediate": bool(
            representative.get("no_write_rescue_training_ok_immediate")
        ),
        "runtime_recovery_ran": bool(representative.get("runtime_recovery_ran")),
        "submission_candidate_available": bool(
            representative.get("submission_candidate_available")
        ),
        "task_seconds": round(float(representative.get("seconds") or 0.0), 3),
        "tool_counts": dict(sorted(aggregate_tools.items())),
        "stages": stages,
        "protocol_clean": bool((representative.get("audit") or {}).get("protocol_clean")),
        "successful_forbidden_executions": len(
            (representative.get("audit") or {}).get(
                "successful_forbidden_execution"
            )
            or []
        ),
    }
    safe_payload["trace_sha256"] = hashlib.sha256(
        json.dumps(safe_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return safe_payload


def _wiki(traces: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = {
        "exact_top2": [trace for trace in traces if trace["exact_top2_task"]],
        "not_exact_top2": [trace for trace in traces if not trace["exact_top2_task"]],
    }
    categories = Counter(trace["error_category"] for trace in traces)
    tools_by_outcome: dict[str, Counter[str]] = defaultdict(Counter)
    for outcome, rows in outcomes.items():
        for row in rows:
            tools_by_outcome[outcome].update(row["tool_counts"])
    stub_failures = [
        trace
        for trace in traces
        if trace["error_category"] == "untouched_solver_stub"
    ]
    exact_with_write = [
        trace
        for trace in outcomes["exact_top2"]
        if int(trace["tool_counts"].get("write", 0))
        + int(trace["tool_counts"].get("edit", 0))
        > 0
    ]
    return {
        "format_version": 1,
        "protocol": "arc2-wikiskill-public-process-wiki-v1",
        "trace_count": len(traces),
        "exact_top1_tasks": sum(trace["exact_top1_task"] for trace in traces),
        "exact_top2_tasks": len(outcomes["exact_top2"]),
        "training_pass_tasks": sum(trace["training_ok_final"] for trace in traces),
        "error_categories": dict(sorted(categories.items())),
        "untouched_stub_failures": len(stub_failures),
        "exact_tasks_with_write_or_edit": len(exact_with_write),
        "median_task_seconds": {
            outcome: median(row["task_seconds"] for row in rows) if rows else None
            for outcome, rows in outcomes.items()
        },
        "tool_counts_by_outcome": {
            outcome: dict(sorted(counts.items()))
            for outcome, counts in tools_by_outcome.items()
        },
        "evidence_statements": [
            (
                f"{len(stub_failures)}/{len(outcomes['not_exact_top2'])} non-exact "
                "public tasks ended with the seeded solver stub untouched."
            ),
            (
                f"{len(exact_with_write)}/{len(outcomes['exact_top2'])} exact public "
                "tasks used at least one write or edit tool call."
            ),
            (
                f"{sum(trace['training_ok_final'] for trace in traces)}/{len(traces)} "
                "public tasks passed every supplied training pair; training fit remained "
                "necessary but did not guarantee an exact public test solve."
            ),
        ],
        "excluded_content": [
            "task_ids",
            "grids",
            "prompts",
            "reasoning",
            "generated_code",
            "predictions",
        ],
    }


def _skill_addendum(wiki: dict[str, Any]) -> str:
    evidence = " ".join(wiki["evidence_statements"])
    return f"""PUBLIC-TRACE PROCESS ADDENDUM v1

Evidence boundary: this procedural edit was derived only from anonymized,
protocol-clean ARC-2 public-training traces. {evidence}

Act on that evidence without importing task-specific content:

1. After one bounded inspection of the supplied task and seeded solver, use the
   next edit-capable tool call to replace the stub with the simplest coherent
   executable hypothesis. Do not spend more than two completed tool calls with
   solver.py still byte-identical to the stub.
2. Run the immutable training verifier immediately after that first write. A
   provisional relational rule is preferable to a long read-only analysis; use
   the exact training failure to choose the next repair.
3. When training fails, classify the failure before editing: wrong output shape
   means revisit the constructor; widespread value mismatch means reject the
   rule family; localized mismatch means repair selection, connectivity,
   ordering, termination, overlap precedence, or periodic phase.
4. A training pass is necessary but insufficient. Spend the remaining bounded
   time on one ambiguity audit: identify the nearest competing rule, reject it
   with supplied training evidence, and remove unsupported coordinates,
   dimensions, colors, and example-specific branches.
5. Never execute the solver on test inputs, copy test inputs into workspace
   files, use test-specific branches, access solution files, or weaken the
   sandbox. The host alone applies the frozen shared solver after generation.
"""


def build(
    records_path: Path,
    challenges_path: Path,
    solutions_path: Path,
    holdout_path: Path,
    output_dir: Path,
) -> None:
    records_payload = _load_object(records_path)
    challenges = _load_object(challenges_path)
    solutions = _load_object(solutions_path)
    holdout = _load_object(holdout_path)
    rows = records_payload.get("records")
    if not isinstance(rows, list) or not rows:
        raise ValueError("records payload must contain a non-empty records list")
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("all records must be JSON objects")
        task_id = str(row.get("task_id") or "")
        if not task_id:
            raise ValueError("record missing task_id")
        by_task[task_id].append(row)
    source_tasks = sorted(by_task)
    if set(source_tasks) - set(challenges):
        raise ValueError("source records contain tasks absent from public challenges")
    if set(source_tasks) - set(solutions):
        raise ValueError("source records contain tasks absent from public solutions")
    overlap = sorted(set(source_tasks) & set(holdout))
    if overlap:
        raise ValueError(f"public WikiSkill source overlaps holdout tasks: {overlap}")
    traces = [
        _anonymous_trace(by_task[task_id], solutions[task_id], trace_index=index)
        for index, task_id in enumerate(source_tasks, start=1)
    ]
    if any(
        not trace["protocol_clean"] or trace["successful_forbidden_executions"]
        for trace in traces
    ):
        raise ValueError("WikiSkill source contains protocol-unclean traces")
    wiki = _wiki(traces)
    addendum = _skill_addendum(wiki)
    output_dir.mkdir(parents=True, exist_ok=False)
    raw_path = output_dir / "raw_traces.jsonl"
    raw_path.write_text(
        "".join(json.dumps(trace, sort_keys=True) + "\n" for trace in traces)
    )
    (output_dir / "process_wiki.json").write_text(
        json.dumps(wiki, indent=2, sort_keys=True) + "\n"
    )
    (output_dir / "skill_addendum.md").write_text(addendum)
    provenance = {
        "format_version": 1,
        "protocol": "arc2-wikiskill-public-process-layer-v1",
        "records_sha256": _sha(records_path),
        "public_challenges_sha256": _sha(challenges_path),
        "public_solutions_sha256": _sha(solutions_path),
        "holdout_overlap_guard_sha256": _sha(holdout_path),
        "source_task_count": len(source_tasks),
        "source_task_ids_sha256": hashlib.sha256(
            "\n".join(source_tasks).encode()
        ).hexdigest(),
        "selection_used_holdout_solutions": False,
        "raw_traces_sha256": _sha(raw_path),
        "process_wiki_sha256": _sha(output_dir / "process_wiki.json"),
        "skill_addendum_sha256": _sha(output_dir / "skill_addendum.md"),
    }
    (output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    manifest_lines = []
    for path in sorted(output_dir.iterdir()):
        if path.name == "SHA256SUMS":
            continue
        manifest_lines.append(f"{_sha(path)}  {path.name}\n")
    (output_dir / "SHA256SUMS").write_text("".join(manifest_lines))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--public-challenges", type=Path, required=True)
    parser.add_argument("--public-solutions", type=Path, required=True)
    parser.add_argument("--holdout-challenges", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build(
        args.records,
        args.public_challenges,
        args.public_solutions,
        args.holdout_challenges,
        args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
