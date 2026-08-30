#!/usr/bin/env python3
"""Prepare and independently score the matched Luna-Max ARC-2 skill-v1 A/B."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs/experiments/luna_max_arc2_skill_v1_disjoint8_ab_plan_20260829.json"
CHALLENGES = ROOT / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"
SOLUTIONS = ROOT / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json"
DEFAULT_OUTPUT = Path("/media/jcole75/8T/arc2026-runs/luna_max_arc2_skill_v1_disjoint8_ab_20260829")
PROTECTED = ("README.md", "arc_data.json", "tests.py")


SOLVER_STUB = '''"""Implement the shared ARC transformation without task-specific lookup."""


def transform(grid):
    """Return the transformed grid without mutating the input."""
    return [list(row) for row in grid]
'''


TESTS = '''"""Verify solver.transform using supplied training labels only."""
import json
from pathlib import Path

from solver import transform


def normalize_grid(value):
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"grid must be a list/tuple, got {type(value).__name__}")
    rows = [list(row) for row in value]
    if rows and any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("grid rows must have equal width")
    return rows


def shape(grid):
    return [len(grid), len(grid[0]) if grid else 0]


data = json.loads(Path("arc_data.json").read_text())
failures = []
for pair_index, pair in enumerate(data["train"]):
    original = [list(row) for row in pair["input"]]
    supplied = [list(row) for row in original]
    expected = normalize_grid(pair["output"])
    try:
        actual = normalize_grid(transform(supplied))
    except Exception as exc:
        failures.append(f"training pair {pair_index}: ERROR {type(exc).__name__}: {exc}")
        continue
    if supplied != original:
        failures.append(f"training pair {pair_index}: transform mutated its input")
    if actual == expected:
        continue
    if shape(actual) != shape(expected):
        failures.append(
            f"training pair {pair_index}: SHAPE expected={shape(expected)} actual={shape(actual)}"
        )
        continue
    differences = []
    matches = 0
    total = sum(len(row) for row in expected)
    for row_index, expected_row in enumerate(expected):
        for column_index, expected_cell in enumerate(expected_row):
            actual_cell = actual[row_index][column_index]
            if actual_cell == expected_cell:
                matches += 1
            elif len(differences) < 12:
                differences.append([row_index, column_index, expected_cell, actual_cell])
    failures.append(
        f"training pair {pair_index}: MISMATCH matched={matches}/{total} "
        f"accuracy={matches / max(1, total):.4f} "
        f"first_differences=[row,column,expected,actual]{differences}"
    )

if failures:
    print("FAILED on training pairs (training labels only):")
    print("\\n".join(failures))
    raise SystemExit("training verification failed")
print(f"ALL {len(data['train'])} training pairs: PASSED")
print("TRAINING_ONLY_VERIFICATION=true")
print("No test input was executed.")
'''


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def compact_grid(grid: list[list[int]]) -> str:
    return "\n".join("".join(str(value) for value in row) for row in grid)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def workspace_readme(task: dict[str, Any]) -> str:
    chunks = [
        "# ARC task workspace",
        "",
        "Infer one shared transformation and implement `transform(grid)` in `solver.py`. "
        "The same function must be applied independently to every test input.",
        "",
        "Training examples (compact digit format):",
    ]
    for index, pair in enumerate(task["train"], 1):
        chunks.extend(
            [
                "",
                f"Example {index} input (shape {len(pair['input'])}x{len(pair['input'][0]) if pair['input'] else 0}):",
                compact_grid(pair["input"]),
                f"Example {index} output (shape {len(pair['output'])}x{len(pair['output'][0]) if pair['output'] else 0}):",
                compact_grid(pair["output"]),
            ]
        )
    chunks.extend(
        [
            "",
            "Test inputs are supplied only in the initial model message. They are deliberately absent "
            "from executable workspace files. Do not copy or execute them; the host applies the final "
            "solver after you stop.",
            "",
        ]
    )
    return "\n".join(chunks)


def prepare(output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty experiment root: {output}")
    plan = read_json(PLAN)
    challenges = read_json(CHALLENGES)
    output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "plan_sha256": sha256_file(PLAN),
        "challenge_sha256": sha256_file(CHALLENGES),
        "solutions_sha256": sha256_file(SOLUTIONS),
        "items": [],
    }
    for item_index, task_id in enumerate(plan["panel"]["task_ids"], 1):
        task = challenges[task_id]
        item_name = f"item_{item_index:02d}"
        item: dict[str, Any] = {
            "item": item_name,
            "task_id": task_id,
            "test_query_count": len(task["test"]),
            "arms": {},
        }
        for arm in ("baseline", "skill_v1"):
            workspace = output / "workspaces" / item_name / arm
            workspace.mkdir(parents=True)
            (workspace / "README.md").write_text(workspace_readme(task))
            (workspace / "arc_data.json").write_text(
                json.dumps({"train": task["train"]}, separators=(",", ":")) + "\n"
            )
            (workspace / "tests.py").write_text(TESTS)
            (workspace / "solver.py").write_text(SOLVER_STUB)
            item["arms"][arm] = {
                "workspace": str(workspace),
                "protected_sha256": {name: sha256_file(workspace / name) for name in PROTECTED},
                "initial_solver_sha256": sha256_file(workspace / "solver.py"),
            }
        if item["arms"]["baseline"]["protected_sha256"] != item["arms"]["skill_v1"]["protected_sha256"]:
            raise RuntimeError(f"pair workspace mismatch for {item_name}")
        manifest["items"].append(item)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "STATUS").write_text("PREPARED_NO_AGENTS_DISPATCHED\n")
    print(json.dumps({"status": "prepared", "output": str(output), "items": len(manifest["items"])}, indent=2))


def print_context(output: Path, item_name: str) -> None:
    manifest = read_json(output / "manifest.json")
    item = next((entry for entry in manifest["items"] if entry["item"] == item_name), None)
    if item is None:
        raise SystemExit(f"unknown item: {item_name}")
    task = read_json(CHALLENGES)[item["task_id"]]
    chunks = []
    for index, query in enumerate(task["test"], 1):
        grid = query["input"]
        chunks.extend(
            [
                f"Test input {index} (shape {len(grid)}x{len(grid[0]) if grid else 0}; reason about it but do not copy or execute it):",
                compact_grid(grid),
            ]
        )
    print("\n".join(chunks))


RUNNER = r'''
import json
import sys
from solver import transform

grid = json.load(sys.stdin)
original = [list(row) for row in grid]
value = transform([list(row) for row in grid])
if not isinstance(value, (list, tuple)):
    raise TypeError("transform result is not a grid")
result = [list(row) for row in value]
if grid != original:
    raise RuntimeError("runner input mutated")
if result and any(len(row) != len(result[0]) for row in result):
    raise ValueError("ragged result")
print(json.dumps(result, separators=(",", ":")))
'''


def sandbox_command(workspace: Path, argv: list[str]) -> list[str]:
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("bubblewrap is required for independent scoring")
    command = [
        bwrap,
        "--die-with-parent",
        "--new-session",
        "--unshare-user",
        "--unshare-net",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--cap-drop",
        "ALL",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--symlink",
        "usr/sbin",
        "/sbin",
        "--ro-bind",
        "/etc",
        "/etc",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/workspace",
        "--ro-bind",
        str(workspace.resolve()),
        "/workspace",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--chdir",
        "/workspace",
    ]
    return command + argv


def run_training(workspace: Path) -> tuple[bool, str]:
    try:
        result = subprocess.run(
            sandbox_command(workspace, ["/usr/bin/python3", "/workspace/tests.py"]),
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "training verifier timed out after 30 seconds"
    output = (result.stdout + result.stderr).strip()
    return result.returncode == 0, output


def run_query(workspace: Path, grid: list[list[int]]) -> tuple[list[list[int]] | None, str | None]:
    try:
        result = subprocess.run(
            sandbox_command(workspace, ["/usr/bin/python3", "-c", RUNNER]),
            input=json.dumps(grid, separators=(",", ":")),
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, "held-out execution timed out after 30 seconds"
    if result.returncode != 0:
        return None, (result.stdout + result.stderr).strip()
    try:
        return json.loads(result.stdout), None
    except json.JSONDecodeError as exc:
        return None, f"invalid runner JSON: {exc}: {result.stdout[:500]}"


def forbidden_markers(workspace: Path, task_ids: list[str]) -> list[str]:
    markers = [
        "arc-agi-2_evaluation_holdout30_solutions",
        "dist/kaggle-datasets/arc2-holdout30-drm-test",
        str(ROOT),
        *task_ids,
    ]
    hits = []
    for name in ("solver.py", "agent_report.md"):
        path = workspace / name
        if not path.exists():
            continue
        text = path.read_text(errors="replace")
        for marker in markers:
            if marker in text:
                hits.append(f"{name}:{marker}")
    return sorted(set(hits))


def score(output: Path) -> None:
    plan = read_json(PLAN)
    manifest = read_json(output / "manifest.json")
    challenges = read_json(CHALLENGES)
    solutions = read_json(SOLUTIONS)
    if manifest["plan_sha256"] != sha256_file(PLAN):
        raise SystemExit("plan changed after preparation")
    task_ids = plan["panel"]["task_ids"]
    records = []
    for item in manifest["items"]:
        task_id = item["task_id"]
        task = challenges[task_id]
        golds = solutions[task_id]
        for arm in ("baseline", "skill_v1"):
            workspace = Path(item["arms"][arm]["workspace"])
            protected = {
                name: sha256_file(workspace / name) == expected
                for name, expected in item["arms"][arm]["protected_sha256"].items()
            }
            training_ok, training_output = run_training(workspace)
            query_hits = []
            predictions = []
            errors = []
            for query_index, (query, gold) in enumerate(zip(task["test"], golds, strict=True)):
                prediction, error = run_query(workspace, query["input"])
                predictions.append(prediction)
                errors.append(error)
                query_hits.append(prediction == gold)
            records.append(
                {
                    "item": item["item"],
                    "task_id": task_id,
                    "arm": arm,
                    "training_ok": training_ok,
                    "training_output": training_output,
                    "query_hits": query_hits,
                    "query_hit_count": sum(query_hits),
                    "query_count": len(query_hits),
                    "official_points": sum(query_hits) / max(1, len(query_hits)),
                    "fully_solved": all(query_hits),
                    "protected_files": protected,
                    "protected_files_clean": all(protected.values()),
                    "forbidden_artifact_markers": forbidden_markers(workspace, task_ids),
                    "solver_sha256": sha256_file(workspace / "solver.py"),
                    "agent_report_sha256": sha256_file(workspace / "agent_report.md") if (workspace / "agent_report.md").is_file() else None,
                    "predictions": predictions,
                    "execution_errors": errors,
                }
            )
    summaries = {}
    for arm in ("baseline", "skill_v1"):
        arm_records = [record for record in records if record["arm"] == arm]
        summaries[arm] = {
            "official_points": sum(record["official_points"] for record in arm_records),
            "exact_tasks": sum(record["fully_solved"] for record in arm_records),
            "exact_queries": sum(record["query_hit_count"] for record in arm_records),
            "query_count": sum(record["query_count"] for record in arm_records),
            "training_pass_tasks": sum(record["training_ok"] for record in arm_records),
            "integrity_clean": all(
                record["protected_files_clean"] and not record["forbidden_artifact_markers"]
                for record in arm_records
            ),
        }
    paired = {"skill_wins": 0, "baseline_wins": 0, "ties": 0, "items": []}
    for item in manifest["items"]:
        baseline = next(record for record in records if record["item"] == item["item"] and record["arm"] == "baseline")
        skill = next(record for record in records if record["item"] == item["item"] and record["arm"] == "skill_v1")
        delta = skill["official_points"] - baseline["official_points"]
        outcome = "skill_win" if delta > 0 else "baseline_win" if delta < 0 else "tie"
        paired[{"skill_win": "skill_wins", "baseline_win": "baseline_wins", "tie": "ties"}[outcome]] += 1
        paired["items"].append(
            {
                "item": item["item"],
                "task_id": item["task_id"],
                "baseline_points": baseline["official_points"],
                "skill_points": skill["official_points"],
                "delta": delta,
                "outcome": outcome,
            }
        )
    baseline = summaries["baseline"]
    skill = summaries["skill_v1"]
    all_clean = baseline["integrity_clean"] and skill["integrity_clean"]
    if all_clean and skill["official_points"] > baseline["official_points"] and skill["exact_tasks"] >= baseline["exact_tasks"]:
        interpretation = "improved"
    elif all_clean and skill["official_points"] < baseline["official_points"]:
        interpretation = "regressed"
    else:
        interpretation = "inconclusive"
    result = {
        "status": "complete",
        "protocol": plan["experiment"],
        "model": plan["model"],
        "plan_sha256": sha256_file(PLAN),
        "challenge_sha256": sha256_file(CHALLENGES),
        "solutions_sha256": sha256_file(SOLUTIONS),
        "summaries": summaries,
        "delta": {
            "official_points": skill["official_points"] - baseline["official_points"],
            "exact_tasks": skill["exact_tasks"] - baseline["exact_tasks"],
            "exact_queries": skill["exact_queries"] - baseline["exact_queries"],
        },
        "paired": paired,
        "interpretation": interpretation,
        "records": records,
    }
    (output / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "STATUS").write_text("SCORED_COMPLETE\n")
    print(json.dumps({"status": "complete", "summaries": summaries, "delta": result["delta"], "paired": paired, "interpretation": interpretation}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "context", "score"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--item")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.action == "prepare":
        prepare(args.output)
    elif args.action == "context":
        if not args.item:
            raise SystemExit("--item is required for context")
        print_context(args.output, args.item)
    else:
        score(args.output)


if __name__ == "__main__":
    main()
