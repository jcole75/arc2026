#!/usr/bin/env python3
"""Build a label-safe, public-training-only OpenCode solver SFT corpus.

Candidates come from prior protocol-clean OpenCode records.  The builder keeps
only public ARC-2 training tasks, canonicalizes Python through the AST, rejects
dangerous or obvious label-hardcoded programs, and executes each canonical
solver in an isolated bubblewrap sandbox.  Expected public outputs never enter
the sandbox; comparison happens in this trusted host process.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import contextlib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_TOOL = ROOT / "src/modules/arc_tools.py"

ALLOWED_IMPORT_ROOTS = {
    "collections",
    "copy",
    "functools",
    "itertools",
    "math",
    "numpy",
    "scipy",
    "src",
}
DENIED_CALLS = {
    "__import__",
    "breakpoint",
    "compile",
    "eval",
    "exec",
    "globals",
    "input",
    "locals",
    "open",
    "vars",
}
DENIED_ATTRIBUTE_ROOTS = {
    "builtins",
    "httpx",
    "importlib",
    "inspect",
    "os",
    "pathlib",
    "requests",
    "socket",
    "subprocess",
    "urllib",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def valid_grid(value: Any) -> bool:
    return (
        isinstance(value, list)
        and 1 <= len(value) <= 30
        and all(isinstance(row, list) and row for row in value)
        and len({len(row) for row in value}) == 1
        and 1 <= len(value[0]) <= 30
        and all(type(cell) is int and 0 <= cell <= 9 for row in value for cell in row)
    )


def load_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict) and isinstance(payload.get("records"), list):
        rows = payload["records"]
    else:
        raise ValueError(f"unsupported records payload: {path}")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"non-object row in {path}")
    return rows


def _call_root(node: ast.AST) -> str | None:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _literal_grid(node: ast.AST) -> list[list[int]] | None:
    try:
        value = ast.literal_eval(node)
    except Exception:
        return None
    return value if valid_grid(value) else None


def canonicalize_and_audit(  # noqa: PLR0912
    source: str,
    *,
    task_id: str,
    public_test_outputs: list[list[list[int]]],
) -> tuple[str | None, list[str]]:
    reasons: list[str] = []
    if not source.strip():
        return None, ["empty_source"]
    if len(source) > 40_000:
        return None, ["source_too_large"]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return None, [f"syntax_error:{exc.msg}"]

    transforms = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "transform"
    ]
    if len(transforms) != 1 or isinstance(transforms[0], ast.AsyncFunctionDef):
        reasons.append("requires_exactly_one_sync_transform")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] not in ALLOWED_IMPORT_ROOTS:
                    reasons.append(f"disallowed_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if node.level or root not in ALLOWED_IMPORT_ROOTS:
                reasons.append(f"disallowed_import_from:{node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in DENIED_CALLS:
                reasons.append(f"disallowed_call:{node.func.id}")
            root = _call_root(node.func)
            if root in DENIED_ATTRIBUTE_ROOTS:
                reasons.append(f"disallowed_call_root:{root}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if task_id.lower() in node.value.lower():
                reasons.append("task_id_literal")
        elif isinstance(node, (ast.List, ast.Tuple)):
            grid = _literal_grid(node)
            if grid is not None and any(
                grid == expected and sum(len(row) for row in expected) >= 4
                for expected in public_test_outputs
            ):
                reasons.append("literal_public_test_output_grid")

    if reasons:
        return None, sorted(set(reasons))
    canonical = ast.unparse(tree).strip() + "\n"
    try:
        compile(canonical, "solver.py", "exec")
    except Exception as exc:
        return None, [f"canonical_compile_error:{type(exc).__name__}:{exc}"]
    return canonical, []


def sandbox_command(scratch: Path) -> list[str]:
    return [
        "/usr/bin/bwrap",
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
        str(scratch),
        "/workspace",
        "--dir",
        "/opt",
        "--dir",
        "/opt/arc-runtime",
        "--dir",
        "/opt/arc-runtime/src",
        "--dir",
        "/opt/arc-runtime/src/modules",
        "--ro-bind",
        str(RUNTIME_TOOL.resolve()),
        "/opt/arc-runtime/src/modules/arc_tools.py",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--setenv",
        "PYTHONPATH",
        "/opt/arc-runtime",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--chdir",
        "/workspace",
        "/usr/bin/python3",
        "runner.py",
    ]


def execute_canonical_solver(
    source: str,
    *,
    inputs: list[list[list[int]]],
    timeout_seconds: float,
) -> dict[str, Any]:
    scratch = Path(tempfile.mkdtemp(prefix="arc-teacher-verify-"))
    try:
        (scratch / "solver.py").write_text(source)
        (scratch / "inputs.json").write_text(json.dumps(inputs, separators=(",", ":")))
        (scratch / "runner.py").write_text(
            "import json\n"
            "from pathlib import Path\n"
            "from solver import transform\n"
            "inputs=json.loads(Path('inputs.json').read_text())\n"
            "outputs=[]\n"
            "for grid in inputs:\n"
            " value=transform(grid)\n"
            " value=value.tolist() if hasattr(value,'tolist') else value\n"
            " outputs.append(value)\n"
            "print('SOLVER_OUTPUTS='+json.dumps(outputs,separators=(',',':')))\n"
        )
        try:
            completed = subprocess.run(
                sandbox_command(scratch),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "ok": False,
                "timed_out": True,
                "returncode": -1,
                "outputs": None,
                "error": str(exc),
            }
        outputs = None
        for line in completed.stdout.splitlines():
            if line.startswith("SOLVER_OUTPUTS="):
                with contextlib.suppress(json.JSONDecodeError):
                    outputs = json.loads(line.split("=", 1)[1])
        return {
            "ok": completed.returncode == 0 and isinstance(outputs, list),
            "timed_out": False,
            "returncode": completed.returncode,
            "outputs": outputs,
            "error": (completed.stdout + "\n" + completed.stderr).strip()[-4000:],
        }
    finally:
        shutil.rmtree(scratch)


def prompt_for_task(task: dict[str, Any]) -> str:
    payload = {
        "train": [
            {"input": row["input"], "output": row["output"]}
            for row in task["train"]
        ],
        "test": [{"input": row["input"]} for row in task["test"]],
    }
    return (
        "Write a complete deterministic Python solver for this ARC-AGI-2 task. "
        "Define transform(grid) and infer one general rule from the training pairs. "
        "The same transform must handle every test input independently. Do not use "
        "task IDs, test indices, file access, network access, or lookup tables over "
        "complete examples. Return only raw Python source code.\nTASK_JSON="
        + json.dumps(payload, separators=(",", ":"), sort_keys=True)
    )


def compare_outputs(
    actual: Any,
    expected_train: list[Any],
    expected_test: list[Any],
) -> dict[str, Any]:
    expected = expected_train + expected_test
    if not isinstance(actual, list) or len(actual) != len(expected):
        return {
            "all_exact": False,
            "train_exact": False,
            "test_exact": False,
            "mismatches": ["output_count"],
        }
    exact = [value == target for value, target in zip(actual, expected, strict=True)]
    train_count = len(expected_train)
    mismatches = [index for index, passed in enumerate(exact) if not passed]
    return {
        "all_exact": all(exact),
        "train_exact": all(exact[:train_count]),
        "test_exact": all(exact[train_count:]),
        "mismatches": mismatches,
    }


def main() -> int:  # noqa: PLR0912,PLR0915
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, action="append", required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--forbidden-holdout-challenges", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite output directory: {args.output_dir}")
    if not Path("/usr/bin/bwrap").is_file() or not RUNTIME_TOOL.is_file():
        raise SystemExit("missing bubblewrap or pinned ARC runtime tool")
    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    forbidden = set(json.loads(args.forbidden_holdout_challenges.read_text()))
    if set(challenges) != set(solutions):
        raise SystemExit("public training challenge/solution task IDs differ")

    provenance = [
        {"path": str(path.resolve()), "sha256": sha256(path), "rows": len(load_records(path))}
        for path in args.records
    ]
    raw_candidates: dict[tuple[str, str], dict[str, Any]] = {}
    rejections: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for record_path in args.records:
        for row_index, row in enumerate(load_records(record_path)):
            counts["record_rows"] += 1
            task_id = str(row.get("task_id") or row.get("task_group_id") or "")
            reject = None
            if task_id not in challenges:
                reject = "not_public_arc2_training_task"
            elif task_id in forbidden:
                reject = "forbidden_holdout_overlap"
            elif row.get("training_ok_final") is not True:
                reject = "prior_training_verifier_failed"
            elif not isinstance(row.get("audit"), dict) or row["audit"].get("protocol_clean") is not True:
                reject = "prior_protocol_not_clean"
            source = str(row.get("solver_source_final") or "")
            if reject is not None:
                counts[f"rejected:{reject}"] += 1
                rejections.append(
                    {"path": str(record_path), "row_index": row_index, "task_id": task_id, "reason": reject}
                )
                continue
            expected_test = solutions[task_id]
            canonical, static_reasons = canonicalize_and_audit(
                source,
                task_id=task_id,
                public_test_outputs=expected_test,
            )
            if canonical is None:
                counts["rejected:static_audit"] += 1
                rejections.append(
                    {
                        "path": str(record_path),
                        "row_index": row_index,
                        "task_id": task_id,
                        "reason": "static_audit",
                        "details": static_reasons,
                    }
                )
                continue
            canonical_sha = text_sha256(canonical)
            key = (task_id, canonical_sha)
            candidate = raw_candidates.setdefault(
                key,
                {
                    "task_id": task_id,
                    "canonical_source": canonical,
                    "canonical_sha256": canonical_sha,
                    "raw_source_sha256": [],
                    "provenance": [],
                },
            )
            candidate["raw_source_sha256"].append(text_sha256(source))
            candidate["provenance"].append({"path": str(record_path), "row_index": row_index})

    verified: list[dict[str, Any]] = []
    for candidate in raw_candidates.values():
        task_id = candidate["task_id"]
        task = challenges[task_id]
        expected_train = [row["output"] for row in task["train"]]
        expected_test = solutions[task_id]
        inputs = [row["input"] for row in task["train"]] + [row["input"] for row in task["test"]]
        execution = execute_canonical_solver(
            candidate["canonical_source"],
            inputs=inputs,
            timeout_seconds=args.timeout_seconds,
        )
        comparison = compare_outputs(execution["outputs"], expected_train, expected_test)
        candidate["verification"] = {
            "sandboxed": True,
            "network_namespace_unshared": True,
            "expected_outputs_present_in_sandbox": False,
            "train_pairs": len(expected_train),
            "test_queries": len(expected_test),
            "execution_ok": execution["ok"],
            "timed_out": execution["timed_out"],
            **comparison,
        }
        if execution["ok"] and comparison["all_exact"]:
            counts["verified_candidates"] += 1
            verified.append(candidate)
        else:
            counts["rejected:public_exact_verification"] += 1
            rejections.append(
                {
                    "task_id": task_id,
                    "canonical_sha256": candidate["canonical_sha256"],
                    "reason": "public_exact_verification",
                    "execution": {key: value for key, value in execution.items() if key != "outputs"},
                    "comparison": comparison,
                }
            )

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in verified:
        by_task[candidate["task_id"]].append(candidate)
    selected = [
        min(rows, key=lambda row: (len(row["canonical_source"]), row["canonical_sha256"]))
        for _, rows in sorted(by_task.items())
    ]

    args.output_dir.mkdir(parents=True)
    direct_path = args.output_dir / "direct_sft.jsonl"
    accepted_path = args.output_dir / "accepted_solvers.jsonl"
    rejection_path = args.output_dir / "rejections.jsonl"
    with direct_path.open("w") as handle:
        for candidate in selected:
            task_id = candidate["task_id"]
            row = {
                "example_type": "task_to_verified_solver",
                "task_id": task_id,
                "messages": [
                    {"role": "user", "content": prompt_for_task(challenges[task_id])},
                    {"role": "assistant", "content": candidate["canonical_source"]},
                ],
                "solver_sha256": candidate["canonical_sha256"],
                "verification": candidate["verification"],
            }
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    with accepted_path.open("w") as handle:
        for candidate in sorted(verified, key=lambda row: (row["task_id"], row["canonical_sha256"])):
            handle.write(json.dumps(candidate, separators=(",", ":"), sort_keys=True) + "\n")
    with rejection_path.open("w") as handle:
        for row in rejections:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    (args.output_dir / "repair_sft.jsonl").write_text("")

    receipt = {
        "format_version": 1,
        "status": "complete",
        "policy": {
            "public_arc2_training_only": True,
            "forbidden_holdout_overlap": False,
            "expected_outputs_present_in_sandbox": False,
            "sandbox_network_isolated": True,
            "canonical_ast_targets": True,
            "one_shortest_verified_solver_per_task": True,
            "repair_examples": 0,
        },
        "inputs": {
            "records": provenance,
            "challenges": {"path": str(args.challenges.resolve()), "sha256": sha256(args.challenges)},
            "solutions": {"path": str(args.solutions.resolve()), "sha256": sha256(args.solutions)},
            "forbidden_holdout_challenges": {
                "path": str(args.forbidden_holdout_challenges.resolve()),
                "sha256": sha256(args.forbidden_holdout_challenges),
                "task_count": len(forbidden),
            },
            "runtime_tool_sha256": sha256(RUNTIME_TOOL),
            "builder_sha256": sha256(Path(__file__)),
        },
        "counts": dict(sorted(counts.items())),
        "unique_static_candidates": len(raw_candidates),
        "verified_candidates": len(verified),
        "selected_tasks": len(selected),
        "selected_task_ids": [row["task_id"] for row in selected],
    }
    atomic_json(args.output_dir / "receipt.json", receipt)
    manifest_lines = []
    for path in sorted(args.output_dir.iterdir()):
        if path.name == "SHA256SUMS" or not path.is_file():
            continue
        manifest_lines.append(f"{sha256(path)}  {path.name}")
    (args.output_dir / "SHA256SUMS").write_text("\n".join(manifest_lines) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
