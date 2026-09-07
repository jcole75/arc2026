#!/usr/bin/env python3
"""Create same-task public ARC preferences with deterministic solver mutations."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_verified_opencode_dpo_corpus as dpo  # noqa: E402
import build_verified_opencode_teacher_corpus as teacher  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def mutation_sites(tree: ast.AST) -> list[tuple[int, str]]:
    sites: list[tuple[int, str]] = []
    for index, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(
            node.value, bool
        ):
            sites.extend((index, name) for name in ("int_plus_one", "int_minus_one"))
        elif isinstance(node, ast.Compare) and len(node.ops) == 1:
            if isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                sites.append((index, "eq_flip"))
            elif isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                sites.append((index, "boundary_flip"))
            elif isinstance(node.ops[0], (ast.In, ast.NotIn)):
                sites.append((index, "membership_flip"))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            sites.append((index, "add_sub_flip"))
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            sites.append((index, "and_or_flip"))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"min", "max"}
        ):
            sites.append((index, "min_max_flip"))
    return sites


def mutate(source: str, node_index: int, kind: str) -> str | None:
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    if node_index >= len(nodes):
        return None
    node = nodes[node_index]
    if kind == "int_plus_one" and isinstance(node, ast.Constant):
        node.value = int(node.value) + 1
    elif kind == "int_minus_one" and isinstance(node, ast.Constant):
        node.value = int(node.value) - 1
    elif kind == "eq_flip" and isinstance(node, ast.Compare):
        node.ops[0] = ast.NotEq() if isinstance(node.ops[0], ast.Eq) else ast.Eq()
    elif kind == "boundary_flip" and isinstance(node, ast.Compare):
        replacements = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt}
        node.ops[0] = replacements[type(node.ops[0])]()
    elif kind == "membership_flip" and isinstance(node, ast.Compare):
        node.ops[0] = ast.NotIn() if isinstance(node.ops[0], ast.In) else ast.In()
    elif kind == "add_sub_flip" and isinstance(node, ast.BinOp):
        node.op = ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()
    elif kind == "and_or_flip" and isinstance(node, ast.BoolOp):
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
    elif kind == "min_max_flip" and isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        node.func.id = "max" if node.func.id == "min" else "min"
    else:
        return None
    ast.fix_missing_locations(tree)
    return ast.unparse(tree).strip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classified-candidates", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--forbidden-holdout-challenges", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=2.0)
    parser.add_argument("--max-mutations-per-task", type=int, default=24)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    forbidden = set(json.loads(args.forbidden_holdout_challenges.read_text()))
    if set(challenges) != set(solutions) or forbidden.intersection(challenges):
        raise RuntimeError("public/forbidden task contract mismatch")
    classified = load_jsonl(args.classified_candidates)
    exact_by_task: dict[str, list[dict[str, Any]]] = {}
    for row in classified:
        task_id = str(row["task_id"])
        if task_id not in challenges or task_id in forbidden or not row.get("all_exact"):
            continue
        exact_by_task.setdefault(task_id, []).append(row)

    pairs = []
    attempts = 0
    canonical_mutations = 0
    train_exact_test_wrong = 0
    executable_wrong = 0
    for task_id, exact_rows in sorted(exact_by_task.items()):
        chosen = min(exact_rows, key=lambda row: (len(row["source"]), row["sha256"]))
        tree = ast.parse(chosen["source"])
        candidates = []
        for node_index, kind in mutation_sites(tree)[: args.max_mutations_per_task]:
            attempts += 1
            changed = mutate(chosen["source"], node_index, kind)
            if changed is None or changed == chosen["source"]:
                continue
            canonical, _reasons = teacher.canonicalize_and_audit(
                changed,
                task_id=task_id,
                public_test_outputs=solutions[task_id],
            )
            if canonical is None or canonical == chosen["source"]:
                continue
            canonical_mutations += 1
            candidate = dpo.classify_candidate(
                {
                    "task_id": task_id,
                    "source": canonical,
                    "sha256": text_sha256(canonical),
                    "provenance": [
                        {
                            "mutation_kind": kind,
                            "mutation_node_index": node_index,
                            "chosen_sha256": chosen["sha256"],
                        }
                    ],
                },
                challenges[task_id],
                solutions[task_id],
                timeout_seconds=args.timeout_seconds,
            )
            if candidate["execution_ok"] and not candidate["all_exact"]:
                executable_wrong += 1
                if candidate["train_exact"] and not candidate["test_exact"]:
                    train_exact_test_wrong += 1
                candidates.append(candidate)
        if not candidates:
            continue
        rejected = min(
            candidates,
            key=lambda row: (
                not bool(row["train_exact"] and not row["test_exact"]),
                len(row["source"]),
                row["sha256"],
            ),
        )
        pair_type = (
            "exact_over_mutated_train_exact_test_wrong"
            if rejected["train_exact"] and not rejected["test_exact"]
            else "exact_over_mutated_executable_wrong"
        )
        pair = dpo.preference_row(
            task_id=task_id,
            task=challenges[task_id],
            pair_type=pair_type,
            chosen=chosen,
            rejected=rejected,
        )
        pair["mutation_provenance"] = rejected["provenance"][0]
        pairs.append(pair)

    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "dpo_pairs.jsonl").open("w") as handle:
        for row in pairs:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    receipt = {
        "format_version": "verified-opencode-dpo-mutation-pairs-v1",
        "status": "complete",
        "pair_count": len(pairs),
        "pair_tasks": len({row["task_id"] for row in pairs}),
        "pair_types": dict(
            sorted(
                {
                    kind: sum(row["pair_type"] == kind for row in pairs)
                    for kind in {row["pair_type"] for row in pairs}
                }.items()
            )
        ),
        "counts": {
            "exact_source_tasks": len(exact_by_task),
            "mutation_attempts": attempts,
            "canonical_mutations": canonical_mutations,
            "executable_wrong_mutations": executable_wrong,
            "train_exact_test_wrong_mutations": train_exact_test_wrong,
        },
        "policy": {
            "public_arc2_training_only": True,
            "forbidden_holdout_overlap": False,
            "evaluation_or_holdout_labels_used": False,
            "public_test_outputs_used_host_side_for_mutation_selection": True,
            "deterministic_single_ast_mutations": True,
            "preference_is_synthetic_diagnostic_not_natural_model_rollout": True,
        },
        "inputs": {
            "classified_candidates_sha256": dpo.sha256_file(args.classified_candidates),
            "challenges_sha256": dpo.sha256_file(args.challenges),
            "solutions_sha256": dpo.sha256_file(args.solutions),
            "forbidden_holdout_challenges_sha256": dpo.sha256_file(
                args.forbidden_holdout_challenges
            ),
            "builder_sha256": dpo.sha256_file(Path(__file__)),
        },
    }
    dpo.atomic_json(args.output_dir / "receipt.json", receipt)
    manifest = [
        f"{dpo.sha256_file(path)}  {path.name}"
        for path in sorted(args.output_dir.iterdir())
        if path.is_file() and path.name != "SHA256SUMS"
    ]
    (args.output_dir / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
