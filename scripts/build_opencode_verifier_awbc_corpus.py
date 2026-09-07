#!/usr/bin/env python3
"""Build a label-safe chosen-only corpus from verifier-improving solver actions.

This is advantage-weighted behavior-cloning data, not DPO: the historical
journal contains no alternate actions from the exact same state.  Selection
uses only supplied training-demonstration verifier deltas.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any


SYSTEM_PROMPT = """You are a compact ARC executable-induction repair policy.
You receive only supplied training demonstrations, the current solver source,
and a host-computed training-verifier vector. Return exactly one JSON object:
{"action":"commit_solver","base_sha256":"...","solver_source":"..."}
The source must define deterministic transform(grid), must not mutate its input,
and must generalize one rule across all demonstrations. Do not add commentary."""


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_sha256(value: Any) -> str:
    return sha256_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


def verifier_rank(vector: dict[str, Any]) -> tuple[int, int, float]:
    return (
        int(bool(vector.get("passed"))),
        int(vector.get("pair_passes") or 0),
        float(vector.get("mean_pair_cell_accuracy") or 0.0),
    )


def advantage_weight(before: dict[str, Any], after: dict[str, Any]) -> float:
    pair_gain = int(after.get("pair_passes") or 0) - int(before.get("pair_passes") or 0)
    accuracy_gain = float(after.get("mean_pair_cell_accuracy") or 0.0) - float(
        before.get("mean_pair_cell_accuracy") or 0.0
    )
    pass_bonus = 2.0 if after.get("passed") and not before.get("passed") else 0.0
    return round(max(0.25, 1.0 + pair_gain + accuracy_gain + pass_bonus), 6)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"non-object row at {path}:{line_number}")
        rows.append(value)
    return rows


def verify_manifest(root: Path) -> None:
    manifest = root / "SHA256SUMS"
    if not manifest.is_file():
        raise ValueError("journal SHA256SUMS is missing")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        path = root / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"journal checksum mismatch: {relative}")


def split_tasks(task_ids: list[str], validation_fraction: float) -> tuple[set[str], set[str]]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation fraction must be between zero and one")
    ordered = sorted(task_ids, key=lambda task_id: sha256_bytes(task_id.encode()))
    validation_count = max(1, min(len(ordered) - 1, round(len(ordered) * validation_fraction)))
    validation = set(ordered[:validation_count])
    return set(ordered[validation_count:]), validation


def compact_verifier(vector: dict[str, Any]) -> dict[str, Any]:
    return {
        "passed": bool(vector.get("passed")),
        "pair_count": int(vector.get("pair_count") or 0),
        "pair_passes": int(vector.get("pair_passes") or 0),
        "mean_pair_cell_accuracy": float(vector.get("mean_pair_cell_accuracy") or 0.0),
        "pairs": vector.get("pairs") or [],
    }


def build_example(row: dict[str, Any], *, task: dict[str, Any], journal_root: Path) -> dict[str, Any]:
    before = row["state_before"]
    after = row["state_after"]
    task_id = str(row["task_id"])
    before_source = (journal_root / "solver_states" / task_id / f"{before['solver_sha256']}.py").read_text(
        encoding="utf-8"
    )
    after_source = (journal_root / "solver_states" / task_id / f"{after['solver_sha256']}.py").read_text(
        encoding="utf-8"
    )
    user_payload = {
        "training_demonstrations": task.get("train") or [],
        "current_solver_sha256": before["solver_sha256"],
        "current_solver_source": before_source,
        "training_verifier": compact_verifier(before["verifier"]),
        "request": "Commit one complete solver that improves the training verifier.",
    }
    assistant_payload = {
        "action": "commit_solver",
        "base_sha256": before["solver_sha256"],
        "solver_source": after_source,
    }
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(user_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        },
        {
            "role": "assistant",
            "content": json.dumps(
                assistant_payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
        },
    ]
    return {
        "messages": messages,
        "advantage_weight": advantage_weight(before["verifier"], after["verifier"]),
        "metadata": {
            "task_id": task_id,
            "task_state_sha256": row["task_state_sha256"],
            "stage_file": row["stage_file"],
            "event_index": row["event_index"],
            "tool": row["tool"],
            "before_solver_sha256": before["solver_sha256"],
            "after_solver_sha256": after["solver_sha256"],
            "before_verifier": compact_verifier(before["verifier"]),
            "after_verifier": compact_verifier(after["verifier"]),
            "selection_feedback": "supplied_training_demonstrations_only",
            "example_sha256": canonical_sha256(messages),
        },
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal-root", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()

    if args.output_root.exists():
        raise SystemExit(f"output root already exists: {args.output_root}")
    verify_manifest(args.journal_root)
    journal_summary = load(args.journal_root / "summary.json")
    if journal_summary.get("status") != "PASS":
        raise SystemExit("journal status is not PASS")
    challenges = load(args.challenges)
    rows = read_jsonl(args.journal_root / "journal.jsonl")
    improving = [
        row
        for row in rows
        if row.get("mutation")
        and not row.get("mutation_error")
        and verifier_rank(row["state_after"]["verifier"]) > verifier_rank(row["state_before"]["verifier"])
    ]
    task_ids = sorted({str(row["task_id"]) for row in improving})
    train_tasks, validation_tasks = split_tasks(task_ids, args.validation_fraction)
    examples = [
        build_example(
            row,
            task=challenges[str(row["task_id"])],
            journal_root=args.journal_root,
        )
        for row in improving
    ]
    if len({row["metadata"]["example_sha256"] for row in examples}) != len(examples):
        raise SystemExit("duplicate message examples detected")
    train = [row for row in examples if row["metadata"]["task_id"] in train_tasks]
    validation = [row for row in examples if row["metadata"]["task_id"] in validation_tasks]

    args.output_root.mkdir(parents=True)
    provenance = args.output_root / "provenance"
    provenance.mkdir()
    builder_path = Path(__file__).resolve()
    shutil.copy2(builder_path, provenance / builder_path.name)
    write_jsonl(args.output_root / "train.jsonl", train)
    write_jsonl(args.output_root / "validation.jsonl", validation)
    manifest = {
        "format_version": 1,
        "status": "PASS",
        "objective": "chosen_only_verifier_advantage_weighted_behavior_cloning",
        "not_dpo_reason": "no alternate actions were observed from an identical state",
        "label_safety": {
            "solutions_file_accepted": False,
            "test_inputs_in_messages": False,
            "selection_feedback": "supplied training demonstrations only",
            "task_ids_in_messages": False,
            "task_ids_in_metadata_for_split_provenance": True,
        },
        "inputs": {
            "journal_root": str(args.journal_root),
            "journal_manifest_sha256": sha256_file(args.journal_root / "SHA256SUMS"),
            "journal_summary_sha256": sha256_file(args.journal_root / "summary.json"),
            "challenges": str(args.challenges),
            "challenges_sha256": sha256_file(args.challenges),
            "builder_sha256": sha256_file(builder_path),
        },
        "split": {
            "method": "sha256(task_id), first validation fraction",
            "validation_fraction": args.validation_fraction,
            "train_task_ids": sorted(train_tasks),
            "validation_task_ids": sorted(validation_tasks),
            "disjoint": train_tasks.isdisjoint(validation_tasks),
        },
        "counts": {
            "source_journal_actions": len(rows),
            "improving_mutations": len(examples),
            "tasks": len(task_ids),
            "train_examples": len(train),
            "train_tasks": len(train_tasks),
            "validation_examples": len(validation),
            "validation_tasks": len(validation_tasks),
            "new_training_pass_examples": sum(
                row["metadata"]["after_verifier"]["passed"] and not row["metadata"]["before_verifier"]["passed"]
                for row in examples
            ),
        },
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    files = [path for path in sorted(args.output_root.rglob("*")) if path.is_file() and path.name != "SHA256SUMS"]
    (args.output_root / "SHA256SUMS").write_text(
        "\n".join(f"{sha256_file(path)}  {path.relative_to(args.output_root)}" for path in files) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest["counts"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
