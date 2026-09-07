#!/usr/bin/env python3
"""Build compact SFT rows from reverified canonical exact ARC programs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_qwen38_natural_direct_dpo_pairs import split_for_task  # noqa: E402
from run_arc2_direct_code_screen_v1 import PROMPT_PREFIX, sha256_file  # noqa: E402


SCHEMA = "qwen38-canonical-direct-sft-v2"
SOURCE_SCHEMA = "qwen38-canonical-brevity-redesign-v1"


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def verify_source(root: Path, expected_report_sha256: str) -> dict[str, Any]:
    report_path = root / "report.json"
    if sha256_file(report_path) != expected_report_sha256:
        raise RuntimeError("canonical source report hash mismatch")
    report = json.loads(report_path.read_text())
    if (
        report.get("schema_version") != SOURCE_SCHEMA
        or report.get("status") != "COMPLETE"
        or report.get("counts", {}).get("canonical_exact_candidates") != 82
        or report.get("counts", {}).get("exact_tasks") != 29
        or report.get("counts", {}).get("canonical_verification_failures") != 0
        or report.get("label_safety", {}).get("public_arc2_training_only") is not True
        or report.get("label_safety", {}).get("evaluation_or_holdout_labels_used")
        is not False
    ):
        raise RuntimeError("canonical source report contract failed")
    return report


def verified_candidate(row: dict[str, Any]) -> bool:
    verification = row.get("canonical_verification") or {}
    return (
        verification.get("execution_ok") is True
        and verification.get("solved") is True
        and verification.get("demo_exact") is True
        and verification.get("test_exact") is True
        and verification.get("infrastructure_error") in (None, False)
    )


def build_rows(
    *,
    source_root: Path,
    challenges: dict[str, Any],
    forbidden_task_ids: set[str],
    validation_fraction: float,
    split_seed: int,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    candidates = load_jsonl(source_root / "candidates.jsonl")
    if len(candidates) != 82:
        raise RuntimeError("unexpected canonical candidate count")
    by_task: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for index, row in enumerate(candidates):
        task_id = str(row.get("task_id"))
        source = row.get("canonical_source")
        digest = row.get("canonical_sha256")
        if task_id not in challenges or task_id in forbidden_task_ids:
            raise RuntimeError(f"candidate {index}: task is outside public training")
        if not isinstance(source, str) or not source.endswith("\n"):
            raise RuntimeError(f"candidate {index}: invalid canonical source")
        if sha256_text(source) != digest or not verified_candidate(row):
            raise RuntimeError(f"candidate {index}: canonical verification mismatch")
        by_task[task_id].setdefault(str(digest), row)

    rows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    selection: list[dict[str, Any]] = []
    for task_id, candidates_by_hash in sorted(by_task.items()):
        ordered = sorted(
            candidates_by_hash.values(),
            key=lambda row: (
                int(row["canonical_code_tokens"]),
                int(row["canonical_chars"]),
                str(row["canonical_sha256"]),
            ),
        )
        chosen = ordered[0]
        split = split_for_task(task_id, validation_fraction, split_seed)
        prompt = PROMPT_PREFIX + json.dumps(challenges[task_id], separators=(",", ":"))
        output = {
            "format_version": SCHEMA,
            "task_id": task_id,
            "split": split,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": chosen["canonical_source"]},
            ],
            "code_sha256": chosen["canonical_sha256"],
            "code_chars": chosen["canonical_chars"],
            "canonical_code_tokens": chosen["canonical_code_tokens"],
            "candidate_count": len(ordered),
            "source": {
                "screen": chosen["source_screen"],
                "sample_index": chosen["sample_index"],
                "seed": chosen["seed"],
                "raw_completion_tokens": chosen["raw_completion_tokens"],
                "structural_sha256": chosen["canonical_structural_sha256"],
            },
            "verification": chosen["canonical_verification"],
            "canonicalization": [
                "parse_python_ast",
                "remove_module_function_class_docstrings",
                "remove_comments_via_ast_unparse",
                "normalize_formatting_via_ast_unparse",
            ],
            "label_policy": (
                "public_arc2_training_labels_used_host_side_after_generation_for_selection"
            ),
        }
        rows_by_split[split].append(output)
        selection.append(
            {
                "task_id": task_id,
                "split": split,
                "candidate_count": len(ordered),
                "chosen_sha256": chosen["canonical_sha256"],
                "canonical_code_tokens": chosen["canonical_code_tokens"],
                "canonical_chars": chosen["canonical_chars"],
            }
        )
    if len(selection) != 29:
        raise RuntimeError("unexpected exact task count")
    return rows_by_split, selection


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--canonical-source-root", type=Path, required=True)
    result.add_argument("--expected-source-report-sha256", required=True)
    result.add_argument("--challenges", type=Path, required=True)
    result.add_argument("--forbidden-challenges", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--validation-fraction", type=float, default=0.20)
    result.add_argument("--split-seed", type=int, default=20260901)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if not 0 < args.validation_fraction < 0.5:
        raise ValueError("validation fraction must be in (0,.5)")
    report = verify_source(
        args.canonical_source_root, args.expected_source_report_sha256
    )
    challenges = json.loads(args.challenges.read_text())
    forbidden = set(json.loads(args.forbidden_challenges.read_text()))
    rows_by_split, selection = build_rows(
        source_root=args.canonical_source_root,
        challenges=challenges,
        forbidden_task_ids=forbidden,
        validation_fraction=args.validation_fraction,
        split_seed=args.split_seed,
    )
    args.output_dir.mkdir(parents=True)
    for split, rows in rows_by_split.items():
        with (args.output_dir / f"{split}.jsonl").open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    with (args.output_dir / "selection.jsonl").open("w") as handle:
        for row in selection:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    train_tasks = len(rows_by_split["train"])
    validation_tasks = len(rows_by_split["validation"])
    receipt = {
        "schema_version": SCHEMA,
        "status": "PASS",
        "counts": {
            "source_candidates": 82,
            "exact_tasks": len(selection),
            "train_tasks": train_tasks,
            "validation_tasks": validation_tasks,
        },
        "gate": {"minimum_exact_tasks": 24, "passed": len(selection) >= 24},
        "selection": (
            "fewest reverified canonical code tokens, then characters, then SHA256"
        ),
        "policy": {
            "public_arc2_training_only": True,
            "evaluation_or_holdout_labels_used": False,
            "solutions_deferred_until_after_generation": True,
            "task_disjoint_train_validation": True,
            "assistant_only_loss_required": True,
            "canonicalization_is_behavior_preserving_and_reverified": True,
        },
        "inputs": {
            "canonical_source_report_sha256": args.expected_source_report_sha256,
            "canonical_candidates_sha256": sha256_file(
                args.canonical_source_root / "candidates.jsonl"
            ),
            "challenges_sha256": sha256_file(args.challenges),
            "forbidden_challenges_sha256": sha256_file(args.forbidden_challenges),
            "builder_sha256": sha256_file(Path(__file__)),
            "source_runtime_manifest_sha256": report["inputs"][
                "runtime_manifest_sha256"
            ],
            "source_verifier_sha256": report["inputs"]["verifier_sha256"],
        },
    }
    atomic_json(args.output_dir / "receipt.json", receipt)
    (args.output_dir / "COMPLETE").write_text(
        f"schema_version={SCHEMA}\nstatus=PASS\nexact_tasks={len(selection)}\n"
    )
    manifest = [
        f"{sha256_file(path)}  {path.name}"
        for path in sorted(args.output_dir.iterdir())
        if path.is_file() and path.name != "SHA256SUMS"
    ]
    (args.output_dir / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
