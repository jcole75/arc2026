#!/usr/bin/env python3
"""Measure whether exact-vs-exact brevity gaps survive safe source normalization."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
from typing import Any


SCHEMA_VERSION = "qwen38-brevity-canonical-gap-v1"
PAIR_SCHEMA = "qwen38-natural-direct-dpo-pairs-v1"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def verify_manifest(root: Path, expected_sha256: str) -> None:
    manifest = root / "SHA256SUMS"
    if sha256_file(manifest) != expected_sha256:
        raise RuntimeError("corpus manifest hash mismatch")
    for line in manifest.read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        relative = relative.removeprefix("*").removeprefix("./")
        path = root / relative
        if not path.is_file() or sha256_file(path) != digest:
            raise RuntimeError(f"corpus file hash mismatch: {relative}")


class _DocstringStripper(ast.NodeTransformer):
    @staticmethod
    def _without_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            return body[1:]
        return body

    def visit_Module(self, node: ast.Module) -> ast.AST:
        self.generic_visit(node)
        node.body = self._without_docstring(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._without_docstring(node.body)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._without_docstring(node.body)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._without_docstring(node.body)
        return node


def canonicalize_source(source: str) -> tuple[str, str]:
    """Strip comments/docstrings and normalize formatting without code rewrites."""

    tree = ast.parse(source)
    tree = _DocstringStripper().visit(tree)
    ast.fix_missing_locations(tree)
    canonical = ast.unparse(tree).rstrip() + "\n"
    structural = ast.dump(tree, annotate_fields=True, include_attributes=False)
    return canonical, sha256_bytes(structural.encode())


def token_count(tokenizer: Any, source: str) -> int:
    return len(tokenizer(source, add_special_tokens=False).input_ids)


def verify_candidate(
    *,
    python: Path,
    verifier: Path,
    runtime_manifest: Path,
    runtime_manifest_sha256: str,
    verifier_sha256: str,
    sandbox_sha256: str,
    data_scripts: Path,
    code: str,
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
) -> dict[str, Any]:
    command = [
        str(python),
        str(verifier),
        "--executor-runtime-manifest",
        str(runtime_manifest),
        "--expected-runtime-manifest-sha256",
        runtime_manifest_sha256,
        "--expected-verifier-sha256",
        verifier_sha256,
        "--expected-sandbox-sha256",
        sandbox_sha256,
        "--timeout",
        "2",
        "--memory-mb",
        "2048",
    ]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(data_scripts), str(verifier.resolve().parent)]
    )
    completed = subprocess.run(
        command,
        input=json.dumps({"code": code, "train": train, "test": test}),
        text=True,
        capture_output=True,
        env=environment,
        check=False,
        timeout=30,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"candidate verifier failed rc={completed.returncode}: {completed.stderr[:1000]}"
        )
    result = json.loads(completed.stdout)
    if result.get("infrastructure_error") or result.get("solved") is not True:
        raise RuntimeError(f"canonical candidate lost exactness: {result}")
    return result


def saving_fraction(shorter: int, longer: int) -> float:
    if longer <= 0:
        raise ValueError("nonpositive reference length")
    return 1.0 - shorter / longer


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "minimum": min(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "maximum": max(values),
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--corpus", type=Path, required=True)
    result.add_argument("--expected-corpus-manifest-sha256", required=True)
    result.add_argument("--challenges", type=Path, required=True)
    result.add_argument("--solutions", type=Path, required=True)
    result.add_argument("--tokenizer", type=Path, required=True)
    result.add_argument("--verifier-python", type=Path, required=True)
    result.add_argument("--verifier", type=Path, required=True)
    result.add_argument("--runtime-manifest", type=Path, required=True)
    result.add_argument("--expected-runtime-manifest-sha256", required=True)
    result.add_argument("--expected-verifier-sha256", required=True)
    result.add_argument("--expected-sandbox-sha256", required=True)
    result.add_argument("--data-scripts", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    verify_manifest(args.corpus, args.expected_corpus_manifest_sha256)
    rows = load_jsonl(args.corpus / "dpo_pairs.jsonl")
    if len(rows) != 29 or len({row["task_id"] for row in rows}) != 20:
        raise RuntimeError("unexpected brevity corpus size")
    if any(
        row.get("format_version") != PAIR_SCHEMA
        or row.get("pair_type") != "natural_shorter_exact_over_longer_exact"
        or row.get("chosen_verification", {}).get("all_exact") is not True
        or row.get("rejected_verification", {}).get("all_exact") is not True
        for row in rows
    ):
        raise RuntimeError("brevity pair contract failed")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    challenges = load_json(args.challenges)
    solutions = load_json(args.solutions)
    output_rows = []
    for index, row in enumerate(rows):
        task_id = str(row["task_id"])
        challenge = challenges[task_id]
        test = [
            {"input": case["input"], "output": expected}
            for case, expected in zip(
                challenge["test"], solutions[task_id], strict=True
            )
        ]
        normalized: dict[str, dict[str, Any]] = {}
        for lane in ("chosen", "rejected"):
            raw = str(row[lane])
            canonical, structural_sha = canonicalize_source(raw)
            verification = verify_candidate(
                python=args.verifier_python,
                verifier=args.verifier,
                runtime_manifest=args.runtime_manifest,
                runtime_manifest_sha256=args.expected_runtime_manifest_sha256,
                verifier_sha256=args.expected_verifier_sha256,
                sandbox_sha256=args.expected_sandbox_sha256,
                data_scripts=args.data_scripts,
                code=canonical,
                train=challenge["train"],
                test=test,
            )
            normalized[lane] = {
                "raw_sha256": sha256_bytes(raw.encode()),
                "raw_chars": len(raw),
                "raw_code_tokens": token_count(tokenizer, raw),
                "recorded_completion_tokens": int(row[f"{lane}_completion_tokens"]),
                "canonical_source": canonical,
                "canonical_sha256": sha256_bytes(canonical.encode()),
                "canonical_structural_sha256": structural_sha,
                "canonical_chars": len(canonical),
                "canonical_code_tokens": token_count(tokenizer, canonical),
                "canonical_verification": verification,
            }
        raw_saving = saving_fraction(
            normalized["chosen"]["raw_code_tokens"],
            normalized["rejected"]["raw_code_tokens"],
        )
        canonical_saving = saving_fraction(
            normalized["chosen"]["canonical_code_tokens"],
            normalized["rejected"]["canonical_code_tokens"],
        )
        output_rows.append(
            {
                "index": index,
                "task_id": task_id,
                "split": row["split"],
                "prompt_sha256": sha256_bytes(str(row["prompt"]).encode()),
                "chosen": normalized["chosen"],
                "rejected": normalized["rejected"],
                "raw_code_token_saving_fraction": raw_saving,
                "canonical_code_token_saving_fraction": canonical_saving,
                "canonical_order": (
                    "chosen_shorter"
                    if canonical_saving > 0
                    else "equal"
                    if canonical_saving == 0
                    else "reversed"
                ),
                "canonical_ast_equivalent": (
                    normalized["chosen"]["canonical_structural_sha256"]
                    == normalized["rejected"]["canonical_structural_sha256"]
                ),
            }
        )
        print(
            json.dumps(
                {
                    "event": "pair_complete",
                    "index": index + 1,
                    "pairs": len(rows),
                    "task_id": task_id,
                    "canonical_saving": canonical_saving,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    raw_savings = [row["raw_code_token_saving_fraction"] for row in output_rows]
    canonical_savings = [
        row["canonical_code_token_saving_fraction"] for row in output_rows
    ]
    median_canonical = statistics.median(canonical_savings)
    if median_canonical >= 0.25:
        decision = "MEANINGFUL_BREVITY_BEHAVIOR_TARGET"
    elif median_canonical < 0.15:
        decision = "SURFACE_FORM_DOMINATED_SKIP_DEDICATED_DPO"
    else:
        decision = "AMBIGUOUS_RUN_STRICT_ABLATION"
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "COMPLETE",
        "decision": decision,
        "counts": {
            "pairs": len(output_rows),
            "tasks": len({row["task_id"] for row in output_rows}),
            "canonical_chosen_shorter": sum(
                row["canonical_order"] == "chosen_shorter" for row in output_rows
            ),
            "canonical_equal": sum(
                row["canonical_order"] == "equal" for row in output_rows
            ),
            "canonical_reversed": sum(
                row["canonical_order"] == "reversed" for row in output_rows
            ),
            "canonical_ast_equivalent": sum(
                row["canonical_ast_equivalent"] for row in output_rows
            ),
            "canonical_verification_failures": 0,
        },
        "raw_code_token_saving_fraction": summarize(raw_savings),
        "canonical_code_token_saving_fraction": summarize(canonical_savings),
        "thresholds": {
            "meaningful_at_or_above": 0.25,
            "surface_form_dominated_below": 0.15,
        },
        "canonicalization": {
            "operations": [
                "parse_python_ast",
                "remove_module_function_class_docstrings",
                "remove_comments_via_ast_unparse",
                "normalize_formatting_via_ast_unparse",
            ],
            "forbidden_operations": [
                "dead_code_elimination",
                "import_reordering",
                "constant_folding",
                "algorithm_rewrite",
            ],
            "every_program_reverified_exact_in_pinned_executor": True,
        },
        "inputs": {
            "corpus_manifest_sha256": args.expected_corpus_manifest_sha256,
            "challenges_sha256": sha256_file(args.challenges),
            "solutions_sha256": sha256_file(args.solutions),
            "tokenizer_json_sha256": sha256_file(args.tokenizer / "tokenizer.json"),
            "runtime_manifest_sha256": args.expected_runtime_manifest_sha256,
            "verifier_sha256": args.expected_verifier_sha256,
            "sandbox_sha256": args.expected_sandbox_sha256,
        },
        "label_safety": {
            "public_arc2_training_only": True,
            "solutions_opened_host_side_for_offline_reverification": True,
            "generation_or_model_invocation": False,
            "evaluation_or_holdout_labels_used": False,
        },
    }
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "pairs.jsonl").open("w") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    (args.output_dir / "COMPLETE").write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "report_sha256": sha256_file(args.output_dir / "report.json"),
            },
            sort_keys=True,
        )
        + "\n"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
