#!/usr/bin/env python3
"""Fail closed when a TTT/RL checkpoint cohort does not match its AIRV cohort.

The augmentation count is intentionally excluded from cohort identity: TTT
normally uses the canonical (aug0) support rows with dynamic online
augmentation, while AIRV uses deterministically materialized views.  The
underlying task groups, counts, and source-file hashes must still be identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


MANIFEST_NAME = "eval_suite_manifest.json"


class LineageMismatch(ValueError):
    """Raised when adaptation and evaluation do not cover the same cohort."""


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _manifest_for_data_root(data_root: Path) -> Path:
    manifest = data_root / MANIFEST_NAME
    if not manifest.is_file():
        raise FileNotFoundError(
            f"missing {MANIFEST_NAME} for declared data root: {data_root}"
        )
    return manifest


def _source_hashes(manifest: dict[str, Any]) -> dict[str, str]:
    sources = manifest.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise ValueError("suite manifest has no source provenance")
    hashes: dict[str, str] = {}
    for name, record in sources.items():
        if not isinstance(record, dict) or not record.get("sha256"):
            raise ValueError(f"suite source {name!r} has no sha256")
        hashes[str(name)] = str(record["sha256"])
    return hashes


def cohort_contract(manifest_path: Path) -> dict[str, Any]:
    """Return the augmentation-independent identity of an ARC suite."""
    manifest = _read_json(manifest_path)
    groups = manifest.get("task_groups")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("suite manifest has no task_groups")
    contract = {
        "version": manifest.get("version"),
        "task_groups": groups,
        "sources_sha256": _source_hashes(manifest),
    }
    canonical = json.dumps(contract, sort_keys=True, separators=(",", ":"))
    contract["fingerprint_sha256"] = hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()
    return contract


def _find_finetune_report(checkpoint: Path) -> Path | None:
    """Find the report adjacent to an adaptation checkpoint."""
    current = checkpoint if checkpoint.is_dir() else checkpoint.parent
    # A checkpoint is normally <arm>/step_N.  Keep the search deliberately
    # shallow so an unrelated report higher in a run tree cannot be accepted.
    for directory in (current, current.parent):
        candidate = directory / "finetune_report.json"
        if candidate.is_file():
            return candidate
    return None


def _finetune_data_roots(report_path: Path) -> list[Path]:
    report = _read_json(report_path)
    try:
        roots = report["adaptation"]["config"]["data_paths"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"finetune report has no adaptation.config.data_paths: {report_path}"
        ) from exc
    if not isinstance(roots, list) or not roots:
        raise ValueError(f"finetune report declares no data paths: {report_path}")
    return [Path(item) for item in roots]


def _resolve_training_evidence(
    training_artifact: Path,
) -> tuple[list[tuple[str, Path]], Path]:
    """Return every declared training root and the authoritative TTT report."""
    payload = _read_json(training_artifact)
    if "adaptation" in payload:
        report = training_artifact
        evidence = [("ttt", root) for root in _finetune_data_roots(report)]
        return evidence, report

    if "data_path" not in payload or "load_checkpoint" not in payload:
        raise ValueError(
            "training artifact must be finetune_report.json or an RL rl_run.json"
        )
    evidence = [("rl", Path(payload["data_path"]))]
    report = _find_finetune_report(Path(payload["load_checkpoint"]))
    if report is None:
        raise FileNotFoundError(
            "RL source checkpoint has no adjacent finetune_report.json; "
            "refusing to infer its TTT cohort"
        )
    evidence.extend(("ttt", root) for root in _finetune_data_roots(report))
    return evidence, report


def audit_ttt_eval_lineage(
    *, training_artifact: Path, eval_data_root: Path
) -> dict[str, Any]:
    """Prove that TTT, optional RL, and AIRV use one exact task cohort."""
    eval_manifest = _manifest_for_data_root(eval_data_root)
    expected = cohort_contract(eval_manifest)
    evidence, report = _resolve_training_evidence(training_artifact)
    checked: list[dict[str, Any]] = []
    for role, root in evidence:
        manifest = _manifest_for_data_root(root)
        actual = cohort_contract(manifest)
        if actual["fingerprint_sha256"] != expected["fingerprint_sha256"]:
            raise LineageMismatch(
                f"{role.upper()} cohort does not match AIRV cohort: "
                f"{root} ({actual['fingerprint_sha256']}) != "
                f"{eval_data_root} ({expected['fingerprint_sha256']}); "
                f"training_groups={actual['task_groups']!r}; "
                f"eval_groups={expected['task_groups']!r}"
            )
        checked.append(
            {
                "role": role,
                "data_root": str(root),
                "manifest": str(manifest),
                "num_aug": _read_json(manifest).get("num_aug"),
                "cohort_fingerprint_sha256": actual["fingerprint_sha256"],
            }
        )
    return {
        "status": "pass",
        "rule": "exact task cohort; augmentation count may differ",
        "training_artifact": str(training_artifact),
        "finetune_report": str(report),
        "evaluation_data_root": str(eval_data_root),
        "evaluation_manifest": str(eval_manifest),
        "cohort_fingerprint_sha256": expected["fingerprint_sha256"],
        "task_groups": expected["task_groups"],
        "checked_training_data": checked,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-artifact", type=Path, required=True)
    parser.add_argument("--eval-data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit_ttt_eval_lineage(
        training_artifact=args.training_artifact,
        eval_data_root=args.eval_data_root,
    )
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
