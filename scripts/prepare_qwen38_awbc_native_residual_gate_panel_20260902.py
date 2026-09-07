#!/usr/bin/env python3
"""Prepare or audit a label-safe native-OpenCode AWBC residual panel.

This helper is deliberately a preregistration boundary, not an evaluator.  It
selects task IDs only after a sealed NVARC prediction artifact is supplied and
uses the NVARC-owned slot report to require an actually empty candidate slot.
It never reads a solution file, test-output label, or model response.

The NVARC root must contain these immutable files:

* ``submission.json``: the frozen primary candidates;
* ``slot_report.json``: the host-generated ``classify_nvarc_slots`` report;
* ``NVARC_FREEZE.json``: a receipt with the safety assertions and file hashes;
* ``SHA256SUMS``: checksums covering the three files and the completion marker;
* ``NVARC_PREDICTIONS_COMPLETE``: a non-empty completion marker.

The exact contract is documented in the corresponding experiment plan.  A
missing, mutable, task-mismatched, or label-bearing artifact fails closed.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
from typing import Any


ATTEMPTS = ("attempt_1", "attempt_2")
DEFAULT_MARKER = "NVARC_PREDICTIONS_COMPLETE"
DEFAULT_SALT = "qwen38-opencode-awbc-native-residual-gate8-v1"
FREEZE_RECEIPT = "NVARC_FREEZE.json"
SLOT_REPORT = "slot_report.json"
SUBMISSION = "submission.json"
SUMS = "SHA256SUMS"
FORBIDDEN_SLOT_KEY_PARTS = (
    "answer",
    "gold",
    "label",
    "score",
    "solution",
    "test_output",
)


class FailClosed(RuntimeError):
    """Raised when a required provenance or safety invariant is absent."""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_path(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_sha256(value: Any) -> str:
    """Hash a JSON value without introducing formatting-dependent identity."""

    return sha256_bytes((json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8"))


def load_json(path: Path) -> Any:
    if not path.is_file() or path.is_symlink():
        raise FailClosed(f"required regular JSON file is missing or symlinked: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FailClosed(f"cannot load JSON artifact {path}: {exc}") from exc


def _require_regular(path: Path, description: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise FailClosed(f"{description} must be a regular file: {path}")


def _parse_sha256sums(path: Path) -> dict[str, str]:
    _require_regular(path, "SHA256SUMS")
    entries: dict[str, str] = {}
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or len(fields[0]) != 64:
            raise FailClosed(f"invalid SHA256SUMS line {line_number} in {path}")
        digest, name = fields
        try:
            int(digest, 16)
        except ValueError as exc:
            raise FailClosed(f"invalid SHA256 digest on line {line_number} in {path}") from exc
        name = name.lstrip("*")
        if not name or name in entries:
            raise FailClosed(f"duplicate or empty SHA256SUMS path on line {line_number}")
        entries[name] = digest.lower()
    return entries


def _sum_entry(entries: Mapping[str, str], name: str) -> str:
    candidates = (name, f"./{name}")
    for candidate in candidates:
        if candidate in entries:
            return entries[candidate]
    raise FailClosed(f"SHA256SUMS does not bind required file {name}")


def _verify_bound_file(root: Path, entries: Mapping[str, str], name: str) -> str:
    path = root / name
    _require_regular(path, name)
    actual = sha256_path(path)
    expected = _sum_entry(entries, name)
    if actual != expected:
        raise FailClosed(f"SHA256SUMS mismatch for {name}: expected {expected}, got {actual}")
    return actual


def _assert_no_forbidden_keys(value: Any, *, path: str = "slot_report") -> None:
    """Reject likely label-bearing keys in the NVARC slot report only."""

    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = str(key).lower().replace("-", "_")
            if any(part in normalized for part in FORBIDDEN_SLOT_KEY_PARTS):
                raise FailClosed(f"forbidden label-bearing key {path}.{key}")
            _assert_no_forbidden_keys(child, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_no_forbidden_keys(child, path=f"{path}[{index}]")


def _task_ids_hash(task_ids: list[str]) -> str:
    return sha256_bytes(("\n".join(sorted(task_ids)) + "\n").encode("utf-8"))


def _load_challenges(path: Path) -> dict[str, Any]:
    payload = load_json(path)
    if not isinstance(payload, dict) or not payload:
        raise FailClosed("challenge source must be a non-empty object")
    challenges: dict[str, Any] = {}
    for task_id, task in payload.items():
        if not isinstance(task_id, str) or not task_id:
            raise FailClosed("challenge source contains an invalid task ID")
        if not isinstance(task, Mapping):
            raise FailClosed(f"challenge {task_id} is not an object")
        train = task.get("train")
        test = task.get("test")
        if not isinstance(train, list) or not isinstance(test, list) or not test:
            raise FailClosed(f"challenge {task_id} has malformed train/test lists")
        for index, pair in enumerate(test):
            if not isinstance(pair, Mapping) or set(pair) != {"input"}:
                raise FailClosed(f"challenge {task_id} test row {index} is not prompt-only")
        challenges[task_id] = task
    return challenges


def _load_exclusions(path: Path) -> tuple[set[str], str, dict[str, Any]]:  # noqa: PLR0912
    payload = load_json(path)
    if not isinstance(payload, Mapping):
        raise FailClosed("exclusions manifest must be an object")
    sources = payload.get("sources")
    source_ids: set[str] = set()
    if sources is not None:
        if not isinstance(sources, list) or not sources:
            raise FailClosed("exclusions manifest sources must be a non-empty list")
        for index, source in enumerate(sources):
            if not isinstance(source, Mapping) or not isinstance(source.get("task_ids"), list):
                raise FailClosed(f"exclusions source {index} has no task_ids list")
            for task_id in source["task_ids"]:
                if not isinstance(task_id, str) or not task_id:
                    raise FailClosed(f"exclusions source {index} contains invalid task ID")
                source_ids.add(task_id)
    listed_ids = payload.get("excluded_task_ids")
    if listed_ids is not None:
        if not isinstance(listed_ids, list) or any(not isinstance(item, str) or not item for item in listed_ids):
            raise FailClosed("excluded_task_ids must be a list of non-empty strings")
        listed_set = set(listed_ids)
        if source_ids and listed_set != source_ids:
            raise FailClosed("excluded_task_ids disagrees with the source task IDs")
        source_ids = listed_set
    if not source_ids:
        raise FailClosed("exclusions manifest has no excluded task IDs")
    if payload.get("selection_labels_used") is not False:
        raise FailClosed("exclusions manifest must assert selection_labels_used=false")
    if payload.get("selection_shapes_used") is not False:
        raise FailClosed("exclusions manifest must assert selection_shapes_used=false")
    if payload.get("selection_runtimes_used") is not False:
        raise FailClosed("exclusions manifest must assert selection_runtimes_used=false")
    return source_ids, sha256_path(path), dict(payload)


def _slot_mapping(payload: Any) -> dict[str, Any]:
    if isinstance(payload, Mapping) and isinstance(payload.get("slots"), Mapping):
        payload = payload["slots"]
    if not isinstance(payload, Mapping) or not payload:
        raise FailClosed("slot_report.json must contain a non-empty slots object")
    return {str(task_id): rows for task_id, rows in payload.items()}


def _load_nvarc_freeze(  # noqa: PLR0912
    root: Path,
    challenges: Mapping[str, Any],
    *,
    complete_marker: str,
) -> dict[str, Any]:
    if not root.is_dir() or root.is_symlink():
        raise FailClosed(f"NVARC root is missing or symlinked: {root}")
    marker = root / complete_marker
    _require_regular(marker, "NVARC completion marker")
    if not marker.read_bytes().strip():
        raise FailClosed("NVARC completion marker is empty")
    sums = root / SUMS
    entries = _parse_sha256sums(sums)
    submission_path = root / SUBMISSION
    slot_path = root / SLOT_REPORT
    receipt_path = root / FREEZE_RECEIPT
    submission_sha = _verify_bound_file(root, entries, SUBMISSION)
    slot_sha = _verify_bound_file(root, entries, SLOT_REPORT)
    receipt_sha = _verify_bound_file(root, entries, FREEZE_RECEIPT)
    marker_sha = _verify_bound_file(root, entries, complete_marker)
    sums_sha = sha256_path(sums)

    receipt = load_json(receipt_path)
    if not isinstance(receipt, Mapping) or receipt.get("status") != "frozen":
        raise FailClosed("NVARC_FREEZE.json must have status=frozen")
    assertions = {
        "labels_used_for_generation": False,
        "test_inputs_executed": False,
        "execution_feedback_to_model": False,
        "solutions_available_to_generation": False,
    }
    for key, expected in assertions.items():
        if receipt.get(key) is not expected:
            raise FailClosed(f"NVARC_FREEZE.json must assert {key}={expected}")
    if receipt.get("submission_path") != SUBMISSION or receipt.get("slot_report_path") != SLOT_REPORT:
        raise FailClosed("NVARC_FREEZE.json has unexpected submission/slot-report paths")
    if receipt.get("submission_sha256") != submission_sha or receipt.get("slot_report_sha256") != slot_sha:
        raise FailClosed("NVARC_FREEZE.json does not bind submission and slot-report hashes")
    # ``SHA256SUMS`` covers this receipt, so putting its own digest in the
    # receipt would create an impossible circular checksum.  The sums file is
    # itself retained and its digest is carried forward in the panel manifest.
    if "sha256sums_sha256" in receipt and receipt.get("sha256sums_sha256") != sums_sha:
        raise FailClosed("NVARC_FREEZE.json has a stale SHA256SUMS digest")
    if receipt.get("completion_marker") != complete_marker or receipt.get("completion_marker_sha256") != marker_sha:
        raise FailClosed("NVARC_FREEZE.json does not bind the completion marker")
    task_ids = receipt.get("task_ids")
    if not isinstance(task_ids, list) or any(not isinstance(item, str) for item in task_ids):
        raise FailClosed("NVARC_FREEZE.json task_ids must be a list of strings")
    task_ids = list(dict.fromkeys(task_ids))
    if receipt.get("task_ids_sha256") != _task_ids_hash(task_ids):
        raise FailClosed("NVARC_FREEZE.json task_ids hash does not match")

    submission = load_json(submission_path)
    slots = _slot_mapping(load_json(slot_path))
    if not isinstance(submission, Mapping) or not submission:
        raise FailClosed("NVARC submission must be a non-empty object")
    submission_ids = {str(task_id) for task_id in submission}
    if submission_ids != set(slots):
        raise FailClosed("NVARC submission and slot report task sets differ")
    if set(task_ids) != submission_ids:
        raise FailClosed("NVARC_FREEZE task_ids do not match submission task IDs")
    if not submission_ids <= set(challenges):
        raise FailClosed("NVARC contains task IDs absent from the challenge source")
    _assert_no_forbidden_keys(load_json(slot_path))

    residual: dict[str, list[int]] = {}
    for task_id, task in challenges.items():
        if task_id not in submission_ids:
            continue
        rows = submission[task_id]
        report_rows = slots[task_id]
        if not isinstance(rows, list) or len(rows) != len(task["test"]):
            raise FailClosed(f"NVARC submission query count mismatch for {task_id}")
        if not isinstance(report_rows, list) or len(report_rows) != len(rows):
            raise FailClosed(f"NVARC slot-report query count mismatch for {task_id}")
        residual_indices: list[int] = []
        for index, row in enumerate(report_rows):
            if not isinstance(row, Mapping) or not isinstance(row.get("empty"), list):
                raise FailClosed(f"NVARC slot report row {task_id}:{index} lacks empty list")
            empty = set(row["empty"])
            if not empty <= set(ATTEMPTS):
                raise FailClosed(f"NVARC slot report has an unknown attempt for {task_id}:{index}")
            if empty:
                residual_indices.append(index)
        if residual_indices:
            residual[task_id] = residual_indices

    return {
        "root": str(root),
        "submission_sha256": submission_sha,
        "slot_report_sha256": slot_sha,
        "freeze_receipt_sha256": receipt_sha,
        "sha256sums_sha256": sums_sha,
        "completion_marker": complete_marker,
        "completion_marker_sha256": marker_sha,
        "task_ids": sorted(submission_ids),
        "task_ids_sha256": _task_ids_hash(sorted(submission_ids)),
        "residual_task_ids": sorted(residual),
        "residual_slots": residual,
        "receipt": dict(receipt),
    }


def _selection_key(salt: str, task_id: str) -> str:
    return sha256_bytes(f"{salt}:{task_id}".encode())


def select_residual_panel(
    challenges: Mapping[str, Any],
    nvarc_freeze: Mapping[str, Any],
    excluded_task_ids: set[str],
    *,
    salt: str = DEFAULT_SALT,
    panel_size: int = 8,
    exclusions_sha256: str,
    challenges_sha256: str,
) -> dict[str, Any]:
    """Return a deterministic panel manifest without loading labels."""

    if panel_size <= 0:
        raise FailClosed("panel size must be positive")
    residual_ids = set(nvarc_freeze.get("residual_task_ids") or [])
    pool = sorted(set(challenges) & set(nvarc_freeze.get("task_ids") or []))
    eligible = [task_id for task_id in pool if task_id in residual_ids and task_id not in excluded_task_ids]
    ranked = sorted(eligible, key=lambda task_id: (_selection_key(salt, task_id), task_id))
    if len(ranked) < panel_size:
        raise FailClosed(f"only {len(ranked)} disjoint NVARC-residual tasks are eligible; need {panel_size}")
    selected = ranked[:panel_size]
    return {
        "schema_version": "qwen38-opencode-awbc-native-residual-gate-panel-v1",
        "status": "frozen_before_generation",
        "scope": "Eight task-disjoint public-training NVARC-residual tasks for native OpenCode AWBC transfer.",
        "selection": {
            "method": "ascending SHA256(UTF8(salt + ':' + task_id)); task_id tie-break",
            "salt": salt,
            "selection_features": ["task_id", "nvarc_empty_slot_presence"],
            "solution_labels_used": False,
            "test_shapes_used": False,
            "runtimes_used": False,
            "scores_used": False,
            "panel_size": panel_size,
            "source_pool_task_count": len(pool),
            "residual_pool_task_count": len(residual_ids & set(pool)),
            "excluded_task_count": len(excluded_task_ids),
        },
        "challenge_source": {
            "sha256": challenges_sha256,
            "task_count": len(challenges),
            "selection_task_ids_sha256": _task_ids_hash(pool),
        },
        "exclusions": {
            "manifest_sha256": exclusions_sha256,
            "task_ids_sha256": _task_ids_hash(sorted(excluded_task_ids)),
        },
        "nvarc_freeze": {
            "root": nvarc_freeze["root"],
            "submission_sha256": nvarc_freeze["submission_sha256"],
            "slot_report_sha256": nvarc_freeze["slot_report_sha256"],
            "freeze_receipt_sha256": nvarc_freeze["freeze_receipt_sha256"],
            "sha256sums_sha256": nvarc_freeze["sha256sums_sha256"],
            "task_ids_sha256": nvarc_freeze["task_ids_sha256"],
            "completion_marker": nvarc_freeze["completion_marker"],
            "completion_marker_sha256": nvarc_freeze["completion_marker_sha256"],
        },
        "selected": [
            {
                "rank": rank,
                "task_id": task_id,
                "selection_key_sha256": _selection_key(salt, task_id),
                "nvarc_empty_test_indices": list(nvarc_freeze["residual_slots"][task_id]),
            }
            for rank, task_id in enumerate(selected, 1)
        ],
        "task_ids": selected,
        "task_ids_sha256": _task_ids_hash(selected),
        "generation_boundary": {
            "native_opencode_required": True,
            "direct_vllm_proposal_calls_are_evidence": False,
            "test_inputs_in_agent_workspace": False,
            "test_inputs_in_model_prompt": True,
            "test_outputs_in_model_messages": False,
            "test_execution": "host-side only after the model session freezes",
            "solution_labels_to_generation_or_adaptation": False,
        },
    }


def audit_panel(
    panel_path: Path,
    challenges_path: Path,
    nvarc_root: Path,
    exclusions_path: Path,
    *,
    complete_marker: str = DEFAULT_MARKER,
) -> dict[str, Any]:
    """Recompute and compare a panel against current sealed inputs."""

    panel = load_json(panel_path)
    if not isinstance(panel, Mapping) or panel.get("status") != "frozen_before_generation":
        raise FailClosed("panel must have status=frozen_before_generation")
    challenges = _load_challenges(challenges_path)
    excluded, exclusions_sha, _ = _load_exclusions(exclusions_path)
    nvarc = _load_nvarc_freeze(nvarc_root, challenges, complete_marker=complete_marker)
    expected = select_residual_panel(
        challenges,
        nvarc,
        excluded,
        salt=str(panel.get("selection", {}).get("salt") or ""),
        panel_size=int(panel.get("selection", {}).get("panel_size") or 0),
        exclusions_sha256=exclusions_sha,
        challenges_sha256=sha256_path(challenges_path),
    )
    if dict(panel) != expected:
        raise FailClosed("panel does not match deterministic selection from sealed inputs")
    return {
        "status": "PASS",
        "panel_sha256": sha256_path(panel_path),
        "panel_task_count": len(expected["task_ids"]),
        "nvarc_submission_sha256": nvarc["submission_sha256"],
        "nvarc_slot_report_sha256": nvarc["slot_report_sha256"],
        "exclusions_sha256": exclusions_sha,
    }


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--nvarc-root", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit-panel", type=Path)
    parser.add_argument("--panel-size", type=int, default=8)
    parser.add_argument("--salt", default=DEFAULT_SALT)
    parser.add_argument("--complete-marker", default=DEFAULT_MARKER)
    args = parser.parse_args(argv)
    if (args.output is None) == (args.audit_panel is None):
        parser.error("supply exactly one of --output or --audit-panel")
    try:
        if args.audit_panel is not None:
            result = audit_panel(
                args.audit_panel,
                args.challenges,
                args.nvarc_root,
                args.exclusions,
                complete_marker=args.complete_marker,
            )
        else:
            challenges = _load_challenges(args.challenges)
            excluded, exclusions_sha, _ = _load_exclusions(args.exclusions)
            nvarc = _load_nvarc_freeze(
                args.nvarc_root,
                challenges,
                complete_marker=args.complete_marker,
            )
            panel = select_residual_panel(
                challenges,
                nvarc,
                excluded,
                salt=args.salt,
                panel_size=args.panel_size,
                exclusions_sha256=exclusions_sha,
                challenges_sha256=sha256_path(args.challenges),
            )
            if args.output.exists():
                raise FailClosed(f"refusing to overwrite existing panel: {args.output}")
            _atomic_write_json(args.output, panel)
            result = {
                "status": "PASS",
                "panel_path": str(args.output),
                "panel_sha256": sha256_path(args.output),
                "panel_task_count": len(panel["task_ids"]),
                "task_ids": panel["task_ids"],
            }
    except FailClosed as exc:
        print(f"FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
