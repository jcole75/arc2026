#!/usr/bin/env python3
"""Sweep legacy CodeT5 prefix-consistency policies from a saved eval report.

The report must contain ``vote_metadata.sample_metadata[*].samples`` emitted by
the legacy-output sidecar.  No model inference is performed by this script.
Results are diagnostic/oracle-on-the-provided-split unless policy selection is
done on a separate validation split.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modules.legacy_output_metadata import extract_legacy_output_metadata  # noqa: E402


CHECKS = ("size_body", "height", "width", "palette_order", "palette_set", "rectangular")


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _vote_metadata(report: dict[str, Any]) -> dict[str, Any]:
    direct = report.get("vote_metadata")
    if isinstance(direct, dict):
        return direct
    scoring = report.get("scoring_results")
    if isinstance(scoring, dict) and isinstance(scoring.get("vote_metadata"), dict):
        return scoring["vote_metadata"]
    raise ValueError("Report has no vote_metadata or scoring_results.vote_metadata")


def _grid_key(grid: Any) -> str:
    return json.dumps(grid, separators=(",", ":"))


def _parse_grid_key(value: str) -> Any:
    try:
        return json.loads(value)
    except Exception:
        return ast.literal_eval(value)


def _solution_items(raw: Any) -> list[Any]:
    if isinstance(raw, dict) and isinstance(raw.get("test"), list):
        return raw["test"]
    return raw if isinstance(raw, list) else []


def _task_parts(task_key: str) -> tuple[str, int]:
    base, sep, suffix = task_key.rpartition("_")
    if sep and suffix.isdigit():
        return base, int(suffix)
    return task_key, 0


def _sample_sidecars(metadata: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(metadata, dict):
        return []
    sidecars: list[dict[str, Any]] = []
    direct = metadata.get("legacy_output_metadata")
    if isinstance(direct, dict):
        sidecars.append(direct)
    for sample in metadata.get("samples") or []:
        if not isinstance(sample, dict):
            continue
        sidecar = sample.get("legacy_output_metadata")
        if isinstance(sidecar, dict):
            sidecars.append(sidecar)
        elif isinstance(sample.get("raw_text"), str):
            sidecars.append(extract_legacy_output_metadata(sample["raw_text"]))
    return sidecars


def _sample_confidences(metadata: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(metadata, dict):
        return []
    values: list[dict[str, Any]] = []
    direct = metadata.get("legacy_output_token_confidence")
    if isinstance(direct, dict):
        values.append(direct)
    for sample in metadata.get("samples") or []:
        if not isinstance(sample, dict):
            continue
        confidence = sample.get("legacy_output_token_confidence")
        if isinstance(confidence, dict):
            values.append(confidence)
    return values


def _mean_present(values: list[Any]) -> float:
    present = []
    for value in values:
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            present.append(number)
    return sum(present) / len(present) if present else 0.0


def _features(metadata: dict[str, Any] | None) -> dict[str, float]:
    sidecars = _sample_sidecars(metadata)
    confidences = _sample_confidences(metadata)
    if not sidecars:
        values = {"available": 0.0, "strict": 0.0, "match": 0.0, **{name: 0.0 for name in CHECKS}}
    else:
        valid = [item for item in sidecars if item.get("parse_ok")]
        denom = float(len(sidecars))
        values = {
            "available": len(valid) / denom,
            "strict": sum(bool(item.get("strict_match")) for item in sidecars) / denom,
            "match": sum(float(item.get("match_fraction") or 0.0) for item in sidecars) / denom,
        }
        for name in CHECKS:
            values[name] = sum(bool((item.get("checks") or {}).get(name)) for item in sidecars) / denom
    values["confidence_available"] = (
        sum(bool(item.get("available")) for item in confidences) / len(confidences)
        if confidences
        else 0.0
    )
    values["confidence_alignment"] = (
        sum(bool(item.get("alignment_ok")) for item in confidences) / len(confidences)
        if confidences
        else 0.0
    )
    values["sequence_score"] = _mean_present([item.get("sequence_score") for item in confidences])
    region_metrics = {
        "all_avg_logprob": ("all", "avg_logprob"),
        "prefix_avg_logprob": ("prefix", "avg_logprob"),
        "prefix_min_logprob": ("prefix", "min_logprob"),
        "prefix_p10_logprob": ("prefix", "p10_logprob"),
        "body_avg_logprob": ("body", "avg_logprob"),
        "body_min_logprob": ("body", "min_logprob"),
        "body_p10_logprob": ("body", "p10_logprob"),
        "height_avg_logprob": ("height", "avg_logprob"),
        "width_avg_logprob": ("width", "avg_logprob"),
        "palette_avg_logprob": ("palette", "avg_logprob"),
    }
    for feature_name, (region_name, metric_name) in region_metrics.items():
        values[feature_name] = _mean_present(
            [((item.get("regions") or {}).get(region_name) or {}).get(metric_name) for item in confidences]
        )
    values["prefix_minus_body_logprob"] = _mean_present(
        [item.get("prefix_minus_body_avg_logprob") for item in confidences]
    )
    return values


def _policies() -> list[dict[str, Any]]:
    policies: list[dict[str, Any]] = [{"name": "votes", "weights": {}, "hard": "none"}]
    strengths = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    families = {
        "strict": {"strict": 1.0},
        "match": {"match": 1.0},
        "dimensions": {"size_body": 0.5, "height": 1.0, "width": 1.0, "rectangular": 0.5},
        "palette": {"palette_order": 1.0, "palette_set": 0.5},
        "all": {
            "size_body": 0.5,
            "height": 1.0,
            "width": 1.0,
            "rectangular": 0.5,
            "palette_order": 1.0,
            "palette_set": 0.5,
        },
        "sequence_conf": {"sequence_score": 1.0},
        "prefix_conf": {"prefix_avg_logprob": 1.0},
        "prefix_floor": {"prefix_p10_logprob": 1.0},
        "body_conf": {"body_avg_logprob": 1.0},
        "all_token_conf": {"all_avg_logprob": 1.0},
        "confidence_combo": {
            "sequence_score": 0.5,
            "prefix_avg_logprob": 1.0,
            "prefix_p10_logprob": 0.5,
            "body_avg_logprob": 0.5,
            "confidence_alignment": 0.25,
        },
        "metadata_confidence_combo": {
            "strict": 0.5,
            "height": 0.5,
            "width": 0.5,
            "palette_order": 0.25,
            "prefix_avg_logprob": 1.0,
            "prefix_p10_logprob": 0.5,
            "sequence_score": 0.5,
        },
    }
    for family, base_weights in families.items():
        for strength in strengths:
            policies.append(
                {
                    "name": f"{family}_w{strength:g}",
                    "weights": {name: strength * weight for name, weight in base_weights.items()},
                    "hard": "none",
                }
            )
    for hard in ("any_strict", "majority_strict", "all_strict"):
        policies.append({"name": hard, "weights": {"strict": 1.0}, "hard": hard})
    return policies


def _candidate_score(candidate: dict[str, Any], policy: dict[str, Any]) -> float:
    # log1p prevents a large vote count from completely drowning a metadata
    # signal while preserving the ordinary vote ordering at weight zero.
    score = math.log1p(float(candidate["votes"]))
    features = candidate["features"]
    for name, weight in (policy.get("weights") or {}).items():
        score += float(weight) * float(features.get(name, 0.0))
    return score


def _passes_hard(candidate: dict[str, Any], hard: str) -> bool:
    strict = float(candidate["features"].get("strict", 0.0))
    available = float(candidate["features"].get("available", 0.0))
    if hard == "any_strict":
        return strict > 0.0
    if hard == "majority_strict":
        return available > 0.0 and strict >= 0.5
    if hard == "all_strict":
        return available > 0.0 and strict >= 1.0
    return True


def _records(report: dict[str, Any], solutions: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for task_key, vote in _vote_metadata(report).items():
        if not isinstance(vote, dict):
            continue
        challenge_id, item_index = _task_parts(task_key)
        outputs = _solution_items(solutions.get(challenge_id))
        if item_index >= len(outputs):
            continue
        vote_counts = vote.get("vote_counts") or {}
        sample_metadata = vote.get("sample_metadata") or {}
        candidates = []
        for order, grid in enumerate(vote.get("all_unique_grids") or []):
            old_key = str(grid)
            compact_key = _grid_key(grid)
            metadata = sample_metadata.get(old_key) or sample_metadata.get(compact_key)
            candidates.append(
                {
                    "grid": grid,
                    "key": compact_key,
                    "order": order,
                    "votes": int(vote_counts.get(old_key, vote_counts.get(compact_key, 0)) or 0),
                    "features": _features(metadata),
                }
            )
        if candidates:
            records.append(
                {
                    "task_key": task_key,
                    "challenge_id": challenge_id,
                    "item_index": item_index,
                    "item_weight": 1.0 / max(1, len(outputs)),
                    "correct": outputs[item_index],
                    "candidates": candidates,
                }
            )
    return records


def _evaluate(records: list[dict[str, Any]], policy: dict[str, Any]) -> dict[str, Any]:
    challenge_count = max(1, len({record["challenge_id"] for record in records}))
    top1 = top2 = topmax = 0.0
    retained_correct = generated_correct = retained_total = available_total = strict_total = 0
    selected: dict[str, list[str]] = {}
    for record in records:
        candidates = record["candidates"]
        available_total += sum(candidate["features"]["available"] > 0 for candidate in candidates)
        strict_total += sum(candidate["features"]["strict"] > 0 for candidate in candidates)
        hard = str(policy.get("hard") or "none")
        eligible = [candidate for candidate in candidates if _passes_hard(candidate, hard)]
        if not eligible:
            eligible = candidates
        retained_total += len(eligible)
        correct_key = _grid_key(record["correct"])
        correct_was_generated = any(candidate["key"] == correct_key for candidate in candidates)
        generated_correct += correct_was_generated
        if correct_was_generated:
            retained_correct += any(candidate["key"] == correct_key for candidate in eligible)
        ranked = sorted(
            eligible,
            key=lambda candidate: (_candidate_score(candidate, policy), -candidate["order"]),
            reverse=True,
        )
        selected[record["task_key"]] = [candidate["key"] for candidate in ranked[:2]]
        weight = float(record["item_weight"])
        top1 += weight * bool(ranked and ranked[0]["key"] == correct_key)
        top2 += weight * bool(any(candidate["key"] == correct_key for candidate in ranked[:2]))
        topmax += weight * bool(any(candidate["key"] == correct_key for candidate in candidates))
    return {
        "name": policy["name"],
        "top1": top1 / challenge_count,
        "top2": top2 / challenge_count,
        "topmax": topmax / challenge_count,
        "correct_retention": retained_correct / max(1, generated_correct),
        "generated_correct_items": generated_correct,
        "mean_retained_candidates": retained_total / max(1, len(records)),
        "metadata_available_candidates": available_total,
        "strict_candidates": strict_total,
        "policy": policy,
        "selected": selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--solutions", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    report = _load(args.report)
    solutions = _load(args.solutions)
    records = _records(report, solutions)
    results = [_evaluate(records, policy) for policy in _policies()]
    results.sort(key=lambda item: (item["top2"], item["top1"], item["correct_retention"]), reverse=True)
    payload = {
        "report": str(args.report),
        "solutions": str(args.solutions),
        "records": len(records),
        "note": "Diagnostic same-split sweep; select policy on held-out data before deployment.",
        "results": results,
    }
    print(json.dumps({**payload, "results": results[: max(1, args.top)]}, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
