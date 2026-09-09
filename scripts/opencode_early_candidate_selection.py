#!/usr/bin/env python3
"""Label-safe deterministic selection of early ARC answer candidates.

This module deliberately knows nothing about query solutions, correctness,
scores, or model prompts.  It ranks task-level candidates using only source
identity, training-fit counts, an observation ordinal, and the candidate
predictions themselves.  A caller may use the selected candidates to build a
submission, while a separate host-only scorer measures that submission.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
import re
from typing import Any


SCHEMA_VERSION = "opencode-early-candidate-selection-v1"
SOURCE_SHA_RE = re.compile(r"^[0-9a-f]{64}$")

_CANDIDATE_KEYS = frozenset({
    "candidate_id",
    "task_id",
    "source_sha256",
    "source_state",
    "snapshot_ordinal",
    "observed_unix",
    "training_metrics",
    "predictions",
})
_METRIC_KEYS = frozenset({
    "exact_pairs",
    "pair_count",
    "cell_correct",
    "cell_count",
})
_PREDICTION_KEYS = frozenset({"test_index", "grid"})


class CandidateSchemaError(ValueError):
    """A candidate contains data outside the label-safe selection schema."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CandidateSchemaError(f"{label} must be an object")
    return value


def _require_exact_keys(value: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    keys = {str(key) for key in value}
    unknown = sorted(keys - allowed)
    missing = sorted(allowed - keys)
    if unknown:
        # This is intentional: a caller cannot smuggle query correctness or a
        # gold label into a structure that the selector silently ignores.
        raise CandidateSchemaError(f"{label} has unknown fields: {unknown}")
    if missing:
        raise CandidateSchemaError(f"{label} is missing fields: {missing}")


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CandidateSchemaError(f"{label} must be a non-negative integer")
    return value


def _finite_nonnegative_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CandidateSchemaError(f"{label} must be a finite non-negative number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise CandidateSchemaError(f"{label} must be a finite non-negative number")
    return result


def _grid(value: Any, label: str) -> tuple[tuple[int, ...], ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value or not all(isinstance(row, list) for row in value):
        raise CandidateSchemaError(f"{label} must be null or a non-empty rectangular grid")
    width = len(value[0])
    if width <= 0:
        raise CandidateSchemaError(f"{label} must be a non-empty rectangular grid")
    rows: list[tuple[int, ...]] = []
    for row_index, row in enumerate(value):
        if len(row) != width:
            raise CandidateSchemaError(f"{label} is ragged at row {row_index}")
        converted: list[int] = []
        for col_index, cell in enumerate(row):
            if isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 9:
                raise CandidateSchemaError(
                    f"{label}[{row_index}][{col_index}] must be an ARC color integer"
                )
            converted.append(cell)
        rows.append(tuple(converted))
    return tuple(rows)


@dataclass(frozen=True)
class TrainingMetrics:
    """Training-only fit counts; no query labels or correctness are accepted."""

    exact_pairs: int
    pair_count: int
    cell_correct: int
    cell_count: int

    @property
    def pair_rate(self) -> Fraction:
        return Fraction(self.exact_pairs, self.pair_count)

    @property
    def cell_rate(self) -> Fraction:
        return Fraction(self.cell_correct, self.cell_count)


@dataclass(frozen=True)
class QueryPrediction:
    test_index: int
    grid: tuple[tuple[int, ...], ...] | None


@dataclass(frozen=True)
class EarlyCandidate:
    """One source-consistent task candidate.

    Every query prediction in a candidate comes from the same source hash.
    Selection never combines slots from different ``EarlyCandidate`` objects.
    """

    candidate_id: str
    task_id: str
    source_sha256: str
    source_state: str
    snapshot_ordinal: int
    observed_unix: float
    training_metrics: TrainingMetrics
    predictions: tuple[QueryPrediction, ...]

    def prediction_map(self) -> dict[int, tuple[tuple[int, ...], ...] | None]:
        return {prediction.test_index: prediction.grid for prediction in self.predictions}

    def complete_for(self, expected_test_indices: Sequence[int]) -> bool:
        expected = tuple(expected_test_indices)
        values = self.prediction_map()
        return set(values) == set(expected) and all(values[index] is not None for index in expected)

    def coverage_for(self, expected_test_indices: Sequence[int]) -> int:
        values = self.prediction_map()
        return sum(1 for index in expected_test_indices if values.get(index) is not None)

    def prediction_fingerprint(self, expected_test_indices: Sequence[int]) -> str:
        values = self.prediction_map()
        payload = [
            {"test_index": int(index), "grid": values.get(index)}
            for index in expected_test_indices
        ]
        return hashlib.sha256(_canonical_json(payload)).hexdigest()

    def label_safe_record(self) -> dict[str, Any]:
        """Return a JSON-safe record containing only selection inputs."""
        return {
            "candidate_id": self.candidate_id,
            "task_id": self.task_id,
            "source_sha256": self.source_sha256,
            "source_state": self.source_state,
            "snapshot_ordinal": self.snapshot_ordinal,
            "observed_unix": self.observed_unix,
            "training_metrics": {
                "exact_pairs": self.training_metrics.exact_pairs,
                "pair_count": self.training_metrics.pair_count,
                "cell_correct": self.training_metrics.cell_correct,
                "cell_count": self.training_metrics.cell_count,
            },
            "predictions": [
                {
                    "test_index": prediction.test_index,
                    "grid": (
                        [list(row) for row in prediction.grid]
                        if prediction.grid is not None else None
                    ),
                }
                for prediction in self.predictions
            ],
        }


@dataclass(frozen=True)
class SelectionResult:
    """A deterministic top-two selection for one task."""

    task_id: str
    expected_test_indices: tuple[int, ...]
    selection_pool: str
    ranked_candidate_ids: tuple[str, ...]
    selected: tuple[EarlyCandidate, ...]
    complete_candidate_ids: tuple[str, ...]

    def label_safe_manifest(self) -> dict[str, Any]:
        """Describe selection without publishing a score or a correctness field."""
        return {
            "schema_version": SCHEMA_VERSION,
            "task_id": self.task_id,
            "expected_test_indices": list(self.expected_test_indices),
            "selection_pool": self.selection_pool,
            "ranked_candidate_ids": list(self.ranked_candidate_ids),
            "selected_candidate_ids": [candidate.candidate_id for candidate in self.selected],
            "selected_source_sha256": [candidate.source_sha256 for candidate in self.selected],
            "selected_prediction_fingerprints": [
                candidate.prediction_fingerprint(self.expected_test_indices)
                for candidate in self.selected
            ],
            "selection_uses_query_labels": False,
            "selection_uses_query_correctness": False,
        }


def parse_candidate(raw: Mapping[str, Any]) -> EarlyCandidate:
    """Validate and normalize one candidate under the closed label-safe schema."""
    value = _require_mapping(raw, "candidate")
    _require_exact_keys(value, _CANDIDATE_KEYS, "candidate")
    candidate_id = value["candidate_id"]
    task_id = value["task_id"]
    source_sha256 = value["source_sha256"]
    source_state = value["source_state"]
    for name, item in (("candidate_id", candidate_id), ("task_id", task_id)):
        if not isinstance(item, str) or not item:
            raise CandidateSchemaError(f"{name} must be a non-empty string")
    if not isinstance(source_sha256, str) or not SOURCE_SHA_RE.fullmatch(source_sha256):
        raise CandidateSchemaError("source_sha256 must be a lowercase SHA-256 hex string")
    if source_state != "nonstub_executable":
        raise CandidateSchemaError("source_state must be nonstub_executable")
    snapshot_ordinal = _nonnegative_int(value["snapshot_ordinal"], "snapshot_ordinal")
    observed_unix = _finite_nonnegative_float(value["observed_unix"], "observed_unix")

    metrics_raw = _require_mapping(value["training_metrics"], "training_metrics")
    _require_exact_keys(metrics_raw, _METRIC_KEYS, "training_metrics")
    metrics = TrainingMetrics(
        exact_pairs=_nonnegative_int(metrics_raw["exact_pairs"], "exact_pairs"),
        pair_count=_nonnegative_int(metrics_raw["pair_count"], "pair_count"),
        cell_correct=_nonnegative_int(metrics_raw["cell_correct"], "cell_correct"),
        cell_count=_nonnegative_int(metrics_raw["cell_count"], "cell_count"),
    )
    if metrics.pair_count <= 0 or metrics.cell_count <= 0:
        raise CandidateSchemaError("training metric denominators must be positive")
    if metrics.exact_pairs > metrics.pair_count or metrics.cell_correct > metrics.cell_count:
        raise CandidateSchemaError("training metric numerators exceed denominators")

    raw_predictions = value["predictions"]
    if not isinstance(raw_predictions, list) or not raw_predictions:
        raise CandidateSchemaError("predictions must be a non-empty list")
    predictions: list[QueryPrediction] = []
    seen_indices: set[int] = set()
    for position, raw_prediction in enumerate(raw_predictions):
        prediction = _require_mapping(raw_prediction, f"predictions[{position}]")
        _require_exact_keys(prediction, _PREDICTION_KEYS, f"predictions[{position}]")
        index = _nonnegative_int(prediction["test_index"], f"predictions[{position}].test_index")
        if index in seen_indices:
            raise CandidateSchemaError(f"duplicate test_index {index}")
        seen_indices.add(index)
        predictions.append(
            QueryPrediction(
                test_index=index,
                grid=_grid(prediction["grid"], f"predictions[{position}].grid"),
            )
        )
    predictions.sort(key=lambda item: item.test_index)
    return EarlyCandidate(
        candidate_id=candidate_id,
        task_id=task_id,
        source_sha256=source_sha256,
        source_state=source_state,
        snapshot_ordinal=snapshot_ordinal,
        observed_unix=observed_unix,
        training_metrics=metrics,
        predictions=tuple(predictions),
    )


def rank_key(candidate: EarlyCandidate) -> tuple[Any, ...]:
    """Frozen label-safe ranking: fit first, then stable provenance ties."""
    metrics = candidate.training_metrics
    return (
        -metrics.pair_rate,
        -metrics.cell_rate,
        candidate.snapshot_ordinal,
        candidate.source_sha256,
        candidate.candidate_id,
    )


def rank_candidates(candidates: Iterable[Mapping[str, Any] | EarlyCandidate]) -> list[EarlyCandidate]:
    """Normalize and rank candidates without inspecting query correctness."""
    normalized = [parse_candidate(item.label_safe_record() if isinstance(item, EarlyCandidate) else item)
                  for item in candidates]
    identifiers = [candidate.candidate_id for candidate in normalized]
    if len(set(identifiers)) != len(identifiers):
        raise CandidateSchemaError("candidate_id values must be unique")
    return sorted(normalized, key=rank_key)


def select_top2_distinct(
    candidates: Iterable[Mapping[str, Any] | EarlyCandidate],
    expected_test_indices: Sequence[int],
) -> SelectionResult:
    """Select at most two distinct prediction sets for one task.

    Complete prediction sets are preferred as an availability condition, not a
    quality signal. Partial candidates can fill any remaining second slot;
    an available answer must not disappear merely because another source
    supplied one complete set. All-null candidates supply no answer.
    Candidates are never merged across source hashes.
    """
    raw_expected = tuple(expected_test_indices)
    if any(isinstance(index, bool) or not isinstance(index, int) for index in raw_expected):
        raise CandidateSchemaError("expected_test_indices must contain integers")
    expected = tuple(raw_expected)
    if not expected or any(index < 0 for index in expected) or len(set(expected)) != len(expected):
        raise CandidateSchemaError("expected_test_indices must be unique non-negative integers")
    ranked = rank_candidates(candidates)
    if not ranked:
        raise CandidateSchemaError("at least one candidate is required")
    task_ids = {candidate.task_id for candidate in ranked}
    if len(task_ids) != 1:
        raise CandidateSchemaError("candidates from multiple tasks cannot be mixed")
    if any(set(candidate.prediction_map()) - set(expected) for candidate in ranked):
        raise CandidateSchemaError("candidate contains an unexpected test_index")
    complete = [candidate for candidate in ranked if candidate.complete_for(expected)]
    partial = [candidate for candidate in ranked
               if not candidate.complete_for(expected) and candidate.coverage_for(expected) > 0]
    pool = complete + partial
    selection_pool = "complete" if complete else "partial_fallback"
    selected: list[EarlyCandidate] = []
    seen_fingerprints: set[str] = set()
    for candidate in pool:
        fingerprint = candidate.prediction_fingerprint(expected)
        if fingerprint in seen_fingerprints:
            continue
        seen_fingerprints.add(fingerprint)
        selected.append(candidate)
        if len(selected) == 2:
            break
    if complete and any(not candidate.complete_for(expected) for candidate in selected):
        selection_pool = "complete_with_partial_fallback"
    elif not selected:
        selection_pool = "no_available_predictions"
    return SelectionResult(
        task_id=ranked[0].task_id,
        expected_test_indices=expected,
        selection_pool=selection_pool,
        ranked_candidate_ids=tuple(candidate.candidate_id for candidate in ranked),
        selected=tuple(selected),
        complete_candidate_ids=tuple(candidate.candidate_id for candidate in complete),
    )
