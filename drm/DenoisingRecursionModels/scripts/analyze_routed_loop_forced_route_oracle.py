#!/usr/bin/env python3
"""Analyze aligned learned and globally forced routed-loop evaluations.

The raw-prediction oracle uses hidden labels to choose the best globally
forced role independently for each inference view.  It is therefore a
diagnostic upper bound, not a deployable routing policy.  The candidate union
is a second, less constrained diagnostic: pass@K succeeds when any fixed
route's own top-K list succeeds, so four routes can inspect up to 4K
candidates.  It is deliberately not presented as a budget-matched pass@K.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import torch


IGNORE_LABEL_ID = -100
PASS_KS = (1, 2, 32)
RAW_FIELDS = ("labels", "inputs", "puzzle_identifiers", "preds")
ALIGNMENT_FIELDS = ("labels", "inputs", "puzzle_identifiers")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(contents, encoding="utf-8")
    os.replace(temporary, path)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(b"\0")
    digest.update(json.dumps(list(value.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _artifact_path(
    record: Mapping[str, Any],
    key: str,
    fallback: Path,
) -> Path:
    recorded = record.get(key)
    if recorded:
        recorded_path = Path(str(recorded))
        if recorded_path.is_file():
            return recorded_path
    return fallback


def _load_policy(  # noqa: PLR0912
    run_root: Path,
    arm: str,
    policy: str,
    step: int,
) -> tuple[dict[str, Any], dict[str, torch.Tensor] | None]:
    policy_root = run_root / arm / policy
    result_path = policy_root / "result.json"
    fallback_raw = (
        policy_root / f"step_{step}" / "predictions" / "all_preds.pt"
    )
    fallback_diagnostics = (
        policy_root
        / f"step_{step}"
        / "evaluators"
        / "ARC"
        / "candidate_diagnostics.json"
    )
    status: dict[str, Any] = {
        "policy": policy,
        "result_path": str(result_path),
        "result_status": "missing-result",
        "raw_predictions_path": str(fallback_raw),
        "candidate_diagnostics_path": str(fallback_diagnostics),
        "raw_loaded": False,
        "diagnostics_loaded": False,
        "errors": [],
    }
    if not result_path.is_file():
        status["errors"].append("result.json is missing")
        return status, None

    try:
        record = _read_json(result_path)
    except (OSError, ValueError) as error:
        status["result_status"] = "invalid-result"
        status["errors"].append(f"could not read result.json: {error}")
        return status, None

    status["result_status"] = str(record.get("status", "unknown"))
    raw_path = _artifact_path(
        record,
        "raw_predictions_path",
        fallback_raw,
    )
    diagnostics_path = _artifact_path(
        record,
        "candidate_diagnostics_path",
        fallback_diagnostics,
    )
    status["raw_predictions_path"] = str(raw_path)
    status["candidate_diagnostics_path"] = str(diagnostics_path)
    if record.get("status") != "ok":
        status["errors"].append(
            f"result status is {record.get('status', 'unknown')!r}, not 'ok'"
        )
        return status, None
    if not raw_path.is_file():
        status["errors"].append("raw predictions are missing")
        return status, None

    try:
        payload = torch.load(raw_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as error:
        status["errors"].append(f"could not load raw predictions: {error}")
        return status, None
    if not isinstance(payload, Mapping):
        status["errors"].append("raw predictions are not a mapping")
        return status, None

    missing = [field for field in RAW_FIELDS if field not in payload]
    if missing:
        status["errors"].append(
            f"raw predictions are missing fields: {missing}"
        )
        return status, None
    tensors: dict[str, torch.Tensor] = {}
    for field in RAW_FIELDS:
        value = payload[field]
        if not isinstance(value, torch.Tensor):
            status["errors"].append(f"raw field {field!r} is not a tensor")
            return status, None
        if value.ndim == 0:
            status["errors"].append(
                f"raw field {field!r} does not have a row dimension"
            )
            return status, None
        tensors[field] = value.detach().cpu()

    row_counts = {field: int(value.shape[0]) for field, value in tensors.items()}
    if len(set(row_counts.values())) != 1:
        status["errors"].append(
            f"raw tensor row counts do not agree: {row_counts}"
        )
        return status, None
    if tensors["preds"].shape != tensors["labels"].shape:
        status["errors"].append(
            "preds and labels do not have the same shape: "
            f"{list(tensors['preds'].shape)} versus "
            f"{list(tensors['labels'].shape)}"
        )
        return status, None

    status["raw_loaded"] = True
    status["raw_row_count"] = next(iter(row_counts.values()))
    status["tensor_sha256"] = {
        field: _tensor_sha256(tensors[field]) for field in RAW_FIELDS
    }
    if diagnostics_path.is_file():
        try:
            _read_json(diagnostics_path)
        except (OSError, ValueError) as error:
            status["errors"].append(
                f"could not read candidate diagnostics: {error}"
            )
        else:
            status["diagnostics_loaded"] = True
    else:
        status["errors"].append("candidate diagnostics are missing")
    return status, tensors


def _score_predictions(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    valid_rows: torch.Tensor,
) -> dict[str, Any]:
    valid_cells = labels != IGNORE_LABEL_ID
    correct_cells = (predictions == labels) & valid_cells
    denominators = valid_cells.sum(dim=1)[valid_rows].to(torch.float64)
    numerators = correct_cells.sum(dim=1)[valid_rows].to(torch.float64)
    row_accuracy = numerators / denominators
    exact = numerators == denominators
    return {
        "row_accuracy": row_accuracy,
        "exact": exact,
        "mean_per_view_cell_accuracy": float(row_accuracy.mean().item()),
        "cell_weighted_accuracy": float(
            numerators.sum().item() / denominators.sum().item()
        ),
        "exact_row_count": int(exact.sum().item()),
        "exact_row_fraction": float(exact.to(torch.float64).mean().item()),
    }


def _public_score(score: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: score[key]
        for key in (
            "mean_per_view_cell_accuracy",
            "cell_weighted_accuracy",
            "exact_row_count",
            "exact_row_fraction",
        )
    }


def _raw_oracle(  # noqa: PLR0912
    payloads: Mapping[str, Mapping[str, torch.Tensor]],
    forced_routes: Sequence[int],
    artifact_status: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    requested_policies = ["learned"] + [
        f"forced_route_{route}" for route in forced_routes
    ]
    reference_policy = (
        "learned"
        if "learned" in payloads
        else next(iter(payloads), None)
    )
    alignment: dict[str, Any] = {
        "reference_policy": reference_policy,
        "required_fields": list(ALIGNMENT_FIELDS),
        "policies": {},
        "all_loaded_policies_aligned": True,
        "complete_requested_policy_set": all(
            policy in payloads for policy in requested_policies
        ),
        "missing_raw_policies": [
            policy for policy in requested_policies if policy not in payloads
        ],
        "verified_across_requested_policies": False,
        "issues": [],
    }
    if reference_policy is None:
        alignment["all_loaded_policies_aligned"] = False
        alignment["issues"].append("no raw policy artifacts were loadable")
        return None, alignment

    reference = payloads[reference_policy]
    aligned_payloads: dict[str, Mapping[str, torch.Tensor]] = {}
    for policy, payload in payloads.items():
        checks = {
            field: bool(
                payload[field].shape == reference[field].shape
                and torch.equal(payload[field], reference[field])
            )
            for field in ALIGNMENT_FIELDS
        }
        is_aligned = all(checks.values())
        alignment["policies"][policy] = {
            "aligned": is_aligned,
            "field_matches": checks,
        }
        if is_aligned:
            aligned_payloads[policy] = payload
        else:
            alignment["all_loaded_policies_aligned"] = False
            failed = [field for field, matches in checks.items() if not matches]
            alignment["issues"].append(
                f"{policy} differs from {reference_policy} in {failed}"
            )
    alignment["verified_across_requested_policies"] = bool(
        alignment["complete_requested_policy_set"]
        and alignment["all_loaded_policies_aligned"]
    )

    labels = reference["labels"]
    if labels.ndim != 2:
        alignment["issues"].append(
            f"labels must have shape [rows, cells], found {list(labels.shape)}"
        )
        return None, alignment
    valid_rows = (labels != IGNORE_LABEL_ID).any(dim=1)
    valid_row_count = int(valid_rows.sum().item())
    if valid_row_count == 0:
        alignment["issues"].append("no rows contain a non-ignored label cell")
        return None, alignment

    learned_score = None
    if "learned" in aligned_payloads:
        learned_score = _score_predictions(
            aligned_payloads["learned"]["preds"],
            labels,
            valid_rows,
        )

    fixed_scores: dict[int, dict[str, Any]] = {}
    for route in forced_routes:
        policy = f"forced_route_{route}"
        if policy in aligned_payloads:
            fixed_scores[route] = _score_predictions(
                aligned_payloads[policy]["preds"],
                labels,
                valid_rows,
            )
    if not fixed_scores:
        alignment["issues"].append("no aligned forced-route predictions exist")
        return None, alignment

    routes = sorted(fixed_scores)
    score_matrix = torch.stack(
        [fixed_scores[route]["row_accuracy"] for route in routes],
        dim=0,
    )
    best_values = score_matrix.max(dim=0).values
    tied_for_best = torch.isclose(
        score_matrix,
        best_values.unsqueeze(0),
        rtol=0.0,
        atol=1e-12,
    )
    tie_cardinality = tied_for_best.sum(dim=0)
    fractional_mass = tied_for_best.to(torch.float64) / tie_cardinality

    if len(routes) >= 2:
        top_two = score_matrix.topk(k=2, dim=0).values
        winner_margin = top_two[0] - top_two[1]
        positive_margin = winner_margin > 1e-12
        positive_margin_fraction: float | None = float(
            positive_margin.to(torch.float64).mean().item()
        )
        mean_winner_margin: float | None = float(winner_margin.mean().item())
        mean_positive_winner_margin: float | None = (
            float(winner_margin[positive_margin].mean().item())
            if positive_margin.any()
            else 0.0
        )
    else:
        winner_margin = None
        positive_margin_fraction = None
        mean_winner_margin = None
        mean_positive_winner_margin = None

    route_mass = {}
    for index, route in enumerate(routes):
        wins = tied_for_best[index]
        unique = wins & (tie_cardinality == 1)
        tie_only = wins & (tie_cardinality > 1)
        route_mass[str(route)] = {
            "unique_winner_count": int(unique.sum().item()),
            "unique_winner_fraction": float(
                unique.to(torch.float64).mean().item()
            ),
            "tied_for_best_count": int(wins.sum().item()),
            "tied_for_best_fraction": float(
                wins.to(torch.float64).mean().item()
            ),
            "tie_only_count": int(tie_only.sum().item()),
            "fractional_winner_mass": float(
                fractional_mass[index].sum().item()
            ),
            "fractional_winner_mass_fraction": float(
                fractional_mass[index].mean().item()
            ),
        }

    fixed_public = []
    for route in routes:
        fixed_public.append(
            {
                "route": route,
                "policy": f"forced_route_{route}",
                **_public_score(fixed_scores[route]),
            }
        )
    fixed_mean = {
        route: fixed_scores[route]["mean_per_view_cell_accuracy"]
        for route in routes
    }
    fixed_cell_weighted = {
        route: fixed_scores[route]["cell_weighted_accuracy"]
        for route in routes
    }
    best_fixed_value = max(fixed_mean.values())
    best_fixed_cell_weighted_value = max(fixed_cell_weighted.values())
    best_fixed_routes = [
        route
        for route, value in fixed_mean.items()
        if math.isclose(value, best_fixed_value, rel_tol=0.0, abs_tol=1e-12)
    ]
    best_fixed_cell_weighted_routes = [
        route
        for route, value in fixed_cell_weighted.items()
        if math.isclose(
            value,
            best_fixed_cell_weighted_value,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ]
    best_fixed_exact = max(
        fixed_scores[route]["exact_row_count"] for route in routes
    )

    oracle_exact = torch.stack(
        [fixed_scores[route]["exact"] for route in routes],
        dim=0,
    ).any(dim=0)
    valid_cells = (labels != IGNORE_LABEL_ID)[valid_rows]
    valid_cell_count = int(valid_cells.sum().item())
    row_denominators = valid_cells.sum(dim=1).to(torch.float64)
    oracle_correct_cells = best_values * row_denominators
    oracle_mean = float(best_values.mean().item())
    oracle = {
        "mean_per_view_cell_accuracy": oracle_mean,
        "cell_weighted_accuracy": float(
            oracle_correct_cells.sum().item() / valid_cell_count
        ),
        "exact_row_count": int(oracle_exact.sum().item()),
        "exact_row_fraction": float(
            oracle_exact.to(torch.float64).mean().item()
        ),
    }
    gap_vs_learned = (
        None
        if learned_score is None
        else oracle_mean
        - learned_score["mean_per_view_cell_accuracy"]
    )
    weighted_gap_vs_learned = (
        None
        if learned_score is None
        else oracle["cell_weighted_accuracy"]
        - learned_score["cell_weighted_accuracy"]
    )
    exact_gap_vs_learned = (
        None
        if learned_score is None
        else oracle["exact_row_count"] - learned_score["exact_row_count"]
    )

    missing_or_unusable = [
        policy
        for policy in requested_policies
        if policy not in aligned_payloads
        or not artifact_status.get(policy, {}).get("raw_loaded", False)
    ]
    analysis = {
        "definition": (
            "For each valid raw inference view, choose the globally forced "
            "route with the highest accuracy over non-ignored label cells."
        ),
        "uses_hidden_labels": True,
        "deployable": False,
        "complete_requested_policy_set": not missing_or_unusable,
        "missing_or_unusable_policies": missing_or_unusable,
        "requested_forced_routes": list(forced_routes),
        "used_forced_routes": routes,
        "raw_row_count": int(labels.shape[0]),
        "valid_labeled_row_count": valid_row_count,
        "ignored_unlabeled_row_count": int((~valid_rows).sum().item()),
        "valid_label_cell_count": valid_cell_count,
        "learned": None if learned_score is None else _public_score(learned_score),
        "fixed_routes": fixed_public,
        "best_fixed": {
            "routes": best_fixed_routes,
            "mean_per_view_cell_accuracy": best_fixed_value,
            "cell_weighted_routes": best_fixed_cell_weighted_routes,
            "cell_weighted_accuracy": best_fixed_cell_weighted_value,
            "maximum_fixed_exact_row_count": best_fixed_exact,
        },
        "oracle": oracle,
        "gaps": {
            "oracle_minus_best_fixed_mean_per_view_cell_accuracy": (
                oracle_mean - best_fixed_value
            ),
            "oracle_minus_learned_mean_per_view_cell_accuracy": gap_vs_learned,
            "oracle_minus_best_fixed_cell_weighted_accuracy": (
                oracle["cell_weighted_accuracy"]
                - best_fixed_cell_weighted_value
            ),
            "oracle_minus_learned_cell_weighted_accuracy": (
                weighted_gap_vs_learned
            ),
            "oracle_minus_best_fixed_exact_rows": (
                oracle["exact_row_count"] - best_fixed_exact
            ),
            "oracle_minus_learned_exact_rows": exact_gap_vs_learned,
        },
        "positive_winner_margin_fraction": positive_margin_fraction,
        "mean_winner_margin": mean_winner_margin,
        "mean_positive_winner_margin": mean_positive_winner_margin,
        "tie_fraction": float(
            (tie_cardinality > 1).to(torch.float64).mean().item()
        ),
        "tie_cardinality_counts": {
            str(key): int(value)
            for key, value in sorted(
                Counter(tie_cardinality.tolist()).items()
            )
        },
        "route_winner_mass": route_mass,
    }
    return analysis, alignment


def _diagnostic_index(
    payload: Mapping[str, Any],
) -> dict[tuple[str, int], Mapping[str, Any]]:
    queries = payload.get("queries")
    if not isinstance(queries, list):
        raise ValueError("candidate diagnostics do not contain a query list")
    index: dict[tuple[str, int], Mapping[str, Any]] = {}
    for query in queries:
        if not isinstance(query, Mapping):
            raise ValueError("candidate diagnostic query is not a mapping")
        key = (str(query["task_name"]), int(query["query_index"]))
        if key in index:
            raise ValueError(f"duplicate candidate diagnostic query: {key}")
        correct_rank = query.get("correct_rank")
        if correct_rank is not None and int(correct_rank) < 1:
            raise ValueError(f"invalid correct_rank for query {key}")
        candidates = query.get("ranked_candidates")
        if not isinstance(candidates, list):
            raise ValueError(
                f"ranked_candidates is not a list for query {key}"
            )
        for candidate in candidates:
            if (
                not isinstance(candidate, Mapping)
                or "prediction_hash" not in candidate
                or int(candidate.get("rank", 0)) < 1
            ):
                raise ValueError(
                    f"invalid ranked candidate for query {key}"
                )
        index[key] = query
    if not index:
        raise ValueError("candidate diagnostics contain no queries")
    return index


def _pass_score(
    index: Mapping[tuple[str, int], Mapping[str, Any]],
    k: int,
) -> float:
    task_values: dict[str, list[float]] = defaultdict(list)
    for (task_name, _query_index), query in index.items():
        correct_rank = query.get("correct_rank")
        solved = correct_rank is not None and int(correct_rank) <= k
        task_values[task_name].append(float(solved))
    return sum(
        sum(values) / len(values) for values in task_values.values()
    ) / len(task_values)


def _candidate_union(
    run_root: Path,
    arm: str,
    step: int,
    forced_routes: Sequence[int],
    artifact_status: Mapping[str, Mapping[str, Any]],
    eligible_routes: Sequence[int],
) -> dict[str, Any] | None:
    indices: dict[int, dict[tuple[str, int], Mapping[str, Any]]] = {}
    errors: dict[str, str] = {}
    for route in eligible_routes:
        policy = f"forced_route_{route}"
        record = artifact_status.get(policy, {})
        path = Path(str(record.get("candidate_diagnostics_path", "")))
        fallback = (
            run_root
            / arm
            / policy
            / f"step_{step}"
            / "evaluators"
            / "ARC"
            / "candidate_diagnostics.json"
        )
        if not path.is_file():
            path = fallback
        try:
            diagnostics = _read_json(path)
            pass_ks = {int(value) for value in diagnostics.get("pass_Ks", [])}
            if not set(PASS_KS).issubset(pass_ks):
                raise ValueError(
                    f"pass_Ks does not include {list(PASS_KS)}"
                )
            indices[route] = _diagnostic_index(diagnostics)
        except (OSError, KeyError, TypeError, ValueError) as error:
            errors[policy] = str(error)

    if not indices:
        return {
            "available": False,
            "errors": errors,
            "requested_forced_routes": list(forced_routes),
            "used_forced_routes": [],
        }

    reference_route = next(iter(sorted(indices)))
    reference_index = indices[reference_route]
    reference_keys = set(reference_index)
    aligned_indices: dict[
        int, dict[tuple[str, int], Mapping[str, Any]]
    ] = {}
    for route, index in sorted(indices.items()):
        if set(index) != reference_keys:
            missing = sorted(reference_keys - set(index))
            extra = sorted(set(index) - reference_keys)
            errors[f"forced_route_{route}"] = (
                "query keys do not align with "
                f"forced_route_{reference_route}; missing={missing}, "
                f"extra={extra}"
            )
            continue
        metadata_matches = all(
            index[key].get("task_group")
            == reference_index[key].get("task_group")
            for key in reference_keys
        )
        if not metadata_matches:
            errors[f"forced_route_{route}"] = (
                "task_group metadata does not align with "
                f"forced_route_{reference_route}"
            )
            continue
        aligned_indices[route] = index

    if not aligned_indices:
        return {
            "available": False,
            "errors": errors,
            "requested_forced_routes": list(forced_routes),
            "used_forced_routes": [],
        }

    routes = sorted(aligned_indices)
    reference_index = aligned_indices[routes[0]]
    task_names = sorted({key[0] for key in reference_index})
    results: dict[str, Any] = {}
    for k in PASS_KS:
        task_values: dict[str, list[float]] = defaultdict(list)
        observed_unique_counts = []
        solved_query_count = 0
        for key in sorted(reference_index):
            solved = any(
                (
                    aligned_indices[route][key].get("correct_rank")
                    is not None
                    and int(
                        aligned_indices[route][key]["correct_rank"]
                    )
                    <= k
                )
                for route in routes
            )
            solved_query_count += int(solved)
            task_values[key[0]].append(float(solved))
            candidate_hashes = {
                str(candidate["prediction_hash"])
                for route in routes
                for candidate in aligned_indices[route][key].get(
                    "ranked_candidates",
                    [],
                )
                if int(candidate.get("rank", k + 1)) <= k
            }
            observed_unique_counts.append(len(candidate_hashes))

        union_score = sum(
            sum(values) / len(values) for values in task_values.values()
        ) / len(task_values)
        fixed_scores = {
            str(route): _pass_score(aligned_indices[route], k)
            for route in routes
        }
        best_fixed = max(fixed_scores.values())
        results[f"pass@{k}"] = {
            "score": union_score,
            "equivalent_task_count": union_score * len(task_names),
            "task_count": len(task_names),
            "solved_query_count": solved_query_count,
            "query_count": len(reference_index),
            "fixed_route_scores": fixed_scores,
            "union_minus_best_fixed": union_score - best_fixed,
            "maximum_candidates_per_query": len(routes) * k,
            "candidate_budget_multiplier_up_to": len(routes),
            "observed_unique_candidates_per_query_mean": (
                sum(observed_unique_counts) / len(observed_unique_counts)
            ),
            "observed_unique_candidates_per_query_max": max(
                observed_unique_counts
            ),
        }

    missing_routes = [
        route for route in forced_routes if route not in aligned_indices
    ]
    multiplier = len(routes)
    return {
        "available": True,
        "definition": (
            "For each query and K, count success when any fixed route's own "
            "top-K candidate list contains the label."
        ),
        "uses_hidden_labels": True,
        "deployable": False,
        "budget_matched": False,
        "budget_caveat": (
            f"Uses the union of {multiplier} fixed-route top-K lists, so it "
            f"can inspect up to {multiplier}x as many candidates as pass@K. "
            "It is not a budget-matched pass@K result."
        ),
        "complete_requested_route_set": not missing_routes,
        "requested_forced_routes": list(forced_routes),
        "used_forced_routes": routes,
        "missing_or_unusable_routes": missing_routes,
        "reference_route": routes[0],
        "query_count": len(reference_index),
        "task_count": len(task_names),
        "errors": errors,
        "metrics": results,
    }


def _render(value: Any, digits: int = 9) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if isinstance(value, (list, dict)):
        return json.dumps(value, separators=(",", ":"), sort_keys=True)
    return str(value)


def _write_tsv(path: Path, arms: Sequence[Mapping[str, Any]]) -> None:
    columns = (
        "arm",
        "status",
        "raw_alignment_ok",
        "requested_forced_routes",
        "used_forced_routes",
        "valid_labeled_rows",
        "learned_mean_view_cell_accuracy",
        "best_fixed_mean_view_cell_accuracy",
        "oracle_mean_view_cell_accuracy",
        "oracle_gap_vs_best_fixed",
        "oracle_gap_vs_learned",
        "learned_exact_rows",
        "best_fixed_exact_rows",
        "oracle_exact_rows",
        "positive_winner_margin_fraction",
        "tie_fraction",
        "route_winner_mass",
        "candidate_union_budget_matched",
        "candidate_union_multiplier_up_to",
        "candidate_union_pass@1",
        "candidate_union_pass@2",
        "candidate_union_pass@32",
        "candidate_union_caveat",
        "issues",
    )
    lines = ["\t".join(columns)]
    for arm in arms:
        raw = arm.get("raw_view_oracle") or {}
        learned = raw.get("learned") or {}
        best_fixed = raw.get("best_fixed") or {}
        oracle = raw.get("oracle") or {}
        gaps = raw.get("gaps") or {}
        candidate = arm.get("candidate_union") or {}
        metrics = candidate.get("metrics") or {}
        multiplier = len(candidate.get("used_forced_routes", []))
        issues = list(arm.get("raw_alignment", {}).get("issues", []))
        issues.extend(
            f"{policy}: {message}"
            for policy, message in candidate.get("errors", {}).items()
        )
        row = (
            arm["arm"],
            arm["status"],
            arm.get("raw_alignment", {}).get(
                "verified_across_requested_policies",
                False,
            ),
            raw.get("requested_forced_routes", []),
            raw.get("used_forced_routes", []),
            raw.get("valid_labeled_row_count"),
            learned.get("mean_per_view_cell_accuracy"),
            best_fixed.get("mean_per_view_cell_accuracy"),
            oracle.get("mean_per_view_cell_accuracy"),
            gaps.get(
                "oracle_minus_best_fixed_mean_per_view_cell_accuracy"
            ),
            gaps.get(
                "oracle_minus_learned_mean_per_view_cell_accuracy"
            ),
            learned.get("exact_row_count"),
            best_fixed.get("maximum_fixed_exact_row_count"),
            oracle.get("exact_row_count"),
            raw.get("positive_winner_margin_fraction"),
            raw.get("tie_fraction"),
            raw.get("route_winner_mass", {}),
            candidate.get("budget_matched"),
            multiplier,
            metrics.get("pass@1", {}).get("score"),
            metrics.get("pass@2", {}).get("score"),
            metrics.get("pass@32", {}).get("score"),
            candidate.get("budget_caveat", ""),
            "; ".join(issues),
        )
        lines.append("\t".join(_render(value) for value in row))
    _atomic_write(path, "\n".join(lines) + "\n")


def analyze_run(
    run_root: Path,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    run_root = run_root.resolve()
    manifest_path = (
        (run_root / "manifest.json")
        if manifest_path is None
        else manifest_path.resolve()
    )
    manifest = _read_json(manifest_path)
    step = int(manifest["checkpoint_step"])
    forced_routes = [int(route) for route in manifest["forced_routes"]]
    requested_policies = ["learned"] + [
        f"forced_route_{route}" for route in forced_routes
    ]
    arm_results = []
    for arm in manifest["arms"]:
        artifact_status: dict[str, dict[str, Any]] = {}
        payloads: dict[str, Mapping[str, torch.Tensor]] = {}
        for policy in requested_policies:
            status, payload = _load_policy(run_root, arm, policy, step)
            artifact_status[policy] = status
            if payload is not None:
                payloads[policy] = payload

        raw_oracle, alignment = _raw_oracle(
            payloads,
            forced_routes,
            artifact_status,
        )
        eligible_routes = (
            []
            if raw_oracle is None
            else raw_oracle["used_forced_routes"]
        )
        candidate_union = _candidate_union(
            run_root,
            arm,
            step,
            forced_routes,
            artifact_status,
            eligible_routes,
        )
        raw_complete = bool(
            raw_oracle
            and raw_oracle["complete_requested_policy_set"]
            and alignment["all_loaded_policies_aligned"]
        )
        candidate_complete = bool(
            candidate_union
            and candidate_union.get("available")
            and candidate_union.get("complete_requested_route_set")
            and not candidate_union.get("errors")
        )
        if raw_complete and candidate_complete:
            status_name = "complete"
        elif raw_oracle is not None or (
            candidate_union and candidate_union.get("available")
        ):
            status_name = "partial"
        else:
            status_name = "unavailable"
        arm_results.append(
            {
                "arm": arm,
                "status": status_name,
                "requested_policies": requested_policies,
                "artifact_status": artifact_status,
                "raw_alignment": alignment,
                "raw_view_oracle": raw_oracle,
                "candidate_union": candidate_union,
            }
        )

    overall_status = (
        "complete"
        if arm_results
        and all(arm["status"] == "complete" for arm in arm_results)
        else "partial"
        if any(arm["status"] != "unavailable" for arm in arm_results)
        else "unavailable"
    )
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment": "routed_loop_forced_route_global_role_oracle",
        "status": overall_status,
        "run_root": str(run_root),
        "manifest_path": str(manifest_path),
        "checkpoint_step": step,
        "requested_forced_routes": forced_routes,
        "raw_oracle_caveat": (
            "The per-view route oracle uses hidden labels and is not a "
            "deployable policy."
        ),
        "candidate_union_caveat": (
            "The fixed-route candidate union uses up to one top-K list per "
            "route (4K candidates when routes 0..3 are complete), so it is "
            "not budget matched to pass@K."
        ),
        "arms": arm_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-tsv", type=Path)
    args = parser.parse_args()

    result = analyze_run(args.run_root, args.manifest)
    output_json = args.output_json or args.run_root / "oracle_analysis.json"
    output_tsv = args.output_tsv or args.run_root / "oracle_analysis.tsv"
    _atomic_write(
        output_json,
        json.dumps(result, indent=2, sort_keys=True) + "\n",
    )
    _write_tsv(output_tsv, result["arms"])
    print(
        f"[route-oracle] analysis={output_json} "
        f"tsv={output_tsv} status={result['status']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
