#!/usr/bin/env python3
"""Select equal-call DRM depth/breadth actions from support-only evidence.

The manifest deliberately separates support-derived selection files from query
candidate diagnostics. Choices are frozen before any query diagnostics are
opened, making the label boundary explicit and testable.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any


SELECTION_KEYS = (
    "pass_at_2",
    "pass_at_1",
    "cell_accuracy",
    "shape_accuracy",
)


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def _selection_rank(score: dict[str, Any]) -> tuple[float, ...]:
    missing = [key for key in SELECTION_KEYS if key not in score]
    if missing:
        raise ValueError(f"support score is missing selection keys: {missing}")
    return tuple(float(score[key]) for key in SELECTION_KEYS)


def select_actions_from_support(  # noqa: PLR0912 - manifest validation is fail-closed.
    manifest: dict[str, Any],
    *,
    manifest_dir: Path,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    if int(manifest.get("format_version", 0)) != 1:
        raise ValueError("adaptive-compute manifest format_version must be 1")
    if manifest.get("contains_query_labels_for_selection") is not False:
        raise ValueError(
            "manifest must explicitly set contains_query_labels_for_selection=false"
        )
    actions = manifest.get("actions")
    if not isinstance(actions, list) or len(actions) < 2:
        raise ValueError("adaptive compute requires at least two actions")

    calls = {int(action["model_calls_per_query"]) for action in actions}
    if len(calls) != 1:
        raise ValueError("all adaptive-compute actions must use equal model calls")

    loaded: list[dict[str, Any]] = []
    reference_tasks: set[str] | None = None
    for action_index, action in enumerate(actions):
        name = str(action["name"])
        geometry_fields = (
            "denoising_steps",
            "candidate_views",
            "offline_augmentations",
        )
        geometry_present = [field in action for field in geometry_fields]
        geometry: dict[str, int] = {}
        if any(geometry_present):
            if not all(geometry_present):
                raise ValueError(
                    f"action {name} must provide all depth/breadth geometry fields"
                )
            geometry = {field: int(action[field]) for field in geometry_fields}
            if min(geometry.values()) < 0 or geometry["denoising_steps"] < 1:
                raise ValueError(f"action {name} has invalid depth/breadth geometry")
            if geometry["offline_augmentations"] + 1 != geometry["candidate_views"]:
                raise ValueError(
                    f"action {name} must count the identity candidate view"
                )
            if (
                geometry["denoising_steps"] * geometry["candidate_views"]
                != int(action["model_calls_per_query"])
            ):
                raise ValueError(
                    f"action {name} depth x views differs from model calls"
                )
        support_path = _resolve(manifest_dir, str(action["support_scores"]))
        support = _load(support_path)
        if support.get("contains_query_labels") is not False:
            raise ValueError(
                f"support selector input must declare contains_query_labels=false: {name}"
            )
        if support.get("selection_split") not in {
            "support_cross_validation",
            "support_reconstruction",
        }:
            raise ValueError(f"unsupported selection split for action {name}")
        task_scores = support.get("task_scores")
        if not isinstance(task_scores, dict) or not task_scores:
            raise ValueError(f"action {name} has no support task scores")
        tasks = set(map(str, task_scores))
        if reference_tasks is None:
            reference_tasks = tasks
        elif tasks != reference_tasks:
            raise ValueError("support task coverage differs between actions")
        loaded.append(
            {
                "name": name,
                "action_index": action_index,
                "model_calls_per_query": int(action["model_calls_per_query"]),
                "support_scores_path": str(support_path),
                "query_diagnostics_path": str(
                    _resolve(manifest_dir, str(action["query_diagnostics"]))
                ),
                "task_scores": task_scores,
                **geometry,
            }
        )

    assert reference_tasks is not None
    choices: dict[str, str] = {}
    for task_name in sorted(reference_tasks):
        # max() keeps the earlier manifest action on an exact tie because the
        # negated index is the final deterministic key.
        winner = max(
            loaded,
            key=lambda action: (
                _selection_rank(action["task_scores"][task_name]),
                -int(action["action_index"]),
            ),
        )
        choices[task_name] = str(winner["name"])
    return choices, loaded


def _index_queries(
    diagnostics: dict[str, Any],
) -> dict[tuple[str, int], dict[str, Any]]:
    queries = diagnostics.get("queries")
    if not isinstance(queries, list):
        raise ValueError("candidate diagnostics has no query list")
    indexed: dict[tuple[str, int], dict[str, Any]] = {}
    for query in queries:
        key = (str(query["task_name"]), int(query["query_index"]))
        if key in indexed:
            raise ValueError(f"duplicate query diagnostic: {key}")
        indexed[key] = query
    return indexed


def _score_selected_queries(  # noqa: PLR0912 - coverage validation is fail-closed.
    choices: dict[str, str],
    actions: list[dict[str, Any]],
) -> dict[str, Any]:
    # This function is intentionally called only after support-only choices
    # have been finalized. Query correctness below evaluates those choices; it
    # never participates in action selection.
    diagnostics_by_action: dict[str, dict[str, Any]] = {}
    query_indices: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    reference_keys: set[tuple[str, int]] | None = None
    reference_pass_ks: list[int] | None = None
    for action in actions:
        name = str(action["name"])
        diagnostics = _load(Path(action["query_diagnostics_path"]))
        pass_ks = [int(value) for value in diagnostics["pass_Ks"]]
        indexed = _index_queries(diagnostics)
        keys = set(indexed)
        if reference_keys is None:
            reference_keys = keys
            reference_pass_ks = pass_ks
        elif keys != reference_keys or pass_ks != reference_pass_ks:
            raise ValueError("query coverage or pass cutoffs differ between actions")
        diagnostics_by_action[name] = diagnostics
        query_indices[name] = indexed

    assert reference_keys is not None and reference_pass_ks is not None
    query_tasks = {task_name for task_name, _ in reference_keys}
    if query_tasks != set(choices):
        raise ValueError("support choices and query task coverage differ")

    task_queries: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for key in sorted(reference_keys):
        task_queries[key[0]].append(key)

    task_scores: dict[str, dict[int, float]] = {}
    task_groups: dict[str, str] = {}
    selected_queries: list[dict[str, Any]] = []
    for task_name, keys in sorted(task_queries.items()):
        action_name = choices[task_name]
        per_cutoff = {cutoff: 0 for cutoff in reference_pass_ks}
        for key in keys:
            query = query_indices[action_name][key]
            correct_rank = query.get("correct_rank")
            for cutoff in reference_pass_ks:
                per_cutoff[cutoff] += int(
                    correct_rank is not None and int(correct_rank) <= cutoff
                )
            group = str(query["task_group"])
            previous_group = task_groups.setdefault(task_name, group)
            if previous_group != group:
                raise ValueError(f"task group changed within task {task_name}")
            selected_queries.append(
                {
                    "task_name": task_name,
                    "task_group": group,
                    "query_index": key[1],
                    "selected_action": action_name,
                    "correct_rank": correct_rank,
                }
            )
        task_scores[task_name] = {
            cutoff: per_cutoff[cutoff] / len(keys)
            for cutoff in reference_pass_ks
        }

    groups: dict[str, list[str]] = defaultdict(list)
    for task_name, group in task_groups.items():
        groups[group].append(task_name)
    metrics: dict[str, float] = {}
    for group, task_names in sorted(groups.items()):
        for cutoff in reference_pass_ks:
            metrics[f"ARC/{group}/pass@{cutoff}"] = sum(
                task_scores[task_name][cutoff] for task_name in task_names
            ) / len(task_names)
    for cutoff in reference_pass_ks:
        metrics[f"ARC/pass@{cutoff}"] = sum(
            task_scores[task_name][cutoff] for task_name in task_scores
        ) / len(task_scores)

    return {
        "pass_Ks": reference_pass_ks,
        "metrics": metrics,
        "selected_queries": selected_queries,
        "query_count": len(reference_keys),
        "task_count": len(task_scores),
    }


def run(manifest_path: Path) -> dict[str, Any]:
    manifest = _load(manifest_path)
    choices, actions = select_actions_from_support(
        manifest,
        manifest_dir=manifest_path.parent,
    )
    serialized_choices = json.dumps(
        choices,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    choice_sha256 = hashlib.sha256(serialized_choices).hexdigest()
    scored = _score_selected_queries(choices, actions)
    return {
        "format_version": 1,
        "status": "pass",
        "selection": {
            "uses_query_labels": False,
            "split": "support-only",
            "keys": list(SELECTION_KEYS),
            "tie_break": "manifest action order",
            "equal_model_calls": True,
            "model_calls_per_query": actions[0]["model_calls_per_query"],
            "choice_sha256": choice_sha256,
            "action_counts": dict(sorted(Counter(choices.values()).items())),
            "choices": choices,
        },
        "actions": [
            {
                key: action[key]
                for key in (
                    "name",
                    "action_index",
                    "model_calls_per_query",
                    "support_scores_path",
                    "query_diagnostics_path",
                    "denoising_steps",
                    "candidate_views",
                    "offline_augmentations",
                )
                if key in action
            }
            for action in actions
        ],
        **scored,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = run(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
