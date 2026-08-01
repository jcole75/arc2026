import json
from pathlib import Path

from scripts.analyze_routed_loop_forced_route_oracle import (
    _write_tsv,
    analyze_run,
)
import torch


ROUTES = (0, 1, 2, 3)
QUERY_KEYS = (("task_a", 0), ("task_a", 1), ("task_b", 0))


def _diagnostics(correct_ranks):
    queries = []
    for key, correct_rank in zip(QUERY_KEYS, correct_ranks, strict=True):
        candidate_count = max(2, correct_rank or 0)
        queries.append(
            {
                "task_name": key[0],
                "task_group": "toy",
                "query_index": key[1],
                "candidate_count": candidate_count,
                "correct_rank": correct_rank,
                "ranked_candidates": [
                    {
                        "rank": rank,
                        "prediction_hash": f"{key}-{rank}",
                        "is_correct": rank == correct_rank,
                    }
                    for rank in range(1, candidate_count + 1)
                ],
            }
        )
    return {
        "format_version": 1,
        "pass_Ks": [1, 2, 32],
        "submission_K": 2,
        "queries": queries,
    }


def _write_policy(
    root: Path,
    policy: str,
    predictions: torch.Tensor,
    labels: torch.Tensor,
    inputs: torch.Tensor,
    identifiers: torch.Tensor,
    correct_ranks,
) -> None:
    step_root = root / "toy" / policy / "step_10"
    raw_path = step_root / "predictions" / "all_preds.pt"
    diagnostics_path = (
        step_root / "evaluators" / "ARC" / "candidate_diagnostics.json"
    )
    raw_path.parent.mkdir(parents=True)
    diagnostics_path.parent.mkdir(parents=True)
    torch.save(
        {
            "preds": predictions,
            "labels": labels,
            "inputs": inputs,
            "puzzle_identifiers": identifiers,
        },
        raw_path,
    )
    diagnostics_path.write_text(
        json.dumps(_diagnostics(correct_ranks)),
        encoding="utf-8",
    )
    result_path = root / "toy" / policy / "result.json"
    result_path.write_text(
        json.dumps(
            {
                "status": "ok",
                "raw_predictions_path": str(raw_path),
                "candidate_diagnostics_path": str(diagnostics_path),
            }
        ),
        encoding="utf-8",
    )


def _build_run(root: Path) -> None:
    manifest = {
        "checkpoint_step": 10,
        "arms": ["toy"],
        "forced_routes": list(ROUTES),
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    labels = torch.tensor(
        [
            [1, 1, -100],
            [2, 2, -100],
            [3, 3, -100],
            [4, 4, -100],
        ],
        dtype=torch.int32,
    )
    inputs = torch.arange(12, dtype=torch.int32).reshape(4, 3)
    identifiers = torch.tensor([10, 11, 12, 13], dtype=torch.int32)
    learned = torch.tensor(
        [[1, 0, 9], [2, 0, 9], [3, 0, 9], [4, 0, 9]]
    )
    forced = {
        0: torch.tensor([[1, 1, 9], [2, 0, 9], [0, 0, 9], [4, 0, 9]]),
        1: torch.tensor([[1, 0, 9], [2, 2, 9], [3, 0, 9], [0, 0, 9]]),
        2: torch.tensor([[0, 0, 9], [2, 0, 9], [3, 3, 9], [4, 0, 9]]),
        3: torch.tensor([[1, 0, 9], [0, 0, 9], [3, 0, 9], [4, 4, 9]]),
    }
    route_ranks = {
        0: (1, None, None),
        1: (None, 2, None),
        2: (None, None, 32),
        3: (None, None, None),
    }
    _write_policy(
        root,
        "learned",
        learned,
        labels,
        inputs,
        identifiers,
        (None, None, None),
    )
    for route in ROUTES:
        _write_policy(
            root,
            f"forced_route_{route}",
            forced[route],
            labels,
            inputs,
            identifiers,
            route_ranks[route],
        )


def test_aligned_raw_oracle_and_non_budget_matched_candidate_union(
    tmp_path: Path,
):
    _build_run(tmp_path)

    result = analyze_run(tmp_path)

    assert result["status"] == "complete"
    arm = result["arms"][0]
    raw = arm["raw_view_oracle"]
    assert arm["raw_alignment"]["all_loaded_policies_aligned"]
    assert raw["valid_labeled_row_count"] == 4
    assert raw["learned"]["mean_per_view_cell_accuracy"] == 0.5
    assert raw["best_fixed"]["mean_per_view_cell_accuracy"] == 0.5
    assert raw["oracle"]["mean_per_view_cell_accuracy"] == 1.0
    assert raw["oracle"]["exact_row_count"] == 4
    assert (
        raw["gaps"][
            "oracle_minus_best_fixed_mean_per_view_cell_accuracy"
        ]
        == 0.5
    )
    assert raw["positive_winner_margin_fraction"] == 1.0
    assert raw["tie_fraction"] == 0.0
    assert {
        route: mass["fractional_winner_mass"]
        for route, mass in raw["route_winner_mass"].items()
    } == {"0": 1.0, "1": 1.0, "2": 1.0, "3": 1.0}

    candidate = arm["candidate_union"]
    assert not candidate["budget_matched"]
    assert candidate["metrics"]["pass@1"]["score"] == 0.25
    assert candidate["metrics"]["pass@2"]["score"] == 0.5
    assert candidate["metrics"]["pass@32"]["score"] == 1.0
    assert (
        candidate["metrics"]["pass@32"]["maximum_candidates_per_query"]
        == 128
    )
    assert "4x" in candidate["budget_caveat"]
    tsv_path = tmp_path / "oracle.tsv"
    _write_tsv(tsv_path, result["arms"])
    tsv = tsv_path.read_text(encoding="utf-8")
    assert "candidate_union_budget_matched" in tsv
    assert "\tfalse\t4\t" in tsv
    assert "not a budget-matched pass@K result" in tsv


def test_missing_route_is_reported_and_partial_oracle_is_still_computed(
    tmp_path: Path,
):
    _build_run(tmp_path)
    result_path = tmp_path / "toy" / "forced_route_3" / "result.json"
    result_path.unlink()

    result = analyze_run(tmp_path)

    assert result["status"] == "partial"
    arm = result["arms"][0]
    assert arm["status"] == "partial"
    assert (
        arm["artifact_status"]["forced_route_3"]["result_status"]
        == "missing-result"
    )
    assert arm["raw_view_oracle"]["used_forced_routes"] == [0, 1, 2]
    assert arm["raw_view_oracle"]["missing_or_unusable_policies"] == [
        "forced_route_3"
    ]
    assert arm["candidate_union"]["used_forced_routes"] == [0, 1, 2]
    assert not arm["candidate_union"]["complete_requested_route_set"]
    assert "3x" in arm["candidate_union"]["budget_caveat"]


def test_misaligned_inputs_exclude_a_route_and_are_named(
    tmp_path: Path,
):
    _build_run(tmp_path)
    raw_path = (
        tmp_path
        / "toy"
        / "forced_route_2"
        / "step_10"
        / "predictions"
        / "all_preds.pt"
    )
    payload = torch.load(raw_path, weights_only=True)
    payload["inputs"] = payload["inputs"].clone()
    payload["inputs"][0, 0] += 1
    torch.save(payload, raw_path)

    result = analyze_run(tmp_path)

    arm = result["arms"][0]
    assert arm["status"] == "partial"
    assert not arm["raw_alignment"]["policies"]["forced_route_2"]["aligned"]
    assert (
        arm["raw_alignment"]["policies"]["forced_route_2"][
            "field_matches"
        ]["inputs"]
        is False
    )
    assert arm["raw_view_oracle"]["used_forced_routes"] == [0, 1, 3]
