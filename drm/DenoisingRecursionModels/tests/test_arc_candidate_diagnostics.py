import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evaluators.arc import ARC, _crop_translated


def _translated_sequence(
    grid: list[list[int]], *, row: int, column: int, label: bool = False
) -> torch.Tensor:
    values = np.asarray(grid, dtype=np.int64)
    canvas = np.full((30, 30), -100 if label else 0, dtype=np.int64)
    height, width = values.shape
    canvas[row : row + height, column : column + width] = values + 2
    if row + height < 30:
        canvas[row + height, column : column + width] = 1
    if column + width < 30:
        canvas[row : row + height, column + width] = 1
    return torch.from_numpy(canvas.reshape(-1))


def _view_evaluator(tmp_path, *, query_input: list[list[int]]) -> ARC:
    (tmp_path / "identifiers.json").write_text(
        json.dumps(["<blank>", "task|||t0|||0123456789"]),
        encoding="utf-8",
    )
    (tmp_path / "test_puzzles.json").write_text(
        json.dumps(
            {
                "task": {
                    "train": [],
                    "test": [{"input": query_input, "output": [[9]]}],
                }
            }
        ),
        encoding="utf-8",
    )
    return ARC(
        data_path=str(tmp_path),
        eval_metadata=SimpleNamespace(blank_identifier_id=0),
        save_view_diagnostics=True,
        save_support_view_outcomes=True,
    )


def test_write_partial_submission_persists_finished_queries(tmp_path) -> None:
    from dataset.build_arc_dataset import arc_grid_to_np, grid_hash

    (tmp_path / "identifiers.json").write_text(json.dumps(["<blank>", "task"]), encoding="utf-8")
    (tmp_path / "test_puzzles.json").write_text(
        json.dumps(
            {
                "task": {
                    "train": [],
                    "test": [{"input": [[1]], "output": [[2]]}],
                }
            }
        ),
        encoding="utf-8",
    )
    evaluator = ARC(
        data_path=str(tmp_path),
        eval_metadata=SimpleNamespace(blank_identifier_id=0),
    )
    input_hash = grid_hash(arc_grid_to_np([[1]]))
    pred_hash = grid_hash(arc_grid_to_np([[7]]))
    evaluator._local_hmap[pred_hash] = np.asarray([[7]])
    evaluator._local_preds = {"task": {input_hash: {pred_hash: [3, 1.2, 0.0, 0]}}}
    dest = tmp_path / "snap"
    assert evaluator.write_partial_submission(str(dest)) == 1
    payload = json.loads((dest / "submission.json").read_text(encoding="utf-8"))
    assert payload["task"][0]["attempt_1"] == [[7]]


def test_candidate_ranking_can_prioritize_mean_score() -> None:
    candidates = [
        ("popular", [3, 0.4]),
        ("confident", [1, 0.9]),
        ("middle", [2, 0.7]),
    ]
    assert [
        item[0]
        for item in ARC._rank_prediction_candidates(candidates, "votes")
    ] == ["popular", "middle", "confident"]
    assert [
        item[0]
        for item in ARC._rank_prediction_candidates(candidates, "mean_score")
    ] == ["confident", "middle", "popular"]


def test_candidate_ranking_can_prioritize_structure_critic() -> None:
    candidates = [
        ("popular", [3, 0.9, -4.0, 3]),
        ("structured", [1, 0.5, -1.0, 1]),
        ("middle", [2, 0.7, -2.0, 2]),
    ]
    assert [
        item[0]
        for item in ARC._rank_prediction_candidates(candidates, "structure_critic")
    ] == ["structured", "middle", "popular"]


def test_structure_critic_ensemble_standardizes_members_per_query() -> None:
    candidates = [
        ("a", [1, 0.9, 100.0, 1, 0.0, 1]),
        ("b", [1, 0.8, 50.0, 1, 10.0, 1]),
        ("c", [1, 0.7, 0.0, 1, 9.0, 1]),
    ]

    ARC._finalize_structure_ensemble_stats(candidates)
    ranked = ARC._rank_prediction_candidates(
        candidates,
        "structure_critic_ensemble",
    )

    assert ranked[0][0] == "b"
    assert candidates[0][1][4:] == [100.0, 0.0]
    assert candidates[1][1][4:] == [50.0, 10.0]


def test_structure_critic_ensemble_keeps_missing_scores_at_bottom() -> None:
    candidates = [
        ("finite", [1, 0.5, 2.0, 1, 4.0, 1]),
        ("missing", [1, 0.9, 0.0, 0, 0.0, 0]),
    ]

    ARC._finalize_structure_ensemble_stats(candidates)

    assert candidates[0][1][2] > candidates[1][1][2]


def test_candidate_ranking_can_promote_a_diverse_second_choice() -> None:
    candidates = [
        ("first", [1, 0.90]),
        ("similar", [1, 0.80]),
        ("diverse", [1, 0.70]),
    ]
    grids = {
        "first": [[1, 1], [1, 1]],
        "similar": [[1, 1], [1, 0]],
        "diverse": [[0, 0], [0, 0]],
    }
    ranked = ARC._promote_diverse_second(candidates, grids, 0.25)
    assert [item[0] for item in ranked] == ["first", "diverse", "similar"]


def test_candidate_diagnostic_records_correct_rank_and_truncates() -> None:
    diagnostic = ARC._candidate_diagnostic(
        name="cohort::task",
        task_group="cohort",
        query_index=0,
        ranked_candidates=[
            ("hash-11", [4, 0.8]),
            ("hash-22", [3, 0.9]),
            ("hash-33", [1, 0.7]),
        ],
        label_hash="hash-22",
        limit=2,
    )

    assert diagnostic["correct_rank"] == 2
    assert diagnostic["candidate_count"] == 3
    assert len(diagnostic["ranked_candidates"]) == 2
    assert diagnostic["ranked_candidates"][1] == {
        "rank": 2,
        "prediction_hash": "hash-22",
        "vote_count": 3,
        "mean_score": 0.9,
        "is_correct": True,
    }


def test_candidate_diagnostic_preserves_missing_correct_candidate() -> None:
    diagnostic = ARC._candidate_diagnostic(
        name="task",
        task_group=None,
        query_index=1,
        ranked_candidates=[(11, [2, 0.4])],
        label_hash=99,
        limit=32,
    )

    assert diagnostic["correct_rank"] is None
    assert diagnostic["ranked_candidates"][0]["is_correct"] is False


def test_raw_view_diagnostics_preserve_provenance_without_labels() -> None:
    evaluator = ARC.__new__(ARC)
    evaluator.save_view_diagnostics = True
    evaluator._local_view_records = {}

    evaluator._record_view_prediction(
        task_name="arc2::task",
        input_hash="input-b",
        puzzle_identifier=9,
        view_name="arc2::task|||t3|||0123456789",
        prediction_hash="prediction-b",
        generator_score=0.25,
    )
    evaluator._record_view_prediction(
        task_name="arc2::task",
        input_hash="input-a",
        puzzle_identifier=4,
        view_name="arc2::task|||t1|||0192837465",
        prediction_hash="prediction-a",
        generator_score=0.75,
    )

    payload = ARC._view_diagnostics_payload(
        [({}, {}, {}, evaluator._local_view_records)]
    )

    assert payload["contains_query_labels"] is False
    assert payload["ranking_applied"] is False
    assert payload["record_count"] == 2
    assert [record["input_hash"] for record in payload["records"]] == [
        "input-a",
        "input-b",
    ]
    assert payload["records"][0]["view_name"].endswith("t1|||0192837465")
    assert not any(
        "correct" in key or "label" in key
        for record in payload["records"]
        for key in record
    )


def test_raw_view_diagnostics_are_opt_in() -> None:
    evaluator = ARC.__new__(ARC)
    evaluator.save_view_diagnostics = False
    evaluator._local_view_records = {}

    evaluator._record_view_prediction(
        task_name="task",
        input_hash="input",
        puzzle_identifier=1,
        view_name="task",
        prediction_hash="prediction",
        generator_score=1.0,
    )

    assert evaluator._local_view_records == {}


def test_translated_grid_decoder_recovers_offset_grid() -> None:
    sequence = _translated_sequence([[1, 2], [3, 4]], row=5, column=7)
    assert _crop_translated(sequence.numpy()).tolist() == [[1, 2], [3, 4]]


def test_support_view_outcomes_are_labelled_support_only(tmp_path) -> None:
    evaluator = _view_evaluator(tmp_path, query_input=[[9]])
    input_sequence = _translated_sequence([[0]], row=4, column=6)
    label_sequence = _translated_sequence([[2, 3]], row=4, column=6, label=True)
    prediction = _translated_sequence([[2, 3]], row=4, column=6)

    evaluator.update_batch(
        {
            "inputs": input_sequence.unsqueeze(0),
            "labels": label_sequence.unsqueeze(0),
            "puzzle_identifiers": torch.tensor([1]),
        },
        {
            "preds": prediction.unsqueeze(0),
            "q_halt_logits": torch.tensor([0.0]),
        },
    )

    payload = ARC._view_diagnostics_payload(
        [({}, {}, {}, evaluator._local_view_records)]
    )
    assert payload["contains_query_labels"] is False
    assert payload["contains_support_outcomes"] is True
    assert payload["records"][0]["support_outcome"] == {
        "exact": True,
        "shape_correct": True,
        "cell_accuracy": 1.0,
        "valid_cells": 2,
    }


def test_support_view_outcomes_fail_closed_on_query_input(tmp_path) -> None:
    evaluator = _view_evaluator(tmp_path, query_input=[[0]])
    input_sequence = _translated_sequence([[0]], row=4, column=6)
    label_sequence = _translated_sequence([[2]], row=4, column=6, label=True)

    with pytest.raises(ValueError, match="official query input"):
        evaluator.update_batch(
            {
                "inputs": input_sequence.unsqueeze(0),
                "labels": label_sequence.unsqueeze(0),
                "puzzle_identifiers": torch.tensor([1]),
            },
            {
                "preds": _translated_sequence([[2]], row=4, column=6).unsqueeze(0),
                "q_halt_logits": torch.tensor([0.0]),
            },
        )
