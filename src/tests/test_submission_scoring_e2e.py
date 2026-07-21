from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from src.modules.data_loader import load_data
from src.modules.scoring import score_submission
from src.modules.submission_handler import make_submission, make_submission_with_consensus, make_submission_with_vote_metadata


def _write_json(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data, indent=2))
    return path


def _toy_arc_agi2_fixture(tmp_path: Path) -> tuple[Path, Path, dict, dict]:
    challenges = {
        "alpha": {
            "train": [{"input": [[0]], "output": [[1]]}],
            "test": [{"input": [[0]]}],
        },
        "beta": {
            "train": [{"input": [[0]], "output": [[2]]}],
            "test": [{"input": [[0]]}, {"input": [[0]]}],
        },
        "gamma": {
            "train": [{"input": [[0]], "output": [[4]]}],
            "test": [{"input": [[0]]}, {"input": [[0]]}, {"input": [[0]]}],
        },
    }
    solutions = {
        "alpha": [[[1]]],
        "beta": [[[2]], [[3]]],
        "gamma": [[[4]], [[5]], [[6]]],
    }
    return (
        _write_json(tmp_path / "toy_challenges.json", challenges),
        _write_json(tmp_path / "toy_solutions.json", solutions),
        challenges,
        solutions,
    )


def _official_item_score(submission: dict, solutions: dict) -> tuple[int, int, float]:
    solved = 0
    total = 0
    for task_id, correct_outputs in solutions.items():
        for idx, correct in enumerate(correct_outputs):
            row = submission[task_id][idx]
            solved += int(row["attempt_1"] == correct or row["attempt_2"] == correct)
            total += 1
    return solved, total, solved / total


def _external_nvarc_score(challenges_path: Path, solutions_path: Path, submission: dict) -> float:
    loader_path = Path("external/nvarc_notebook/arc_loader.py").resolve()
    spec = importlib.util.spec_from_file_location("nvarc_arc_loader_for_test", loader_path)
    if spec is None or spec.loader is None:
        pytest.skip("external NVARC arc_loader.py is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dataset = module.ArcDataset.from_file(str(challenges_path)).load_replies(str(solutions_path))
    return float(dataset.validate_submission(submission))


def test_submission_write_then_score_matches_official_item_average_and_external_nvarc(tmp_path):
    challenges_path, solutions_path, _challenges, solutions = _toy_arc_agi2_fixture(tmp_path)

    predictions = {
        "alpha_0": [[[9]], [[1]]],  # correct in attempt_2
        "beta_0": [[[2]], [[9]]],  # correct in attempt_1
        "beta_1": [[[8]], [[3]]],  # correct in attempt_2
        "gamma_0": [[[4]], [[7]]],  # correct in attempt_1
        "gamma_1": [[[8]], [[9]]],  # wrong
        # gamma_2 intentionally has no predictions; writer must still emit a row.
    }
    all_task_keys = ["alpha_0", "beta_0", "beta_1", "gamma_0", "gamma_1", "gamma_2"]
    submission_path = tmp_path / "submission.json"

    submission = make_submission(predictions, all_task_keys, str(submission_path))
    reloaded = json.loads(submission_path.read_text())

    assert reloaded == submission
    assert list(reloaded) == ["alpha", "beta", "gamma"]
    assert [len(reloaded[k]) for k in ("alpha", "beta", "gamma")] == [1, 2, 3]
    for rows in reloaded.values():
        for row in rows:
            assert set(row) == {"attempt_1", "attempt_2"}

    solved, total, official_score = _official_item_score(reloaded, solutions)
    assert (solved, total, official_score) == (4, 6, pytest.approx(4 / 6))

    attempted_keys = [key for key, preds in predictions.items() if preds]
    scored = score_submission(
        str(submission_path),
        str(solutions_path),
        attempted_keys,
        challenges_path=str(challenges_path),
    )

    assert scored["submission_validation"]["valid"] is True
    stats = scored["overall_stats"]
    assert stats["official_top2_score"] == pytest.approx(official_score)
    assert stats["overall_item_top2_score"] == pytest.approx(official_score)
    assert stats["official_total_items"] == 6
    assert stats["attempted_items"] == 5

    # The legacy notebook scorer uses challenge-weighted points. Keep it
    # cross-validated so both reporting modes remain explicit.
    nvarc_points = _external_nvarc_score(challenges_path, solutions_path, reloaded)
    assert nvarc_points == pytest.approx(1 + 1 + (1 / 3))
    assert stats["overall_top2_score"] * stats["total_tasks"] == pytest.approx(nvarc_points)


def test_official_score_is_computed_from_written_submission_not_prediction_pool(tmp_path):
    challenges_path, solutions_path, _challenges, _solutions = _toy_arc_agi2_fixture(tmp_path)
    predictions = {
        "alpha_0": [[[9]], [[1]]],
        "beta_0": [[[2]]],
        "beta_1": [[[3]]],
        "gamma_0": [[[4]]],
        "gamma_1": [[[9]]],
        "gamma_2": [[[9]]],
    }
    all_task_keys = ["alpha_0", "beta_0", "beta_1", "gamma_0", "gamma_1", "gamma_2"]
    submission_path = tmp_path / "submission.json"
    make_submission(predictions, all_task_keys, str(submission_path))

    on_disk = json.loads(submission_path.read_text())
    on_disk["alpha"][0]["attempt_2"] = [[8]]
    submission_path.write_text(json.dumps(on_disk))

    # Vote metadata says alpha had the correct answer in the candidate pool,
    # but official top-2 scoring must still follow the mutated file on disk.
    vote_metadata = {
        "alpha_0": {
            "all_unique_grids": [[[1]]],
            "vote_counts": {str([[1]]): 1},
        }
    }
    scored = score_submission(
        str(submission_path),
        str(solutions_path),
        all_task_keys,
        vote_metadata=vote_metadata,
        challenges_path=str(challenges_path),
    )

    assert scored["overall_stats"]["official_top2_score"] == pytest.approx(3 / 6)
    alpha_item = next(row for row in scored["item_results"] if row["task_id"] == "alpha")
    assert alpha_item["top2_score"] == 0.0
    assert alpha_item["top_max_score"] == 1.0


def test_candidate_pool_metadata_feeds_topmax_without_changing_submission_top2(tmp_path):
    challenges_path, solutions_path, _challenges, _solutions = _toy_arc_agi2_fixture(tmp_path)
    predictions = {
        "alpha_0": [
            {
                "final_decoded_grid": [[8]],
                "candidate_metadata": {
                    "selection_algorithm": "giotto_teacher_forced_rerank",
                    "candidate_pool_grids": [[[8]], [[9]], [[1]]],
                },
            },
            {
                "final_decoded_grid": [[9]],
                "candidate_metadata": {
                    "selection_algorithm": "giotto_teacher_forced_rerank",
                    "candidate_pool_grids": [[[8]], [[9]], [[1]]],
                },
            },
        ]
    }
    all_task_keys = ["alpha_0", "beta_0", "beta_1", "gamma_0", "gamma_1", "gamma_2"]
    submission_path = tmp_path / "submission.json"

    submission, vote_metadata = make_submission_with_vote_metadata(predictions, all_task_keys, str(submission_path))

    assert submission["alpha"][0]["attempt_1"] == [[8]]
    assert submission["alpha"][0]["attempt_2"] == [[9]]
    assert [[1]] in vote_metadata["alpha_0"]["all_unique_grids"]
    assert [[1]] not in vote_metadata["alpha_0"]["selected_unique_grids"]
    assert vote_metadata["alpha_0"]["vote_counts"][str([[1]])] == 0

    scored = score_submission(
        str(submission_path),
        str(solutions_path),
        ["alpha_0"],
        vote_metadata=vote_metadata,
        challenges_path=str(challenges_path),
    )
    alpha_item = next(row for row in scored["item_results"] if row["task_id"] == "alpha")
    assert alpha_item["top2_score"] == 0.0
    assert alpha_item["top_max_score"] == 1.0


def test_missing_submission_rows_still_count_against_official_item_denominator(tmp_path):
    challenges_path, solutions_path, _challenges, _solutions = _toy_arc_agi2_fixture(tmp_path)
    partial_submission = {
        "alpha": [{"attempt_1": [[1]], "attempt_2": [[9]]}],
    }
    submission_path = tmp_path / "partial_submission.json"
    submission_path.write_text(json.dumps(partial_submission))

    scored = score_submission(
        str(submission_path),
        str(solutions_path),
        ["alpha_0"],
        challenges_path=str(challenges_path),
    )

    assert scored["submission_validation"]["valid"] is False
    assert scored["overall_stats"]["official_total_items"] == 6
    assert scored["overall_stats"]["official_top2_score"] == pytest.approx(1 / 6)
    assert len(scored["item_results"]) == 6


def test_real_arc_agi2_empty_submission_has_one_row_per_test_pair(tmp_path):
    challenges_path = Path("data/arc-agi-2_evaluation_challenges.json")
    solutions_path = Path("data/arc-agi-2_evaluation_solutions.json")
    if not challenges_path.exists() or not solutions_path.exists():
        pytest.skip("local ARC-AGI-2 evaluation files are unavailable")

    processed = load_data(str(challenges_path), limit=None)
    all_task_keys = list(processed)
    assert len(all_task_keys) == 172

    submission_path = tmp_path / "arc_agi2_empty_submission.json"
    submission = make_submission({}, all_task_keys, str(submission_path))
    scored = score_submission(
        str(submission_path),
        str(solutions_path),
        [],
        challenges_path=str(challenges_path),
    )

    assert len(submission) == 120
    assert sum(len(rows) for rows in submission.values()) == 172
    assert scored["submission_validation"]["valid"] is True
    assert scored["overall_stats"]["official_total_items"] == 172


def test_submission_oversized_grid_policy_defaults_to_clamp(tmp_path, monkeypatch):
    challenges_path, solutions_path, _challenges, _solutions = _toy_arc_agi2_fixture(tmp_path)
    monkeypatch.delenv("ARC_SUBMISSION_OVERSIZE_GRID_POLICY", raising=False)
    monkeypatch.delenv("SUBMISSION_OVERSIZE_GRID_POLICY", raising=False)

    oversized = [[1 for _ in range(31)] for _ in range(31)]
    submission_path = tmp_path / "submission_clamp.json"
    all_task_keys = ["alpha_0", "beta_0", "beta_1", "gamma_0", "gamma_1", "gamma_2"]
    submission, metadata = make_submission_with_vote_metadata(
        {"alpha_0": [oversized, [[2]]]},
        all_task_keys,
        str(submission_path),
    )

    attempt_1 = submission["alpha"][0]["attempt_1"]
    assert len(attempt_1) == 30
    assert all(len(row) == 30 for row in attempt_1)
    assert metadata["alpha_0"]["total_predictions"] == 2

    scored = score_submission(
        str(submission_path),
        str(solutions_path),
        all_task_keys,
        vote_metadata=metadata,
        challenges_path=str(challenges_path),
    )
    assert scored["submission_validation"]["valid"] is True


def test_submission_oversized_grid_policy_can_allow_invalid_grid(tmp_path):
    challenges_path, solutions_path, _challenges, _solutions = _toy_arc_agi2_fixture(tmp_path)
    oversized = [[1 for _ in range(31)] for _ in range(31)]
    submission_path = tmp_path / "submission_allow.json"

    submission = make_submission(
        {"alpha_0": [oversized, [[2]]]},
        ["alpha_0"],
        str(submission_path),
        oversize_grid_policy="allow",
    )

    assert len(submission["alpha"][0]["attempt_1"]) == 31
    scored = score_submission(
        str(submission_path),
        str(solutions_path),
        ["alpha_0"],
        challenges_path=str(challenges_path),
    )
    assert scored["submission_validation"]["valid"] is False
    assert any("grid exceeds 30x30" in err for err in scored["submission_validation"]["errors"])


def test_submission_oversized_grid_policy_can_drop_candidates(tmp_path):
    oversized = [[1 for _ in range(31)] for _ in range(31)]
    submission_path = tmp_path / "submission_drop.json"

    submission, metadata = make_submission_with_vote_metadata(
        {"alpha_0": [oversized, oversized, [[2]], [[3]]]},
        ["alpha_0"],
        str(submission_path),
        oversize_grid_policy="drop",
    )

    row = submission["alpha"][0]
    assert row["attempt_1"] == [[2]]
    assert row["attempt_2"] == [[3]]
    assert metadata["alpha_0"]["total_predictions"] == 2
    assert metadata["alpha_0"]["selected_unique_grids"] == [[[2]], [[3]]]


def test_consensus_submission_preserves_multi_test_item_rows(tmp_path):
    challenges_path, solutions_path, _challenges, _solutions = _toy_arc_agi2_fixture(tmp_path)

    def pred(grid, source, score, samples=1):
        return {
            "final_decoded_grid": grid,
            "candidate_metadata": {
                "model_basename": source,
                "selection_score": score,
                "samples": [{} for _ in range(samples)],
            },
        }

    predictions = {
        "beta_0": [
            pred([[2]], "qwen", 10.0),
            pred([[8]], "qwen", 9.0),
            pred([[2]], "codet5", 3.0, samples=2),
        ],
        "beta_1": [
            pred([[7]], "qwen", 10.0),
            pred([[3]], "qwen", 9.0),
            pred([[3]], "codet5", 3.0, samples=2),
        ],
    }
    all_task_keys = ["alpha_0", "beta_0", "beta_1", "gamma_0", "gamma_1", "gamma_2"]
    submission_path = tmp_path / "consensus_submission.json"
    submission, metadata = make_submission_with_consensus(
        predictions,
        all_task_keys,
        str(submission_path),
        {
            "policy": "agreement_gate",
            "codet5_min_agreement": 0.0,
            "codet5_margin": 0.0,
            "min_group_size": 1,
            "verbose": False,
        },
        solutions_path=str(solutions_path),
        all_task_data={},
    )

    assert list(submission) == ["alpha", "beta", "gamma"]
    assert len(submission["beta"]) == 2
    assert "beta_0" in metadata
    assert "beta_1" in metadata

    scored = score_submission(
        str(submission_path),
        str(solutions_path),
        all_task_keys,
        vote_metadata=metadata,
        challenges_path=str(challenges_path),
    )

    assert scored["submission_validation"]["valid"] is True
    beta_items = [row for row in scored["item_results"] if row["task_id"] == "beta"]
    assert len(beta_items) == 2
    assert [row["top2_score"] for row in beta_items] == [1.0, 1.0]


def test_consensus_uses_actual_task_keys_when_test_indices_are_non_contiguous():
    """Consensus must not re-key rows as cid_0..n-1; that misaligns non-zero-start indices."""

    def pred(grid, source, score, samples=1):
        return {
            "final_decoded_grid": grid,
            "candidate_metadata": {
                "model_basename": source,
                "selection_score": score,
                "samples": [{} for _ in range(samples)],
            },
        }

    # Simulate load_data skipping an invalid first test: keys start at 1.
    predictions = {
        "cid_1": [
            pred([[1]], "qwen", 10.0),
            pred([[8]], "qwen", 9.0),
        ],
        "cid_2": [
            pred([[2]], "qwen", 10.0),
            pred([[7]], "codet5", 3.0, samples=3),
        ],
    }
    all_task_keys = ["cid_1", "cid_2"]

    baseline = make_submission(predictions, all_task_keys, output_path="")
    submission, metadata = make_submission_with_consensus(
        predictions,
        all_task_keys,
        output_path=None,
        consensus_settings={
            "policy": "agreement_gate",
            "verbose": False,
            "score_if_solutions_available": False,
        },
        all_task_data={},
    )

    assert baseline["cid"][0]["attempt_1"] == [[1]]
    assert baseline["cid"][1]["attempt_1"] == [[2]]
    # Row 1 must keep cid_2 predictions, not be overwritten by cid_1.
    assert submission["cid"][0]["attempt_1"] == [[1]]
    assert submission["cid"][1]["attempt_1"] == [[2]]
    assert submission["cid"][1]["attempt_2"] != submission["cid"][0]["attempt_1"]
    assert "cid_1" in metadata
    assert "cid_2" in metadata


def test_submission_accepts_single_cell_zero_as_valid_prediction(tmp_path):
    """A true 1x1 zero answer must enter the vote pool (not be treated as a parse fallback)."""
    predictions = {
        "alpha_0": [[[0]], [[0]], [[1]]],
    }
    all_task_keys = ["alpha_0"]
    submission_path = tmp_path / "zero_answer_submission.json"

    submission, metadata = make_submission_with_vote_metadata(
        predictions,
        all_task_keys,
        str(submission_path),
    )

    assert submission["alpha"][0]["attempt_1"] == [[0]]
    assert submission["alpha"][0]["attempt_2"] == [[1]]
    assert metadata["alpha_0"]["total_predictions"] == 3
    assert metadata["alpha_0"]["vote_counts"][str([[0]])] == 2
    assert metadata["alpha_0"]["vote_counts"][str([[1]])] == 1
