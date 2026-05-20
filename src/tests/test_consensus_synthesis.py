from src.modules.consensus_synthesis import synthesize_consensus_attempts
from src.modules.submission_handler import make_submission_with_consensus


def _pred(grid, source, score, samples=1):
    return {
        "final_decoded_grid": grid,
        "candidate_metadata": {
            "model_basename": source,
            "selection_score": score,
            "samples": [{} for _ in range(samples)],
        },
    }


def test_consensus_synthesis_can_supply_second_attempt():
    preds = [
        _pred([[9]], "qwen", 10.0),
        _pred([[8]], "qwen", 9.0),
        _pred([[1, 1], [1, 0]], "codet5", 3.0, samples=3),
        _pred([[1, 1], [1, 1]], "codet5", 2.0, samples=3),
        _pred([[1, 0], [1, 1]], "codet5", 1.0, samples=3),
    ]

    attempts, info = synthesize_consensus_attempts(
        preds,
        {
            "codet5_min_agreement": 0.0,
            "codet5_margin": 0.0,
            "min_group_size": 2,
        },
    )

    assert attempts[0] == [[9]]
    assert attempts[1] == [[1, 1], [1, 1]]
    assert info["slot2_source"] == "codet5_consensus"


def test_codet5_only_consensus_does_not_use_qwen_branch():
    preds = [
        _pred([[1, 1], [1, 0]], "codet5", 3.0, samples=3),
        _pred([[1, 1], [1, 1]], "codet5", 2.0, samples=3),
        _pred([[1, 0], [1, 1]], "codet5", 1.0, samples=3),
    ]

    attempts, info = synthesize_consensus_attempts(
        preds,
        {
            "codet5_min_agreement": 0.0,
            "codet5_margin": 0.0,
            "min_group_size": 2,
        },
    )

    assert attempts[0] == [[1, 1], [1, 0]]
    assert attempts[1] == [[1, 1], [1, 1]]
    assert info["slot2_source"] == "codet5_consensus"
    assert info["qwen_consensus_count"] == 0
    assert info["qwen_consensus_agreement"] is None


def test_submission_with_consensus_uses_synthesized_attempt(tmp_path):
    predictions = {
        "task_0": [
            _pred([[9]], "qwen", 10.0),
            _pred([[8]], "qwen", 9.0),
            _pred([[1, 1], [1, 0]], "codet5", 3.0, samples=3),
            _pred([[1, 1], [1, 1]], "codet5", 2.0, samples=3),
            _pred([[1, 0], [1, 1]], "codet5", 1.0, samples=3),
        ]
    }

    submission, metadata = make_submission_with_consensus(
        predictions,
        ["task_0"],
        str(tmp_path / "submission.json"),
        {"codet5_min_agreement": 0.0, "codet5_margin": 0.0},
    )

    assert submission["task"][0]["attempt_1"] == [[9]]
    assert submission["task"][0]["attempt_2"] == [[1, 1], [1, 1]]
    assert metadata["task_0"]["consensus_synthesis"]["slot2_source"] == "codet5_consensus"


def test_submission_with_consensus_performs_symbolic_pruning(tmp_path):
    predictions = {
        "task_0": [
            _pred([[1, 2], [3, 4]], "qwen", 10.0),
            _pred([[9, 9], [9, 9]], "qwen", 9.0),  # violates color subset!
        ]
    }

    all_task_data = {
        "task_0": {
            "train": [
                {"input": [[1, 2], [3, 4]], "output": [[1, 2], [3, 4]]}
            ],
            "test": [
                {"input": [[1, 2], [3, 4]]}
            ]
        }
    }

    submission, metadata = make_submission_with_consensus(
        predictions,
        ["task_0"],
        str(tmp_path / "submission.json"),
        {"codet5_min_agreement": 0.0, "codet5_margin": 0.0},
        all_task_data=all_task_data,
    )

    # The invalid prediction was marked symbolic_rejected:
    assert predictions["task_0"][1]["candidate_metadata"]["symbolic_rejected"] is True
    # The valid prediction was NOT marked:
    assert predictions["task_0"][0]["candidate_metadata"].get("symbolic_rejected") is not True

