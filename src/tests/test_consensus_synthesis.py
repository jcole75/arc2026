from src.modules.consensus_synthesis import synthesize_consensus_attempts
from src.modules.submission_handler import make_submission_with_consensus


def _pred(grid, source, score, samples=1, symbolic_rejected=False):
    return {
        "final_decoded_grid": grid,
        "candidate_metadata": {
            "model_basename": source,
            "selection_score": score,
            "samples": [{} for _ in range(samples)],
            "symbolic_rejected": symbolic_rejected,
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


def test_crossmodel_t5gemma_policy_preserves_codet5_slot1():
    preds = [
        _pred([[9]], "codet5", 3.0),
        _pred([[9]], "codet5", 3.0),
        _pred([[9]], "codet5", 3.0),
        _pred([[8]], "codet5", 2.0),
        _pred([[1]], "t5gemma2_1b_chunk_0093", 5.0),
        _pred([[1]], "t5gemma2_1b_chunk_0093", 5.0),
        _pred([[1]], "t5gemma2_1b_chunk_0093", 5.0),
        _pred([[2]], "t5gemma2_1b_chunk_0093", 4.0),
    ]

    attempts, info = synthesize_consensus_attempts(
        preds,
        {"policy": "crossmodel_t5gemma_slot2", "primary_source": "codet5"},
    )

    assert attempts[:2] == [[[9]], [[1]]]
    assert info["slot1_source"] == "codet5"
    assert info["slot2_source"] == "t5gemma"
    assert info["t5gemma_candidate_count"] == 2


def test_qwen_giotto_policy_preserves_qwen_slot2_without_source_agreement():
    preds = [
        _pred([[9]], "qwen3_4b", 10.0),
        _pred([[8]], "qwen3_4b", 9.0),
        _pred([[1]], "giotto-longt5", -20.0),
        _pred([[2]], "giotto-longt5", -10.0),
    ]
    preds[2]["candidate_metadata"]["selection_rank"] = 1
    preds[3]["candidate_metadata"]["selection_rank"] = 2

    attempts, info = synthesize_consensus_attempts(preds, {"policy": "qwen_giotto_slots"})

    assert attempts[:2] == [[[9]], [[8]]]
    assert info["slot1_source"] == "qwen"
    assert info["slot2_source"] == "qwen"
    assert info["cross_source_agreement"] is False
    assert info["qwen_candidate_count"] == 2
    assert info["giotto_candidate_count"] == 2


def test_qwen_giotto_policy_promotes_cross_source_agreement():
    preds = [
        _pred([[9]], "qwen3_4b", 10.0),
        _pred([[8]], "qwen3_4b", 9.0),
        _pred([[7]], "qwen3_4b", 8.0),
        _pred([[7]], "giotto-longt5", -20.0),
        _pred([[1]], "giotto-longt5", -10.0),
    ]
    for rank, pred in enumerate(preds[:3], start=1):
        pred["candidate_metadata"]["selection_rank"] = rank
    preds[3]["candidate_metadata"]["selection_rank"] = 1
    preds[3]["candidate_metadata"]["giotto_occurrence_count"] = 12
    preds[4]["candidate_metadata"]["selection_rank"] = 2
    preds[4]["candidate_metadata"]["giotto_occurrence_count"] = 8

    attempts, info = synthesize_consensus_attempts(preds, {"policy": "qwen_giotto_agreement"})

    assert attempts[:2] == [[[9]], [[7]]]
    assert info["slot2_source"] == "qwen_giotto_agreement"
    assert info["cross_source_agreement"] is True


def test_qwen_giotto_policy_rejects_weak_or_deep_agreement():
    preds = [
        _pred([[9]], "qwen3_4b", 10.0),
        _pred([[8]], "qwen3_4b", 9.0),
        _pred([[7]], "qwen3_4b", 8.0),
        _pred([[7]], "giotto-longt5", -20.0),
    ]
    for rank, pred in enumerate(preds[:3], start=1):
        pred["candidate_metadata"]["selection_rank"] = rank
    preds[3]["candidate_metadata"].update(selection_rank=1, giotto_occurrence_count=4)

    attempts, info = synthesize_consensus_attempts(preds, {"policy": "qwen_giotto_agreement"})
    assert attempts[:2] == [[[9]], [[8]]]
    assert info["slot2_source"] == "qwen"

    preds[3]["candidate_metadata"]["giotto_occurrence_count"] = 12
    attempts, info = synthesize_consensus_attempts(
        preds,
        {"policy": "qwen_giotto_agreement", "qwen_giotto_agreement_qwen_top_k": 2},
    )
    assert attempts[:2] == [[[9]], [[8]]]
    assert info["slot2_source"] == "qwen"


def test_qwen_giotto_policy_falls_back_to_qwen_when_giotto_missing():
    preds = [
        _pred([[9]], "qwen3_4b", 10.0),
        _pred([[8]], "qwen3_4b", 9.0),
    ]

    attempts, info = synthesize_consensus_attempts(preds, {"policy": "qwen_giotto_slots"})

    assert attempts[:2] == [[[9]], [[8]]]
    assert info["slot2_source"] == "qwen"


def test_qwen_giotto_policy_uses_giotto_when_qwen_has_no_second_grid():
    preds = [
        _pred([[9]], "qwen3_4b", 10.0),
        _pred([[1]], "giotto-longt5", -20.0),
    ]

    attempts, info = synthesize_consensus_attempts(preds, {"policy": "qwen_giotto_agreement"})

    assert attempts[:2] == [[[9]], [[1]]]
    assert info["slot2_source"] == "giotto_fallback"


def test_sidecarrank_airv_uses_symbolic_vote_order():
    preds = [
        _pred([[9]], "codet5", 3.0, symbolic_rejected=True),
        _pred([[9]], "codet5", 3.0, symbolic_rejected=True),
        _pred([[1]], "codet5", 2.0),
        _pred([[1]], "codet5", 2.0),
        _pred([[2]], "codet5", 1.0),
    ]

    attempts, info = synthesize_consensus_attempts(
        preds,
        {
            "policy": "sidecarrank_airv",
            "sidecarrank_filter": "symbolic",
            "sidecarrank_mode": "symbolic_vote",
        },
    )

    assert attempts[:2] == [[[1]], [[2]]]
    assert info["slot2_source"] == "sidecarrank_airv"
    assert info["sidecarrank_weights"] == {"vote_rank_pct": -1.0}
    assert len(info["sidecarrank_candidate_features"]) == 3
    assert info["sidecarrank_candidate_features"][0]["allowed"] is False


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


def test_submission_with_sidecarrank_records_sidecar_metadata(tmp_path):
    predictions = {
        "task_0": [
            _pred([[9]], "codet5", 3.0, symbolic_rejected=True),
            _pred([[9]], "codet5", 3.0, symbolic_rejected=True),
            _pred([[1]], "codet5", 2.0),
            _pred([[2]], "codet5", 1.0),
        ]
    }

    submission, metadata = make_submission_with_consensus(
        predictions,
        ["task_0"],
        str(tmp_path / "submission.json"),
        {
            "policy": "sidecarrank_airv",
            "sidecarrank_filter": "symbolic",
            "sidecarrank_mode": "symbolic_vote",
        },
    )

    assert submission["task"][0]["attempt_1"] == [[1]]
    assert submission["task"][0]["attempt_2"] == [[2]]
    assert metadata["task_0"]["sidecarrank"]["policy"] == "sidecarrank_airv"
    assert metadata["task_0"]["sidecarrank_attempts"] == [[[1]], [[2]]]
    assert metadata["task_0"]["sidecarrank"]["sidecarrank_feature_count"] == 3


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
