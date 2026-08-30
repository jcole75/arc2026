from copy import deepcopy

import pytest

from compare_qwen38_opsd_learning_curve import compare


def _evaluation(exact_tasks: int, exact_rows: int):
    dev = [f"d{i}" for i in range(8)]
    query_counts = {task_id: 2 if index < 3 else 1 for index, task_id in enumerate(dev)}
    solve_order = [*dev[3:], *dev[:3]]
    solved = set(solve_order[:exact_tasks])
    minimum_exact_rows = sum(query_counts[task_id] for task_id in solved)
    if exact_rows < minimum_exact_rows:
        raise ValueError("requested exact rows cannot contain the requested exact tasks")
    remaining_partial_hits = exact_rows - minimum_exact_rows
    partial_hits: set[tuple[str, int]] = set()
    for task_id in dev[:3]:
        if task_id not in solved and remaining_partial_hits > 0:
            partial_hits.add((task_id, 0))
            remaining_partial_hits -= 1
    if remaining_partial_hits:
        raise ValueError("requested exact rows exceed available partial-query hits")
    rows = []
    for index, task_id in enumerate(dev):
        for test_index in range(query_counts[task_id]):
            exact = task_id in solved or (task_id, test_index) in partial_hits
            target = [[index, test_index]]
            rows.append(
                {
                    "task_id": task_id,
                    "test_index": test_index,
                    "view": 0,
                    "prediction": target if exact else [[9]],
                    "target": target,
                    "exact": exact,
                    "hit_token_cap": False,
                }
            )
    task_hits = {}
    for row in rows:
        task_hits.setdefault(row["task_id"], []).append(row["exact"])
    return {
        "tasks": 8,
        "rows": len(rows),
        "exact_rows": sum(row["exact"] for row in rows),
        "parse_rows": len(rows),
        "exact_tasks": sum(all(values) for values in task_hits.values()),
        "capped_rows": 0,
        "elapsed_seconds": 100.0,
        "generated_tokens": 1000,
        "rows_detail": rows,
    }


def _arm(seed: int, scores: dict[str, tuple[int, int]]):
    train = [f"t{i}" for i in range(128)]
    dev = [f"d{i}" for i in range(8)]
    evaluations = {step: _evaluation(*score) for step, score in scores.items()}
    run = {
        "status": "complete",
        "objective": "opsd",
        "query_labels_used_for_training": False,
        "train_task_ids": train,
        "dev_task_ids": dev,
        "trace": [
            {"update": update, "task_id": train[(update - 1) % len(train)], "seconds": 1.0}
            for update in range(1, 51)
        ],
        "evaluations": evaluations,
    }
    protocol = {
        "query_labels_used_for_training": False,
        "train_task_ids": train,
        "dev_task_ids": dev,
        "checkpoints": [5, 15, 50],
        "args": {"seed": seed, "split_seed": 20260829},
    }
    return run, protocol


def test_compare_selects_only_cross_seed_consensus():
    scores = {"0": (1, 1), "5": (2, 2), "15": (3, 3), "50": (2, 2)}
    result = compare([_arm(20260829, scores), _arm(20260830, scores)])

    assert result["screen_decision"]["seed_rankings_agree"] is True
    assert result["screen_decision"]["consensus_checkpoint"] == 15
    assert result["screen_decision"]["status"].endswith("opencode_gate")
    assert result["aggregate"]["15"]["exact_task_observations"] == 6


def test_compare_requires_third_seed_when_rankings_disagree():
    first = {"0": (1, 1), "5": (3, 3), "15": (2, 2), "50": (1, 1)}
    second = {"0": (1, 1), "5": (2, 2), "15": (3, 3), "50": (1, 1)}
    result = compare([_arm(20260829, first), _arm(20260830, second)])

    assert result["screen_decision"]["seed_rankings_agree"] is False
    assert result["screen_decision"]["consensus_checkpoint"] is None
    assert result["screen_decision"]["status"] == "inconclusive_requires_third_training_seed"


def test_compare_can_reject_all_opsd_checkpoints_in_favor_of_base():
    scores = {"0": (3, 4), "5": (2, 3), "15": (3, 3), "50": (1, 2)}
    result = compare([_arm(20260829, scores), _arm(20260830, scores)])

    assert result["screen_decision"]["seed_rankings_agree"] is True
    assert result["screen_decision"]["consensus_checkpoint"] == 0
    assert result["screen_decision"]["status"] == "no_opsd_checkpoint_beats_base"


def test_compare_extends_when_both_seeds_peak_at_frozen_endpoint():
    scores = {"0": (1, 2), "5": (2, 3), "15": (2, 4), "50": (3, 4)}
    result = compare([_arm(20260829, scores), _arm(20260830, scores)])

    assert result["screen_decision"]["seed_rankings_agree"] is True
    assert result["screen_decision"]["consensus_checkpoint"] == 50
    assert result["screen_decision"]["status"] == "endpoint_peak_requires_extended_curve"


def test_compare_rejects_duplicate_training_seed():
    scores = {"0": (1, 1), "5": (2, 2), "15": (3, 3), "50": (2, 2)}
    with pytest.raises(ValueError, match="duplicate training seed"):
        compare([_arm(20260829, scores), _arm(20260829, deepcopy(scores))])
