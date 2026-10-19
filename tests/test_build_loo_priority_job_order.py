import hashlib
import json
from pathlib import Path

import pytest

from scripts.build_loo_priority_job_order import (
    build_manifest,
    priority_exploration_order,
)
from scripts.run_rlm_vision_pair import (
    _append_job_order_flag,
    validate_dynamic_loo_priority_screen,
)


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value) + "\n")


def _write_scores(path: Path, scores: dict[str, float]) -> None:
    with path.open("w") as handle:
        for task, value in scores.items():
            handle.write(json.dumps({"task_id": task, "score": {"pixel_accuracy": value}}) + "\n")


def test_priority_exploration_has_one_explorer_per_complete_five_block():
    task_ids = [f"t{i:02d}" for i in range(12)]
    scores = {task: 1.0 - index / 20 for index, task in enumerate(task_ids)}
    order, roles = priority_exploration_order(task_ids, scores, seed=7)
    assert set(order) == set(task_ids)
    assert len(order) == len(set(order))
    assert [roles[task] for task in order[:10]] == [
        "priority", "priority", "priority", "priority", "exploration",
        "priority", "priority", "priority", "priority", "exploration",
    ]
    assert order[:4] == task_ids[:4]
    assert scores[order[4]] <= scores[task_ids[7]]


def test_manifest_keeps_query_count_buckets_and_contains_label_safety(tmp_path):
    challenges = {
        "one_a": {"train": [], "test": [{"input": [[0]]}]},
        "one_b": {"train": [], "test": [{"input": [[0]]}]},
        "two_a": {"train": [], "test": [{"input": [[0]]}, {"input": [[0]]}]},
        "two_b": {"train": [], "test": [{"input": [[0]]}, {"input": [[0]]}]},
    }
    challenge_path = tmp_path / "challenges.json"
    sample1 = tmp_path / "sample1.jsonl"
    sample2 = tmp_path / "sample2.jsonl"
    _write_json(challenge_path, challenges)
    _write_scores(sample1, {"one_a": 0.9, "one_b": 0.8, "two_a": 0.1, "two_b": 0.2})
    _write_scores(sample2, {"one_a": 0.7, "one_b": 0.8, "two_a": 0.3, "two_b": 0.2})
    manifest = build_manifest(challenge_path, sample1, sample2, seed=13)
    assert manifest["task_ids"][:2] == ["two_a", "two_b"]
    assert manifest["task_ids"][2:] == ["one_a", "one_b"]
    assert manifest["query_outputs_read"] is False
    assert manifest["scores_read"] is False
    assert manifest["outcomes_read"] is False
    assert manifest["screen_inputs"]["query_labels_read"] is False
    assert manifest["challenges_sha256"] == hashlib.sha256(challenge_path.read_bytes()).hexdigest()


def test_manifest_rejects_incomplete_screen(tmp_path):
    challenge_path = tmp_path / "challenges.json"
    sample1 = tmp_path / "sample1.jsonl"
    sample2 = tmp_path / "sample2.jsonl"
    _write_json(challenge_path, {
        "a": {"train": [], "test": [{"input": [[0]]}]},
        "b": {"train": [], "test": [{"input": [[0]]}]},
    })
    _write_scores(sample1, {"a": 1.0, "b": 0.0})
    _write_scores(sample2, {"a": 1.0})
    with pytest.raises(ValueError, match="every challenge task"):
        build_manifest(challenge_path, sample1, sample2, seed=1)


def test_dynamic_screen_contract_and_runtime_manifest_path(tmp_path):
    challenges = {
        "a": {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[2]]}]}
    }
    masked = {
        "a": {"train": [], "test": [{"input": [[0]]}]}
    }
    solutions = {"a": [[[1]]]}
    challenge_path = tmp_path / "challenges.json"
    masked_path = tmp_path / "loo_masked.json"
    solution_path = tmp_path / "loo_solutions.json"
    _write_json(challenge_path, challenges)
    _write_json(masked_path, masked)
    _write_json(solution_path, solutions)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    plan = {
        "arms": [{"name": "text", "vision": False}],
        "concurrency": 15,
        "job_order": "explicit",
        "job_order_manifest": "runtime_loo_priority",
        "dynamic_loo_priority_screen": {
            "enabled": True,
            "masked_challenges": masked_path.name,
            "masked_challenges_sha256": sha(masked_path),
            "heldout_training_solutions": solution_path.name,
            "heldout_training_solutions_sha256": sha(solution_path),
            "seeds": [11, 12],
            "concurrency": 15,
            "max_tokens": 4096,
            "order_seed": 13,
        },
    }
    config = validate_dynamic_loo_priority_screen(plan, tmp_path)
    assert config["masked_challenges"] == masked_path
    run = ["python", "runner.py", "--output", str(tmp_path / "text/pilot/submission.json")]
    result = _append_job_order_flag(run, plan, tmp_path)
    manifest = result[result.index("--job-order-manifest") + 1]
    assert manifest == str(tmp_path / "text/loo_priority_screen/task_order_manifest.json")
