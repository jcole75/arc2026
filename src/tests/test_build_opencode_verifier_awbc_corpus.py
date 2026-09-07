import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import build_opencode_verifier_awbc_corpus as corpus  # noqa: E402


def _vector(*, passed=False, pair_passes=0, accuracy=0.0):
    return {
        "passed": passed,
        "pair_count": 2,
        "pair_passes": pair_passes,
        "mean_pair_cell_accuracy": accuracy,
        "pairs": [],
    }


def test_verifier_rank_and_advantage_are_quality_first():
    before = _vector(pair_passes=1, accuracy=0.9)
    more_pairs = _vector(pair_passes=2, accuracy=0.8)
    full_pass = _vector(passed=True, pair_passes=2, accuracy=1.0)

    assert corpus.verifier_rank(more_pairs) > corpus.verifier_rank(before)
    assert corpus.verifier_rank(full_pass) > corpus.verifier_rank(more_pairs)
    assert corpus.advantage_weight(before, full_pass) > corpus.advantage_weight(
        before, more_pairs
    )


def test_split_tasks_is_deterministic_and_disjoint():
    task_ids = [f"task-{index}" for index in range(10)]
    train_a, validation_a = corpus.split_tasks(task_ids, 0.2)
    train_b, validation_b = corpus.split_tasks(list(reversed(task_ids)), 0.2)

    assert (train_a, validation_a) == (train_b, validation_b)
    assert len(train_a) == 8
    assert len(validation_a) == 2
    assert train_a.isdisjoint(validation_a)
    assert train_a | validation_a == set(task_ids)


def test_build_example_excludes_task_id_and_test_inputs_from_messages(tmp_path):
    task_id = "secret-metadata-id"
    before_source = "def transform(grid):\n    return grid\n"
    after_source = "def transform(grid):\n    return [[2]]\n"
    before_sha = corpus.sha256_bytes(before_source.encode())
    after_sha = corpus.sha256_bytes(after_source.encode())
    state_root = tmp_path / "solver_states" / task_id
    state_root.mkdir(parents=True)
    (state_root / f"{before_sha}.py").write_text(before_source)
    (state_root / f"{after_sha}.py").write_text(after_source)
    row = {
        "task_id": task_id,
        "task_state_sha256": "a" * 64,
        "stage_file": "solver.events.jsonl",
        "event_index": 2,
        "tool": "edit",
        "state_before": {
            "solver_sha256": before_sha,
            "verifier": _vector(pair_passes=0),
        },
        "state_after": {
            "solver_sha256": after_sha,
            "verifier": _vector(passed=True, pair_passes=2, accuracy=1.0),
        },
    }
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[9]]}],
    }

    example = corpus.build_example(row, task=task, journal_root=tmp_path)
    rendered_messages = json.dumps(example["messages"])
    user = json.loads(example["messages"][1]["content"])
    assistant = json.loads(example["messages"][2]["content"])

    assert task_id not in rendered_messages
    assert [[9]] not in user.values()
    assert user["training_demonstrations"] == task["train"]
    assert assistant == {
        "action": "commit_solver",
        "base_sha256": before_sha,
        "solver_source": after_source,
    }
    assert example["metadata"]["task_id"] == task_id
