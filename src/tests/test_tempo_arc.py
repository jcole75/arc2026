from __future__ import annotations

import json

import pytest

from modules.tempo_arc import (
    DEFAULT_QWEN35_SMALL_MODEL,
    HybridCritic,
    arc_reward,
    augment_arc_example,
    build_arc_prompt,
    build_leave_one_out_dataset,
    generate_candidates,
    parse_grid_from_text,
    rank_final_candidates,
    tempo_arc_solve_task,
    weighted_sft_lora_update,
)


@pytest.fixture
def simple_task():
    return {
        "id": "tempo_test",
        "train": [
            {"input": [[1, 0], [0, 0]], "output": [[0, 1], [0, 0]]},
            {"input": [[2, 0], [0, 0]], "output": [[0, 2], [0, 0]]},
            {"input": [[3, 0], [0, 0]], "output": [[0, 3], [0, 0]]},
        ],
        "test": [{"input": [[4, 0], [0, 0]]}],
    }


def test_build_arc_prompt_and_leave_one_out(simple_task):
    prompt = build_arc_prompt(simple_task, heldout_idx=1)

    assert "## Pair 1" in prompt
    assert "Output:\n02\n00" not in prompt
    assert prompt.rstrip().endswith("Output:")

    rows = build_leave_one_out_dataset(simple_task)
    assert len(rows) == 3
    assert rows[1]["target_grid"] == [[0, 2], [0, 0]]
    assert rows[1]["heldout_idx"] == 1
    assert len(rows[1]["support_train"]) == 2


def test_augment_arc_example_supports_geometry_and_color():
    example = {"input": [[1, 2], [3, 4]], "output": [[4, 3], [2, 1]]}

    rotated = augment_arc_example(example, "rot90")
    assert rotated["input"] == [[3, 1], [4, 2]]

    colored = augment_arc_example(example, {"color_map": {1: 9, 4: 0}})
    assert colored["input"][0][0] == 9
    assert colored["output"][0][0] == 0


def test_parse_grid_from_text_variants():
    assert parse_grid_from_text("```json\n[[1, 2], [3, 4]]\n```") == [[1, 2], [3, 4]]
    assert parse_grid_from_text("<think>noise</think>\nOutput:\n12\n34<|im_end|>") == [[1, 2], [3, 4]]
    assert parse_grid_from_text("020\n220\n020\n020\n220\n020<|im_end|>") == [
        [0, 2, 0],
        [2, 2, 0],
        [0, 2, 0],
        [0, 2, 0],
        [2, 2, 0],
        [0, 2, 0],
    ]
    assert parse_grid_from_text("5 2 2 12 12 34.") == [[1, 2], [3, 4]]
    assert parse_grid_from_text("no grid here") is None


def test_arc_reward_exact_partial_and_invalid():
    assert arc_reward([[1]], [[1]]) == 1.0
    assert 0.0 < arc_reward([[1, 2]], [[1, 3]]) < 1.0
    assert arc_reward(None, [[1]]) == 0.0


class FakeActor:
    def __init__(self):
        self.fit_calls = []

    def generate_candidates(self, prompts, n, modes):
        out = []
        for prompt_idx, prompt in enumerate(prompts):
            for mode in modes:
                for sample_idx in range(n):
                    text = "04\n00" if "Test" in prompt else "01\n00"
                    out.append(
                        {
                            "prompt_idx": prompt_idx,
                            "prompt": prompt,
                            "text": text,
                            "mode": mode["name"] if isinstance(mode, dict) else str(mode),
                            "sample_idx": sample_idx,
                        }
                    )
        return out

    def fit(self, examples):
        self.fit_calls.append(list(examples))


def test_generate_candidates_normalizes_custom_actor(simple_task):
    actor = FakeActor()
    prompt = build_arc_prompt(simple_task)
    candidates = generate_candidates(actor, [prompt], n=2, modes=[{"name": "sample"}])

    assert len(candidates) == 2
    assert candidates[0]["grid"] == [[0, 4], [0, 0]]
    assert candidates[0]["prompt_idx"] == 0


def test_hybrid_critic_and_ranker(simple_task):
    prompt = build_arc_prompt(simple_task, heldout_idx=0)
    critic = HybridCritic()
    critic.fit(
        [
            {
                "prompt": prompt,
                "text": "01\n00",
                "grid": [[0, 1], [0, 0]],
                "target_grid": [[0, 1], [0, 0]],
                "reward": 1.0,
                "task_context": {"train_pairs": simple_task["train"]},
            },
            {
                "prompt": prompt,
                "text": "99\n99",
                "grid": [[9, 9], [9, 9]],
                "target_grid": [[0, 1], [0, 0]],
                "reward": 0.0,
                "task_context": {"train_pairs": simple_task["train"]},
            },
        ]
    )

    ranked = rank_final_candidates(
        [
            {"prompt": prompt, "text": "01\n00", "grid": [[0, 1], [0, 0]]},
            {"prompt": prompt, "text": "01\n00", "grid": [[0, 1], [0, 0]]},
            {"prompt": prompt, "text": "99\n99", "grid": [[9, 9], [9, 9]]},
        ],
        critic,
        simple_task["train"],
    )

    assert ranked[0]["grid"] == [[0, 1], [0, 0]]
    assert ranked[0]["count"] == 2
    assert ranked[0]["score"] >= ranked[1]["score"]


def test_weighted_sft_lora_update_delegates_to_actor():
    actor = FakeActor()
    returned = weighted_sft_lora_update(actor, [{"prompt": "p", "target_grid": [[1]], "weight": 0.8}])

    assert returned is actor
    assert actor.fit_calls


def test_tempo_arc_solve_task_checkpoints_and_returns_submission(monkeypatch, tmp_path, simple_task):
    monkeypatch.setenv("TEMPO_ARC_CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setenv("TEMPO_ARC_LOO_ROLLOUTS", "1")
    monkeypatch.setenv("TEMPO_ARC_TEST_ROLLOUTS", "1")
    monkeypatch.setenv("TEMPO_ARC_ITERATIONS", "1")
    monkeypatch.setenv("TEMPO_ARC_MIN_SECONDS_FOR_UPDATE", "9999")
    actor = FakeActor()

    result = tempo_arc_solve_task(simple_task, actor, None, time_budget=10)

    assert result["best_grid"] == [[0, 4], [0, 0]]
    assert result["submission_entry"]["attempt_1"] == [[0, 4], [0, 0]]
    assert result["small_model_name"] == DEFAULT_QWEN35_SMALL_MODEL

    task_dir = tmp_path / "tempo_test"
    best_path = task_dir / "best_prediction.json"
    submission_path = task_dir / "submission.json"
    assert best_path.exists()
    assert submission_path.exists()
    saved_submission = json.loads(submission_path.read_text())
    assert saved_submission["tempo_test"][0]["attempt_1"] == [[0, 4], [0, 0]]
    assert list(task_dir.glob("*_candidates.json"))
