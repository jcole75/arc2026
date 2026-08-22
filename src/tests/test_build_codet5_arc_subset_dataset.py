from __future__ import annotations

import json

from scripts.build_codet5_arc_subset_dataset import build_dataset


def test_build_dataset_replays_drm_identifiers_in_native_codet5_text(tmp_path):
    challenges = {
        "task_a": {
            "train": [{"input": [[0, 1]], "output": [[1, 0]]}],
            "test": [{"input": [[0, 2]]}],
        }
    }
    solutions = {"task_a": [[[2, 0]]]}
    identifiers = ["<blank>", "arc1_easy::task_a", "arc1_easy::task_a|||t0|||0123456789"]
    challenge_path = tmp_path / "challenges.json"
    solution_path = tmp_path / "solutions.json"
    identifier_path = tmp_path / "identifiers.json"
    challenge_path.write_text(json.dumps(challenges), encoding="utf-8")
    solution_path.write_text(json.dumps(solutions), encoding="utf-8")
    identifier_path.write_text(json.dumps(identifiers), encoding="utf-8")

    dataset, manifest = build_dataset(
        challenges_path=challenge_path,
        solutions_path=solution_path,
        identifiers_path=identifier_path,
    )

    assert len(dataset["train"]) == 2
    assert len(dataset["test"]) == 1
    assert dataset["test"][0]["task_key"] == "task_a"
    assert dataset["test"][0]["prompt"].startswith("solve: train")
    assert dataset["test"][0]["correct_answer"] == " 2 1 2 20 20."
    assert manifest["tokenizer_contract"] == "original_codet5_input_and_output"
    assert manifest["evaluation_scope"] == "canonical_views_of_training_subset"
    assert manifest["target_tuned"] is True


def test_build_dataset_applies_identifier_color_and_dihedral_transform(tmp_path):
    challenges = {
        "task_a": {
            "train": [{"input": [[1, 2]], "output": [[2, 1]]}],
            "test": [{"input": [[1], [2]]}],
        }
    }
    solutions = {"task_a": [[[1], [2]]]}
    # Swap colors 1 and 2, then transpose the 2x1 query into 1x2.
    identifiers = ["arc1_easy::task_a", "arc1_easy::task_a|||t6|||0213456789"]
    challenge_path = tmp_path / "challenges.json"
    solution_path = tmp_path / "solutions.json"
    identifier_path = tmp_path / "identifiers.json"
    challenge_path.write_text(json.dumps(challenges), encoding="utf-8")
    solution_path.write_text(json.dumps(solutions), encoding="utf-8")
    identifier_path.write_text(json.dumps(identifiers), encoding="utf-8")

    dataset, _ = build_dataset(
        challenges_path=challenge_path,
        solutions_path=solution_path,
        identifiers_path=identifier_path,
    )

    transformed = dataset["train"][1]
    assert transformed["augmentation"] == "t6|||0213456789"
    assert transformed["correct_answer"] == " 2 1 2 21 21."
