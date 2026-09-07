from pathlib import Path
import hashlib
import json
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_nvarc_qwen2b_decode_frontier as verifier  # noqa: E402


def test_decode_frontier_has_batch1_through_128() -> None:
    assert verifier.BATCHES == (1, 8, 32, 64, 128)


def test_selected_prompt_recipe_reads_verified_factorized_arm() -> None:
    selection = {
        "status": "complete",
        "best_factorized_id": {"prompt_learning_rate": 1e-3, "prompt_steps": 8},
    }
    assert verifier.selected_prompt_recipe(selection) == (1e-3, 8)


@pytest.mark.parametrize(
    "selection",
    [
        {"status": "incomplete", "best_factorized_id": {"prompt_learning_rate": 1e-3, "prompt_steps": 8}},
        {"status": "complete", "best_factorized_id": None},
    ],
)
def test_selected_prompt_recipe_rejects_unverified_selection(selection: dict) -> None:
    with pytest.raises(ValueError, match="selection is incomplete"):
        verifier.selected_prompt_recipe(selection)


def test_full_verifier_requires_one_shared_adaptation_state(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "frontier"
    root.mkdir()
    (root / "FRONTIER_COMPLETE").touch()
    solutions = tmp_path / "solutions.json"
    solutions.write_text('{"task_0":[[[1]]]}\n', encoding="utf-8")
    solutions_hash = hashlib.sha256(solutions.read_bytes()).hexdigest()
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "status": "complete",
                "best_factorized_id": {"prompt_learning_rate": 1e-3, "prompt_steps": 8},
            }
        ),
        encoding="utf-8",
    )
    cache = tmp_path / "task-cache.pt"
    cache.write_bytes(b"one exact post-TTT state")
    cache_hash = hashlib.sha256(cache.read_bytes()).hexdigest()
    submission = {"task_0": [{"attempt_1": [[1]], "attempt_2": [[0]]}]}
    score = {
        "task_hits": 1,
        "total_tasks": 1,
        "query_hits": 1,
        "total_queries": 1,
    }
    matched = {
        "model": "/model",
        "challenge_sha256": "challenge",
        "task_ids": ["task_0"],
        "mode": "factorized",
        "views": [{"id": 0}],
        "virtual_tokens": 4,
        "steps": 64,
        "train_batch_size": 1,
        "train_examples": 64,
        "prompt_learning_rate": 1e-3,
        "prompt_steps": 8,
        "lora_learning_rate": 5e-5,
        "lora_r": 16,
        "lora_alpha": 16,
        "seed": 42,
        "prompt_enabled": True,
        "injection": "additive",
    }
    baseline_hash = None
    for batch in verifier.BATCHES:
        arm = root / f"factorized_decode_b{batch}"
        arm.mkdir()
        submission_path = arm / "submission.json"
        submission_path.write_text(json.dumps(submission), encoding="utf-8")
        submission_hash = hashlib.sha256(submission_path.read_bytes()).hexdigest()
        baseline_hash = baseline_hash or submission_hash
        result = {
            **matched,
            "status": "complete",
            "decode_batch_size": batch,
            "adaptation_cache_role": "write" if batch == 1 else "read",
            "submission_sha256": submission_hash,
            "score": score,
            "score_receipt": {
                "scored_after_submission_was_finalized": True,
                "solutions_sha256": solutions_hash,
            },
            "task_reports": [
                {
                    "task_id": "task_0",
                    "requested_views": 1,
                    "decode_seconds": 1.0 / batch,
                    "decode_peak_allocated_bytes": 1000 * batch,
                    "adaptation_cache_path": str(cache),
                    "adaptation_cache_sha256": cache_hash,
                    "decode_tokens_sha256": "same-tokens",
                }
            ],
        }
        (arm / "result.json").write_text(json.dumps(result), encoding="utf-8")
        (arm / "config.json").write_text(json.dumps(matched), encoding="utf-8")
        (arm / "COMPLETE").touch()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "verify",
            "--root",
            str(root),
            "--id-stop-selection",
            str(selection),
            "--solutions",
            str(solutions),
        ],
    )
    assert verifier.main() == 0
    verification = json.loads((root / "verification.json").read_text())
    assert verification["selected_decode_batch_size"] == 128
    assert verification["largest_generated_token_identical_batch"] == 128
    assert verification["largest_evaluation_score_identical_batch"] == 128
    assert verification["selected_decode_speedup_vs_batch1"] == 128.0
    assert verification["evaluation_score_identical_speedup_vs_batch1"] == 128.0
    assert {key: verification["baseline_independent_score"][key] for key in score} == score
    assert verification["baseline_submission_sha256"] == baseline_hash
