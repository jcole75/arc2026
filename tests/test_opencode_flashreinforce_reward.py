import hashlib
import json

import pytest

from scripts.opencode_flashreinforce_reward import (
    RewardContractError,
    episode_from_label,
    grade_training_episode,
    make_leave_one_out_episode,
    summarize_reward_records,
)


TRAINING_TASK = {
    "train": [
        {"input": [[1]], "output": [[1]]},
        {"input": [[2]], "output": [[2]]},
        {"input": [[3]], "output": [[3]]},
    ]
}


def grade(source: bytes, episode, tmp_path, **kwargs):
    return grade_training_episode(
        source,
        source_sha256=hashlib.sha256(source).hexdigest(),
        episode=episode,
        scratch_parent=tmp_path,
        timeout_seconds=kwargs.get("timeout_seconds", 5),
        bwrap_bin=kwargs.get("bwrap_bin", "/usr/bin/bwrap"),
    )


def test_episode_withholds_one_training_output_from_model_contract():
    episode = make_leave_one_out_episode(
        task_id="training-example", training_task=TRAINING_TASK, holdout_index=1
    )
    assert episode.model_task == {
        "train": [TRAINING_TASK["train"][0], TRAINING_TASK["train"][2]],
        "test": [{"input": [[2]]}],
    }
    assert set(episode.model_task["test"][0]) == {"input"}
    private = episode.host_reward_payload()
    assert private["heldout"] == TRAINING_TASK["train"][1]
    assert private["evaluation_query_labels_used"] is False
    assert episode.episode_sha256 == hashlib.sha256(
        json.dumps(private, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    reconstructed = episode_from_label(episode.label_json())
    assert reconstructed == episode


def test_episode_label_rejects_tampering():
    episode = make_leave_one_out_episode(
        task_id="training-example", training_task=TRAINING_TASK, holdout_index=1
    )
    label = episode.host_reward_payload()
    label["evaluation_query_labels_used"] = True
    with pytest.raises(RewardContractError, match="evaluation query labels"):
        episode_from_label(label)


def test_episode_rejects_eval_fields_and_bad_training_contract():
    with pytest.raises(RewardContractError, match="exactly the train key"):
        make_leave_one_out_episode(
            task_id="x",
            training_task={**TRAINING_TASK, "test": [{"input": [[9]]}]},
            holdout_index=0,
        )
    with pytest.raises(RewardContractError, match="at least two"):
        make_leave_one_out_episode(
            task_id="x", training_task={"train": TRAINING_TASK["train"][:1]}, holdout_index=0
        )


def test_identity_gets_maximum_only_with_heldout_exact(tmp_path):
    episode = make_leave_one_out_episode(
        task_id="identity", training_task=TRAINING_TASK, holdout_index=1
    )
    result = grade(b"def transform(grid): return [row[:] for row in grid]\n", episode, tmp_path)
    assert result["status"] == "scored"
    assert result["reward"] == 1.0
    assert result["heldout_exact"] is True
    assert result["model_saw_heldout_output"] is False
    assert result["evaluation_query_labels_used"] is False


def test_visible_memorizer_cannot_get_maximum_reward(tmp_path):
    episode = make_leave_one_out_episode(
        task_id="memorizer", training_task=TRAINING_TASK, holdout_index=1
    )
    source = b"def transform(grid):\n    return grid if grid != [[2]] else [[0]]\n"
    result = grade(source, episode, tmp_path)
    assert result["status"] == "scored"
    assert result["visible_exact_fraction"] == 1.0
    assert result["heldout_exact"] is False
    assert result["reward"] == pytest.approx(0.35)


def test_compile_failure_is_scored_zero_but_infrastructure_failure_is_unavailable(tmp_path):
    episode = make_leave_one_out_episode(
        task_id="compile", training_task=TRAINING_TASK, holdout_index=0
    )
    bad = grade(b"def transform(grid):\n return (\n", episode, tmp_path)
    assert bad["status"] == "scored" and bad["reward"] == 0.0
    missing = grade(
        b"def transform(grid): return grid\n", episode, tmp_path,
        bwrap_bin="/definitely/missing/bwrap",
    )
    assert missing["status"] == "unavailable" and missing["reward"] is None


def test_timeout_is_not_a_zero_reward(tmp_path):
    episode = make_leave_one_out_episode(
        task_id="timeout", training_task=TRAINING_TASK, holdout_index=0
    )
    result = grade(
        b"def transform(grid):\n    while True: pass\n",
        episode,
        tmp_path,
        timeout_seconds=0.2,
    )
    assert result["status"] == "timeout"
    assert result["reward"] is None


def test_reward_audit_gate_uses_scored_denominator():
    summary = summarize_reward_records([
        {"status": "scored", "reward": 1.0, "heldout_exact": True},
        *({"status": "scored", "reward": 0.4, "heldout_exact": False} for _ in range(9)),
        {"status": "timeout", "reward": None},
    ])
    assert summary["scored"] == 10
    assert summary["heldout_exact_rate"] == 0.1
    assert summary["initial_ten_percent_gate_passed"] is True
    assert summary["unavailable_or_timeout"] == 1
