from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from run_arc2_opencode_stateful_reveal_gate_v1 import (  # noqa: E402
    continuation_prompt,
    initial_reveal,
    initial_reveal_prompt,
    label_free_projection,
    protocol_namespace,
    require_stage_success,
    seed_model_workspace,
)


def sample_task() -> dict:
    return {
        "train": [
            {"input": [[1]], "output": [[2]]},
            {"input": [[3, 3]], "output": [[4, 4]]},
            {"input": [[5, 5, 5]], "output": [[6, 6, 6]]},
        ],
        "test": [{"input": [[7]]}],
    }


def runner_args(tmp_path: Path) -> argparse.Namespace:
    return protocol_namespace(
        argparse.Namespace(
            base_url="http://127.0.0.1:8000",
            model_id="qwen38-nvfp4",
            context_size=65536,
            output_limit=32768,
            total_timeout=1200,
            opencode_bin=str(tmp_path / "opencode"),
            bwrap_bin="/usr/bin/bwrap",
            opencode_variant="xhigh",
            steps_per_reveal=6,
            initial_reveal_pairs=2,
            disable_probe_prediction=True,
            concurrency=4,
            task_ids="synthetic",
            challenges=tmp_path / "challenges.json",
            solutions=tmp_path / "solutions.json",
            output_dir=tmp_path / "output",
        )
    )


def test_initial_projection_hides_future_outputs_and_test_input_from_files(
    tmp_path: Path,
) -> None:
    task = sample_task()
    revealed = initial_reveal(task, count=2)
    workspace = tmp_path / "workspace"
    projection = seed_model_workspace(
        workspace,
        task,
        revealed,
        args=runner_args(tmp_path),
        initial=True,
    )

    assert projection["train"] == [task["train"][0], task["train"][1]]
    assert projection["probe"] is None
    data = json.loads((workspace / "arc_data.json").read_text())
    assert data == {"train": [task["train"][0], task["train"][1]]}
    reveal_state = json.loads((workspace / "reveal_state.json").read_text())
    assert reveal_state == {
        "train": [task["train"][0], task["train"][1]],
        "probe": None,
    }
    model_files = "\n".join(
        path.read_text()
        for path in workspace.iterdir()
        if path.is_file() and path.name != "opencode.json"
    )
    assert "[[6, 6, 6]]" not in model_files
    assert "[[7]]" not in model_files


def test_continuation_reveals_only_current_output_and_next_input() -> None:
    task = sample_task()
    prompt = continuation_prompt(task, revealed_index=1, next_index=2)

    assert '"true_output":[[4,4]]' in prompt
    assert '"input":[[5,5,5]]' in prompt
    assert "[[6,6,6]]" not in prompt
    assert "[[7]]" not in prompt


def test_no_probe_continuation_hides_next_pair_entirely() -> None:
    task = sample_task()
    prompt = continuation_prompt(
        task,
        revealed_index=1,
        next_index=2,
        probe_prediction_enabled=False,
    )

    assert '"true_output":[[4,4]]' in prompt
    assert "[[5,5,5]]" not in prompt
    assert "[[6,6,6]]" not in prompt
    assert "probe_prediction.json" not in prompt


def test_two_pair_initial_prompt_hides_all_of_next_pair() -> None:
    task = sample_task()
    args = runner_args(Path("/tmp/two-pair-prompt-test"))
    prompt = initial_reveal_prompt(task, (0, 1), args)

    assert prompt.count("Example ") == 4  # input and output headings for two pairs
    assert "Test input 0 (shape 1x1):\n7" in prompt
    assert "\n555\n" not in prompt
    assert "\n666\n" not in prompt
    assert "NEXT_TRAINING_PROBE_JSON" not in prompt
    assert "probe_prediction.json" not in prompt


def test_projection_never_adds_test_outputs() -> None:
    task = sample_task()
    for revealed in ((0,), (0, 1), (0, 1, 2)):
        projection = label_free_projection(task, revealed)
        assert projection["test"] == [{"input": [[7]]}]
        assert all(set(row) == {"input"} for row in projection["test"])


def test_zero_event_opencode_failure_is_not_a_completed_attempt() -> None:
    with pytest.raises(RuntimeError, match="OpenCode infrastructure failure"):
        require_stage_success(
            {"model_result": {"returncode": 1, "events": 0, "error": "permission denied"}}
        )


def test_intentional_step_cap_with_events_is_a_completed_model_stage() -> None:
    require_stage_success(
        {
            "model_result": {
                "returncode": -15,
                "events": 63,
                "stopped_after_step_cap": True,
                "stop_reason": "step_cap",
                "timed_out": False,
            }
        }
    )


def test_task_budget_timeout_with_events_preserves_latest_solver_for_scoring() -> None:
    require_stage_success(
        {
            "model_result": {
                "returncode": -1,
                "events": 91,
                "timed_out": True,
                "error": "opencode timed out after 1200 seconds",
            }
        }
    )


def test_timeout_without_model_events_is_infrastructure_failure() -> None:
    with pytest.raises(RuntimeError, match="OpenCode infrastructure failure"):
        require_stage_success(
            {
                "model_result": {
                    "returncode": -1,
                    "events": 0,
                    "timed_out": True,
                    "error": "opencode timed out before first event",
                }
            }
        )


def test_nonzero_exit_without_intentional_stop_is_rejected() -> None:
    with pytest.raises(RuntimeError, match=r"returncode=-15 events=63"):
        require_stage_success(
            {
                "model_result": {
                    "returncode": -15,
                    "events": 63,
                    "stopped_after_step_cap": False,
                    "timed_out": False,
                }
            }
        )
