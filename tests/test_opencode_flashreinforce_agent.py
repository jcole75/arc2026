import asyncio
import hashlib
from types import SimpleNamespace

import pytest

from scripts import opencode_flashreinforce_agent as agent
from scripts.opencode_flashreinforce_reward import make_leave_one_out_episode


def context(label):
    return SimpleNamespace(
        label=label,
        session_url="http://127.0.0.1:8765/s/session123",
        base_url="http://127.0.0.1:8765/s/session123/v1",
        model_name="policy",
    )


def test_adapter_uses_session_path_and_never_writes_heldout_output_to_workspace(
    tmp_path, monkeypatch
):
    episode = make_leave_one_out_episode(
        task_id="identity",
        training_task={"train": [
            {"input": [[1]], "output": [[1]]},
            {"input": [[2]], "output": [[2]]},
        ]},
        holdout_index=1,
    )
    monkeypatch.setenv("FLASHREINFORCE_SCRATCH_ROOT", str(tmp_path))
    monkeypatch.setenv("FLASHREINFORCE_OPENCODE_BIN", "/fake/opencode")
    seen = {}

    def fake_run(scratch, **kwargs):
        seen["base_url"] = kwargs["base_url"]
        seen["config"] = (scratch / "opencode.json").read_text()
        seen["arc_data"] = (scratch / "arc_data.json").read_text()
        (scratch / "solver.py").write_text("def transform(grid): return grid\n")
        return {"usage": {"steps": 3}, "timed_out": False}, "", []

    monkeypatch.setattr(agent.harness, "run_opencode_agent", fake_run)
    result = asyncio.run(agent.run_episode(context(episode.label_json())))
    assert seen["base_url"] == "http://127.0.0.1:8765/s/session123"
    assert "http://127.0.0.1:8765/s/session123/v1" in seen["config"]
    assert '"test_inputs": [[[2]]]' in seen["arc_data"]
    assert '"output": [[2]]' not in seen["arc_data"]
    assert result["reward"] == 1.0
    assert result["heldout_exact"] == 1.0
    assert result["agent_steps"] == 3.0


def test_bad_session_scope_is_rejected():
    episode = make_leave_one_out_episode(
        task_id="identity",
        training_task={"train": [
            {"input": [[1]], "output": [[1]]},
            {"input": [[2]], "output": [[2]]},
        ]},
        holdout_index=0,
    )
    bad = context(episode.label_json())
    bad.session_url = "http://127.0.0.1:8765"
    with pytest.raises(RuntimeError, match="session-scoped"):
        asyncio.run(agent.run_episode(bad))


def test_unavailable_reward_raises_so_molt_drops_the_rollout(tmp_path, monkeypatch):
    episode = make_leave_one_out_episode(
        task_id="identity",
        training_task={"train": [
            {"input": [[1]], "output": [[1]]},
            {"input": [[2]], "output": [[2]]},
        ]},
        holdout_index=0,
    )
    monkeypatch.setenv("FLASHREINFORCE_SCRATCH_ROOT", str(tmp_path))

    def fake_run(scratch, **_kwargs):
        (scratch / "solver.py").write_text("def transform(grid): return grid\n")
        return {"usage": {}}, "", []

    monkeypatch.setattr(agent.harness, "run_opencode_agent", fake_run)
    monkeypatch.setattr(agent, "grade_training_episode", lambda *_args, **_kwargs: {
        "status": "timeout", "reward": None,
    })
    with pytest.raises(RuntimeError, match="reward unavailable: timeout"):
        asyncio.run(agent.run_episode(context(episode.label_json())))
