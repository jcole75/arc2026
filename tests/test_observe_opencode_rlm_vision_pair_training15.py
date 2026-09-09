import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "observe_rlm_vision_pair",
    ROOT / "scripts/observe_opencode_rlm_vision_pair_training15.py",
)
pair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pair)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_queued_matched_pair_has_both_arms_and_public_training_provenance(monkeypatch, tmp_path):
    control = tmp_path / "eval_out" / "opencode_rlm_vision_pair_training15_20260908"
    tasks = {
        "abc12345": {"train": [{"input": [[0]], "output": [[1]]}],
                     "test": [{"input": [[2]]}]},
        "def67890": {"train": [{"input": [[3]], "output": [[4]]}],
                     "test": [{"input": [[5]]}, {"input": [[6]]}]},
    }
    write_json(control / "bundle/PLAN.json", {
        "task_ids": list(tasks), "task_count": 2, "concurrency": 15,
        "model": "Qwen3.8-27B NVFP4", "challenge_sha256": "challenge-sha",
        "source": "ARC-AGI-2 public training",
        "matched_settings": "same server and seed",
    })
    write_json(control / "bundle/challenges.json", tasks)
    write_json(tmp_path / "data/arc-agi-2_training_solutions.json", {
        "abc12345": [[[1]]], "def67890": [[[6]], [[7]]],
    })
    archive = tmp_path / "runs" / "opencode_rlm_vision_pair_training15_20260908"
    monkeypatch.setattr(pair, "ROOT", tmp_path)
    monkeypatch.setattr(pair, "CONTROL", control)
    monkeypatch.setattr(pair, "ARCHIVE", archive)

    snapshot = pair.snapshot()

    assert snapshot["status"] == "queued"
    assert snapshot["scope"] == "PUBLIC TRAINING"
    assert snapshot["training_only"] is True
    assert snapshot["expected_tasks"] == 2
    assert snapshot["expected_queries"] == 3
    assert set(snapshot["completed_tasks"]) == {"text", "images"}
    assert len(snapshot["arms"]) == 2
    assert {arm["arm"] for arm in snapshot["arms"]} == {"text", "images"}
    assert all(arm["status"] == "queued" for arm in snapshot["arms"])
    assert all(arm["prediction_checkpoints"]["count"] == 0 for arm in snapshot["arms"])
    assert all(arm["visual_manifest"]["available"] is False for arm in snapshot["arms"])
    assert snapshot["source"]["query_outputs_on_remote"] is False
    assert snapshot["source"]["query_labels_used_only_host_side"] is True
    assert "PUBLIC EVALUATION" not in snapshot["provenance"]


def test_vision_observer_does_not_expire_queued_pair():
    # The pair may wait behind the full120 run for longer than the old 90 min
    # window.  A queue snapshot must remain live until both remote arms end.
    assert pair.OBSERVATION_SECONDS is None
