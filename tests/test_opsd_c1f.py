"""CPU checks for C1f's budget-consuming control and unconditional half-panel stop."""
import copy
import json

import pytest

from scripts.opsd.continue_c1f_h100_20261012 import choose_checkpoint, interpretation, validate_terminal_training
from scripts.opsd.half_panel import checkpoint


def receipt():
    return {"final": True, "task_disjoint": True, "kernel_profile": "torch_segmented", "rank": 16,
            "alpha": 32, "train_rows": 122, "seen_train_rows": 122, "step": 27,
            "eval_loss": .53, "baseline_eval_loss": .52, "best_eval_loss": .52, "passed_loss_gate": False}


def test_completed_control_does_not_require_loss_gain():
    validate_terminal_training({"reason": "completed", "returncode": 0}, receipt(), [])
    validate_terminal_training({"reason": "child_failed", "returncode": 2}, receipt(),
                               [{"stop_reason": "no task-disjoint eval loss improvement by gate"}])


@pytest.mark.parametrize("guard", [
    {"reason": "job_deadline", "returncode": 2},
    {"reason": "child_failed", "returncode": 1},
    {"reason": "child_failed", "returncode": 2},
])
def test_crash_timeout_or_unexplained_exit_is_not_a_control_endpoint(guard):
    with pytest.raises(ValueError, match="authorized no-gain stop"):
        validate_terminal_training(guard, receipt(), [])


@pytest.mark.parametrize("key,value", [("seen_train_rows", 121), ("rank", 32), ("step", 26),
                                     ("eval_loss", float("nan")), ("final", False)])
def test_control_waiver_preserves_complete_training_and_recipe(key, value):
    r = receipt(); r[key] = value
    with pytest.raises(ValueError, match="terminal anchor training"):
        validate_terminal_training({"reason": "completed", "returncode": 0}, r, [])


def test_checkpoint_selection_uses_best_then_step27_then_final(tmp_path):
    for name in ("final", "step_27", "best"):
        path = tmp_path / name; path.mkdir()
        for f in ("adapter_model.safetensors", "adapter_config.json"):
            (path / f).write_text("nonempty")
        assert choose_checkpoint(tmp_path) == name
    (tmp_path / "best/adapter_model.safetensors").write_bytes(b"")
    assert choose_checkpoint(tmp_path) == "step_27"


def test_half_control_stops_even_with_positive_net_and_freezes_exactly86(tmp_path):
    tasks = {str(i): {"test": [{}]} for i in range(172)}
    solutions = {t: [[[1]]] for t in tasks}
    candidate = {t: [{"attempt_1": [[1]]}] for t in tasks}
    base_submission = copy.deepcopy(candidate)
    base_submission["0"][0]["attempt_1"] = [[2]]
    rs = [{"task": t, "test_index": 0, "attempt": 1, "finish": "stop", "parsed": True,
           "usage": {"completion_tokens": 10000}} for t in tasks]
    base = tmp_path / "base"; base.mkdir()
    (base / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    (base / "submission.json").write_text(json.dumps(base_submission))
    paths = [tmp_path / n for n in ("candidate.json", "challenges.json", "solutions.json")]
    for p, value in zip(paths, (candidate, tasks, solutions)):
        p.write_text(json.dumps(value))
    assert checkpoint(rs[:85], "absent", "absent", "absent", "absent", "absent", "hash", stop_at_half=True) is None
    result = checkpoint(rs[:90], paths[0], base, paths[1], paths[2], tmp_path / "snapshot", "hash",
                        stop_at_half=True, candidate_label="C1f")
    assert result["paired"]["paired_new_solves"] == 1
    assert result["stop_requested"] is True and result["stop_at_half"] is True
    assert result["records"] == 86 and result["observed_records_at_checkpoint"] == 90
    assert len((tmp_path / "snapshot/records.jsonl").read_text().splitlines()) == 86
    assert "C1f" in result["paired_completion_lengths"]


@pytest.mark.parametrize("net,conclusion", [(-4, "hinted_data"), (-5, "train_serve_path"), (-13, "train_serve_path"), (1, "hinted_data")])
def test_interpretation_uses_the_predeclared_boundary(net, conclusion):
    assert interpretation(net) == conclusion
