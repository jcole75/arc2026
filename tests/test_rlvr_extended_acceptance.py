"""Focused no-GPU tests for the extended 8->32 update acceptance helper."""

import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("run_arc2_fresh_rl_pilot_20260924")


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _fixture_update(pilot, tmp_path):
    """Create the smallest complete receipt set accepted by the helper."""
    from rlvr_harness_adaptation_update import gradient_preflight

    update = tmp_path / "update_009"
    request = {
        "prompt_token_ids": [1, 2],
        "gen_token_ids": [3, 4],
        "gen_logprobs": [-0.1, -0.2],
    }
    group = {"episodes": [{"episode_id": "episode_0", "valid": True,
                            "requests": [request]}]}
    expected = gradient_preflight(group["episodes"], 65536)
    count = len(expected["requests"])
    tokens = expected["rollout_tokens"]
    audit = {
        "mean_abs": 0.01,
        "p99_abs": 0.1,
        "max_abs": 0.2,
        "max_positive": 0.2,
        "fraction_upper_capped": 0.0,
        "fraction_abs_gt_one": 0.0,
        "tokens": tokens,
        "usable_with_correction": True,
        "gradient_selection": {
            "selected_tokens": tokens,
            "selected_requests": count,
            "total_requests": count,
            "selected_fraction": 1,
            "skipped_requests": 0,
        },
    }
    result = {
        "adapter_sha256": "adapter-after-009",
        "training_runtime": {
            "kernel_profile": {
                "profile": "torch_segmented",
                "recurrent_state_detached": False,
                "delta_compute": "original Torch FP32 recurrence, BF16 output",
            }
        },
    }
    result["backend_audit"] = audit
    _write(update / "RESULT.json", result)
    _write(update / "PREFLIGHT.json", expected)
    _write(update / "BACKEND_AUDIT.json", audit)
    _write(update / "PROGRESS.json", {
        "phase": "backpropagation", "request": count, "requests": count,
    })
    previous_optimizer = tmp_path / "update_008" / "optimizer.pt"
    previous_optimizer.parent.mkdir(parents=True)
    previous_optimizer.write_bytes(b"previous")
    _write(update / "optimizer.pt", {"synthetic": True})
    return update, previous_optimizer, group, expected, audit


def test_extended_acceptance_checks_complete_receipts_and_counter(pilot, tmp_path, monkeypatch):
    evaluation = importlib.import_module("run_arc2_fresh_rl_eight_update_evaluation_20260924")
    update, previous, group, _expected, _audit = _fixture_update(pilot, tmp_path)
    calls = []

    def continuity(old_path, new_path, number, adapter_sha):
        calls.append((old_path, new_path, number, adapter_sha))

    monkeypatch.setattr(evaluation, "require_optimizer_continuity", continuity)
    pilot.require_extended_update_files(update, previous, group, 9)

    assert calls == [(previous, update / "optimizer.pt", 9, "adapter-after-009")]


def test_extended_acceptance_rejects_bad_optimizer_counter_via_helper(pilot, tmp_path, monkeypatch):
    evaluation = importlib.import_module("run_arc2_fresh_rl_eight_update_evaluation_20260924")
    update, previous, group, _expected, _audit = _fixture_update(pilot, tmp_path)

    def bad_counter(*_args):
        raise ValueError("optimizer step is not a single continuous increment")

    monkeypatch.setattr(evaluation, "require_optimizer_continuity", bad_counter)
    with pytest.raises(ValueError, match="single continuous increment"):
        pilot.require_extended_update_files(update, previous, group, 9)


@pytest.mark.parametrize("defect", ["coverage", "progress", "kernel"])
def test_extended_acceptance_rejects_incomplete_update_receipts(pilot, tmp_path, monkeypatch, defect):
    evaluation = importlib.import_module("run_arc2_fresh_rl_eight_update_evaluation_20260924")
    update, previous, group, _expected, _audit = _fixture_update(pilot, tmp_path)
    monkeypatch.setattr(evaluation, "require_optimizer_continuity", lambda *args: None)

    if defect == "coverage":
        _write(update / "PREFLIGHT.json", {
            "mode": "full_actions", "max_sequence_tokens": 65536,
            "rollout_tokens": 1, "dropped_tokens": 0,
            "requests": [{"episode": "episode_0", "request": 0,
                           "prompt_tokens": 2, "generated_tokens": 2,
                           "selected_tokens": 1}],
        })
    elif defect == "progress":
        _write(update / "PROGRESS.json", {
            "phase": "backpropagation", "request": 0, "requests": 1,
        })
    else:
        result = json.loads((update / "RESULT.json").read_text())
        result["training_runtime"]["kernel_profile"]["profile"] = "native"
        _write(update / "RESULT.json", result)

    with pytest.raises(ValueError, match="complete replay, connected gradients or numerical acceptance"):
        pilot.require_extended_update_files(update, previous, group, 9)
