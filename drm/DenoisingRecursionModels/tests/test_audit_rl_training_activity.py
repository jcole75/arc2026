import json
from pathlib import Path

import pytest
import torch

from scripts.audit_rl_training_activity import audit_rl_training_activity


def _fixture(tmp_path: Path, objective: str = "topd") -> dict[str, Path]:
    source = tmp_path / "source.pt"
    checkpoint = tmp_path / "checkpoint.pt"
    metadata = tmp_path / "rl_run.json"
    metrics = tmp_path / "training_metrics.jsonl"
    source_state = {
        "model.core.weight": torch.zeros(2, 2),
        "model.core.input_denoiser.weight": torch.ones(1),
    }
    trained_state = {key: value.clone() for key, value in source_state.items()}
    trained_state["model.core.weight"][0, 0] = 0.25
    torch.save({"step": 0, "model_state_dict": source_state}, source)
    torch.save(
        {"step": 3, "total_steps": 3, "model_state_dict": trained_state},
        checkpoint,
    )
    metadata_payload = {"token_objective": objective}
    if objective == "holder":
        metadata_payload = {
            "token_objective": "reinforce",
            "holder_p_start": 2.0,
            "holder_p_end": -2.0,
            "policy_epochs": 4,
        }
    if objective == "pmpo":
        metadata_payload = {
            "token_objective": "reinforce",
            "pmpo_ess_clip_threshold": 0.1,
            "policy_epochs": 4,
        }
    if objective == "psn":
        metadata_payload = {
            "token_objective": "reinforce",
            "rollout_parameter_noise_relative_std": 0.001,
            "psn_importance_cap": 10.0,
            "policy_epochs": 1,
        }
    metadata.write_text(json.dumps(metadata_payload) + "\n")
    objective_metrics = {
        "reinforce": {
            "rl/active_group_fraction": 0.5,
        },
        "topd": {
            "rl/topd_retained_actions": 2.0,
            "rl/topd_trace_active_row_fraction": 0.5,
        },
        "dopsd": {
            "rl/dopsd_verified_row_fraction": 0.25,
            "rl/dopsd_active_row_fraction": 0.25,
            "rl/dopsd_eligible_cell_fraction": 0.1,
        },
        "holder": {
            "rl/holder_cell_log_ratio_std": 0.02,
        },
        "pmpo": {
            "rl/pmpo_p_mean": 0.8,
            "rl/pmpo_achieved_ess_fraction": 0.9,
        },
        "psn": {
            "rl/psn_token_log_ratio_abs": 0.03,
        },
        "trafl": {
            "rl/trafl_active_fraction": 0.75,
            "rl/trafl_residual_rms": 0.4,
        },
    }[objective]
    rows = [
        {
            "step": step,
            "train/optimizer_updates": step * (
                4 if objective in {"holder", "pmpo"} else 1
            ),
            "train/grad_norm": 0.1 * step,
            **objective_metrics,
        }
        for step in range(1, 4)
    ]
    metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return {
        "source_path": source,
        "checkpoint_path": checkpoint,
        "metadata_path": metadata,
        "metrics_path": metrics,
    }


@pytest.mark.parametrize(
    "objective", ["reinforce", "topd", "dopsd", "psn", "trafl"]
)
def test_activity_audit_proves_updates_and_frozen_adapter(
    tmp_path: Path, objective: str
) -> None:
    payload = audit_rl_training_activity(
        **_fixture(tmp_path, objective),
        objective=objective,
        expected_checkpoint_step=3,
        expected_total_steps=3,
        frozen_key_fragment="input_denoiser",
    )
    assert payload["status"] == "pass"
    assert payload["metric_records"] == 3
    assert payload["changed_non_frozen_tensor_count"] == 1
    assert payload["frozen_tensors_unchanged"] is True


def test_holder_activity_audit_accepts_distinct_optimizer_update_count(
    tmp_path: Path,
) -> None:
    payload = audit_rl_training_activity(
        **_fixture(tmp_path, "holder"),
        objective="holder",
        expected_checkpoint_step=3,
        expected_total_steps=3,
        expected_optimizer_updates=12,
        frozen_key_fragment="input_denoiser",
    )
    assert payload["status"] == "pass"
    assert payload["optimizer_updates"] == 12
    assert payload["activity"]["rl/holder_cell_log_ratio_std"]["max"] > 0


def test_holder_activity_audit_rejects_single_epoch_metadata(
    tmp_path: Path,
) -> None:
    paths = _fixture(tmp_path, "holder")
    metadata = json.loads(paths["metadata_path"].read_text())
    metadata["policy_epochs"] = 1
    paths["metadata_path"].write_text(json.dumps(metadata) + "\n")
    with pytest.raises(ValueError, match="repeated replay"):
        audit_rl_training_activity(
            **paths,
            objective="holder",
            expected_checkpoint_step=3,
            expected_total_steps=3,
            expected_optimizer_updates=12,
            frozen_key_fragment="input_denoiser",
        )


def test_pmpo_activity_audit_accepts_adaptive_repeated_replay(
    tmp_path: Path,
) -> None:
    payload = audit_rl_training_activity(
        **_fixture(tmp_path, "pmpo"),
        objective="pmpo",
        expected_checkpoint_step=3,
        expected_total_steps=3,
        expected_optimizer_updates=12,
        frozen_key_fragment="input_denoiser",
    )
    assert payload["status"] == "pass"
    assert payload["optimizer_updates"] == 12
    assert payload["activity"]["rl/pmpo_p_mean"]["mean"] == pytest.approx(0.8)


def test_activity_audit_rejects_unchanged_checkpoint(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    source = torch.load(paths["source_path"], weights_only=False)
    checkpoint = torch.load(paths["checkpoint_path"], weights_only=False)
    checkpoint["model_state_dict"] = source["model_state_dict"]
    torch.save(checkpoint, paths["checkpoint_path"])
    with pytest.raises(ValueError, match="no changed non-frozen"):
        audit_rl_training_activity(
            **paths,
            objective="topd",
            expected_checkpoint_step=3,
            expected_total_steps=3,
            frozen_key_fragment="input_denoiser",
        )


def test_activity_audit_rejects_frozen_adapter_drift(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    checkpoint = torch.load(paths["checkpoint_path"], weights_only=False)
    checkpoint["model_state_dict"]["model.core.input_denoiser.weight"].zero_()
    torch.save(checkpoint, paths["checkpoint_path"])
    with pytest.raises(ValueError, match="frozen model tensors changed"):
        audit_rl_training_activity(
            **paths,
            objective="topd",
            expected_checkpoint_step=3,
            expected_total_steps=3,
            frozen_key_fragment="input_denoiser",
        )


@pytest.mark.parametrize("failure", ["zero_grad", "zero_activity", "missing_step"])
def test_activity_audit_rejects_inactive_or_incomplete_training(
    tmp_path: Path, failure: str
) -> None:
    paths = _fixture(tmp_path)
    rows = [json.loads(line) for line in paths["metrics_path"].read_text().splitlines()]
    if failure == "zero_grad":
        for row in rows:
            row["train/grad_norm"] = 0.0
        pattern = "gradient norms are zero"
    elif failure == "zero_activity":
        for row in rows:
            row["rl/topd_retained_actions"] = 0.0
        pattern = "activity metric is always zero"
    else:
        rows.pop(1)
        pattern = "incomplete, duplicated, or unordered"
    paths["metrics_path"].write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    with pytest.raises(ValueError, match=pattern):
        audit_rl_training_activity(
            **paths,
            objective="topd",
            expected_checkpoint_step=3,
            expected_total_steps=3,
            frozen_key_fragment="input_denoiser",
        )
