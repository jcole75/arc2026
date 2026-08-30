from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest
import torch

from pretrain import PretrainConfig
from scripts.run_rma_arc1_router_screen import (
    ARCH,
    ARMS,
    _evaluation_specs,
    _frozen_state_audit,
    _trainable_substrings,
)


ROOT = Path(__file__).resolve().parents[1]


def test_router_config_operates_on_memory_code_with_anti_collapse() -> None:
    with initialize_config_dir(
        config_dir=str(ROOT / "configs"),
        version_base=None,
    ):
        hydra_config = compose(config_name="cfg_rma_arc1_router_screen")
    config = PretrainConfig(  # type: ignore[arg-type]
        **OmegaConf.to_container(hydra_config, resolve=True)
    )

    assert config.support_aux_loss == "vicreg"
    assert config.support_aux_representation == "refinement_memory_code"
    assert config.support_aux_router_entropy_floor == pytest.approx(
        torch.log(torch.tensor(3.0)).item()
    )
    assert config.support_aux_router_entropy_weight > 0
    assert config.support_aux_router_load_balance_weight > 0
    assert config.arch.refinement_memory_support_prefix_dropout == 1.0
    assert config.arch.refinement_memory_alignment_duplicate_wrong_stream is False


def test_infonce_arm_targets_task_separation_without_balance_pressure() -> None:
    arm = ARMS["carrier_infonce_only"]

    assert arm.auxiliary_loss == "infonce"
    assert arm.carrier_aux_weight == pytest.approx(0.2)
    assert arm.auxiliary_weight == pytest.approx(0.005)
    assert arm.entropy_weight == 0
    assert arm.load_balance_weight == 0


def test_full_code_whitening_has_compute_matched_control() -> None:
    control = ARMS["carrier_full_code_control"]
    whitening = ARMS["carrier_full_code_whitening"]

    assert control.full_code_whitening_weight == 0
    assert whitening.full_code_whitening_weight == 1
    assert control.auxiliary_weight == whitening.auxiliary_weight
    assert control.carrier_aux_weight == whitening.carrier_aux_weight
    assert control.invariance_weight == whitening.invariance_weight == 0
    assert control.entropy_weight == whitening.entropy_weight == 0


def test_full_code_decorrelation_strengthens_covariance_term() -> None:
    whitening = ARMS["carrier_full_code_whitening"]
    decorrelated = ARMS["carrier_full_code_decorrelation"]

    assert whitening.full_code_covariance_weight == pytest.approx(0.01)
    assert decorrelated.full_code_covariance_weight == pytest.approx(0.1)
    assert whitening.full_code_whitening_weight == 1
    assert decorrelated.full_code_whitening_weight == 1


def test_full_code_spectral_arm_directly_targets_rank_without_whitening() -> None:
    control = ARMS["carrier_full_code_control"]
    spectral = ARMS["carrier_full_code_spectral"]

    assert control.full_code_spectral_weight == 0
    assert spectral.full_code_spectral_weight == 1
    assert spectral.full_code_whitening_weight == 0
    assert spectral.invariance_weight == 0
    assert spectral.variance_weight == 0
    assert spectral.covariance_weight == 0


def test_task_spectral_arm_equal_weights_unique_task_codes() -> None:
    row_spectral = ARMS["carrier_full_code_spectral"]
    task_spectral = ARMS["carrier_full_code_task_spectral"]

    assert row_spectral.full_code_spectral_unique_tasks is False
    assert task_spectral.full_code_spectral_unique_tasks is True
    assert task_spectral.full_code_spectral_weight == 1
    assert task_spectral.carrier_aux_weight == row_spectral.carrier_aux_weight


def test_task_prototype_bank_arm_keeps_frozen_value_boundary() -> None:
    base = ARMS["carrier_full_code_task_spectral"]
    bank = ARMS["carrier_full_code_task_spectral_bank"]

    assert bank.full_code_spectral_unique_tasks is True
    assert bank.full_code_spectral_prototype_bank is True
    assert bank.full_code_spectral_prototype_decay == pytest.approx(0.9)
    assert _trainable_substrings(bank) == _trainable_substrings(base)


def test_strong_task_spectral_arm_changes_only_rank_strength() -> None:
    base = ARMS["carrier_full_code_task_spectral"]
    strong = ARMS["carrier_full_code_task_spectral_2p5"]

    assert strong.full_code_spectral_weight == pytest.approx(2.5)
    assert strong.full_code_spectral_unique_tasks is True
    assert strong.auxiliary_weight == base.auxiliary_weight
    assert strong.carrier_aux_weight == base.carrier_aux_weight


def test_gentle_task_spectral_arm_changes_only_rank_strength() -> None:
    base = ARMS["carrier_full_code_task_spectral"]
    gentle = ARMS["carrier_full_code_task_spectral_0p5"]

    assert gentle.full_code_spectral_weight == pytest.approx(0.5)
    assert gentle.full_code_spectral_unique_tasks is True
    assert gentle.auxiliary_weight == base.auxiliary_weight
    assert gentle.carrier_aux_weight == base.carrier_aux_weight


def test_router_task_spectral_targets_addressing_distribution_only() -> None:
    arm = ARMS["carrier_full_router_task_spectral"]

    assert arm.full_router_spectral_weight == 1
    assert arm.full_code_spectral_weight == 0
    assert arm.full_code_spectral_unique_tasks is True
    assert arm.entropy_weight == 0
    assert arm.load_balance_weight == 0


def test_value_adaptation_arm_unfreezes_only_atom_values_in_addition() -> None:
    base = ARMS["carrier_full_code_task_spectral"]
    values = ARMS["carrier_task_spectral_value_adapt"]

    assert values.train_atom_values is True
    assert base.train_atom_values is False
    assert set(_trainable_substrings(values)) - set(_trainable_substrings(base)) == {
        "refinement_memory_atoms.atom_down",
        "refinement_memory_atoms.atom_up",
    }


def test_atom_up_adaptation_arm_unfreezes_only_output_projection() -> None:
    base = ARMS["carrier_full_code_task_spectral"]
    atom_up = ARMS["carrier_task_spectral_atom_up_adapt"]

    assert atom_up.train_atom_values is False
    assert atom_up.train_atom_up_only is True
    assert set(_trainable_substrings(atom_up)) - set(_trainable_substrings(base)) == {
        "refinement_memory_atoms.atom_up",
    }


def test_spectral_alignment_arm_combines_geometry_and_functional_margin() -> None:
    base = ARMS["carrier_full_code_task_spectral"]
    aligned = ARMS["carrier_task_spectral_alignment"]

    assert aligned.full_code_spectral_weight == base.full_code_spectral_weight
    assert aligned.full_code_spectral_unique_tasks is True
    assert aligned.alignment_weight == 1
    assert aligned.alignment_duplicate_wrong_stream is True
    assert _trainable_substrings(aligned) == _trainable_substrings(base)


def test_router_evaluation_specs_apply_all_strict_c0_controls(tmp_path: Path) -> None:
    args = Namespace(
        skip_source_eval=True,
        source_checkpoint=tmp_path / "source",
        steps=7,
    )
    checkpoints = {
        name: tmp_path / name for name in ARMS
    }

    specs = _evaluation_specs(args, list(ARMS.values()), checkpoints)

    assert len(specs) == 4 * len(ARMS)
    assert {spec.arch for spec in specs} == {ARCH}
    assert {spec.name for spec in specs} == {
        f"{arm}_{condition}"
        for arm in ARMS
        for condition in ("correct", "shuffled", "no_read", "constant")
    }
    for spec in specs:
        assert "arch.refinement_memory_suppress_support_prefix=true" in spec.overrides
        assert "arch.refinement_memory_freeze_updates_at_eval=true" in spec.overrides


def test_frozen_state_audit_allows_only_router_tensors(tmp_path: Path) -> None:
    source = tmp_path / "source.pt"
    allowed = tmp_path / "allowed.pt"
    forbidden = tmp_path / "forbidden.pt"
    state = {
        "model.core.refinement_memory_atoms.code_initializer.weight": torch.zeros(2),
        "model.core.refinement_memory_atoms.atom_down": torch.ones(2),
        "model.core.support_encoder.project.2.weight": torch.zeros(2),
    }
    torch.save({"model_state_dict": state}, source)
    allowed_state = {name: value.clone() for name, value in state.items()}
    allowed_state[
        "model.core.refinement_memory_atoms.code_initializer.weight"
    ].add_(1)
    torch.save({"model_state_dict": allowed_state}, allowed)
    forbidden_state = {name: value.clone() for name, value in state.items()}
    forbidden_state["model.core.refinement_memory_atoms.atom_down"].zero_()
    torch.save({"model_state_dict": forbidden_state}, forbidden)

    audit = _frozen_state_audit(source, allowed)

    assert audit["frozen_tensors_bit_equal"] is True
    assert audit["changed_tensor_count"] == 1
    with pytest.raises(ValueError, match="frozen router checkpoint tensors changed"):
        _frozen_state_audit(source, forbidden)
