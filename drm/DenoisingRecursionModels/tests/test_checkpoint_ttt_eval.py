from __future__ import annotations

from pathlib import Path
import copy
import types

import pytest
import torch
from torch import nn
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from dataset.build_arc_eval_suite import _parse_args, _prefix_tasks, _validate_pair
import evaluate_checkpoint
import evaluate_checkpoint_ensemble
from evaluators.arc import ARC
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pretrain
from pretrain import PretrainConfig, _resize_puzzle_embedding_if_needed, init_train_state
import torch


def test_optimizer_resume_can_append_zero_start_parameters() -> None:
    base = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2))
    source_optimizer = torch.optim.AdamW(base.parameters(), lr=1e-3)
    base(torch.randn(2, 3)).sum().backward()
    source_optimizer.step()
    saved = copy.deepcopy(source_optimizer.state_dict())

    class Extended(nn.Module):
        def __init__(self, source: nn.Sequential) -> None:
            super().__init__()
            self.base = source
            # Optional architecture features are appended as a submodule after
            # the checkpointed backbone, matching DRM's module registration
            # order.
            self.appended_gate = nn.Linear(5, 1)
            nn.init.zeros_(self.appended_gate.weight)
            nn.init.zeros_(self.appended_gate.bias)

    extended = Extended(base)
    resumed_optimizer = torch.optim.AdamW(extended.parameters(), lr=1e-3)
    pretrain._load_optimizer_state(
        resumed_optimizer,
        saved,
        allow_appended_params=True,
    )

    restored = resumed_optimizer.state_dict()
    assert len(restored["param_groups"][0]["params"]) == len(list(extended.parameters()))
    assert len(restored["state"]) == len(list(base.parameters()))
    for appended_id in restored["param_groups"][0]["params"][-2:]:
        assert appended_id not in restored["state"]


def test_optimizer_resume_rejects_append_without_explicit_permission() -> None:
    source = nn.Linear(3, 4)
    source_optimizer = torch.optim.AdamW(source.parameters(), lr=1e-3)
    saved = source_optimizer.state_dict()
    extended = nn.Sequential(source, nn.Linear(4, 2))
    resumed_optimizer = torch.optim.AdamW(extended.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="parameter count changed"):
        pretrain._load_optimizer_state(
            resumed_optimizer,
            saved,
            allow_appended_params=False,
        )


def test_eval_suite_prefixes_parent_task_ids() -> None:
    assert _prefix_tasks({"abc123": {"train": [], "test": []}}, "arc2_holdout30") == {
        "arc2_holdout30::abc123": {"train": [], "test": []}
    }


def test_eval_suite_rejects_query_solution_mismatch() -> None:
    challenges = {"task": {"train": [], "test": [{"input": [[0]]}]}}
    solutions = {"task": []}
    try:
        _validate_pair(challenges, solutions, "suite")
    except ValueError as exc:
        assert "query/solution count mismatch" in str(exc)
    else:
        raise AssertionError("expected a query/solution count mismatch")


def _eval_suite_cli_args() -> list[str]:
    return [
        "--arc2-challenges", "arc2_challenges.json",
        "--arc2-solutions", "arc2_solutions.json",
        "--arc15-challenges", "arc15_challenges.json",
        "--arc15-solutions", "arc15_solutions.json",
        "--output-dir", "eval_suite",
    ]


def test_eval_suite_defaults_to_full_offline_augmentation_count() -> None:
    assert _parse_args(_eval_suite_cli_args()).num_aug == 1000


def test_eval_suite_allows_explicit_zero_augmentation_short_mode() -> None:
    args = _parse_args([*_eval_suite_cli_args(), "--num-aug", "0"])
    assert args.num_aug == 0


def test_eval_suite_arc2_only_does_not_require_arc15_sources() -> None:
    args = _parse_args(
        [
            "--arc2-challenges", "arc2_challenges.json",
            "--arc2-solutions", "arc2_solutions.json",
            "--arc2-only",
            "--output-dir", "arc2_suite",
            "--num-aug", "300",
        ]
    )
    assert args.arc2_only is True
    assert args.arc15_challenges is None
    assert args.arc15_solutions is None
    assert args.num_aug == 300


def test_checkpoint_evaluators_accept_four_value_model_factory(monkeypatch) -> None:
    expected_model = object()

    def fake_create_model(*_args, **_kwargs):
        return expected_model, [object()], [1.0], {"step": 123}

    for module in (evaluate_checkpoint, evaluate_checkpoint_ensemble):
        monkeypatch.setattr(module, "create_model", fake_create_model)
        assert module._create_eval_model(None, None, rank=0, world_size=1) is expected_model


class _TinyCriticCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.generator = nn.Linear(2, 2, bias=False)
        self.basic_structure_predictor = nn.Linear(2, 1)


class _TinyCriticModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = _TinyCriticCore()


def _save_tiny_critic_checkpoint(
    path: Path,
    model: _TinyCriticModel,
    *,
    critic_value: float,
    generator_delta: float = 0.0,
) -> None:
    state = {
        f"model.{name}": value.detach().clone()
        for name, value in model.state_dict().items()
    }
    state["model.core.basic_structure_predictor.weight"].fill_(critic_value)
    state["model.core.basic_structure_predictor.bias"].fill_(critic_value)
    state["model.core.generator.weight"].add_(generator_delta)
    torch.save({"model_state_dict": state}, path)


def test_shared_generator_critic_loader_loads_only_matching_heads(tmp_path: Path) -> None:
    model = _TinyCriticModel()
    first = tmp_path / "critic_1.pt"
    second = tmp_path / "critic_2.pt"
    _save_tiny_critic_checkpoint(first, model, critic_value=1.0)
    _save_tiny_critic_checkpoint(second, model, critic_value=2.0)

    predictors = pretrain.load_structure_critic_predictors(
        model,
        [str(first), str(second)],
    )

    assert len(predictors) == 2
    torch.testing.assert_close(
        predictors[0].weight,
        torch.ones_like(predictors[0].weight),
    )
    torch.testing.assert_close(
        predictors[1].weight,
        torch.full_like(predictors[1].weight, 2.0),
    )
    assert all(not parameter.requires_grad for predictor in predictors for parameter in predictor.parameters())


def test_shared_generator_critic_loader_rejects_generator_changes(tmp_path: Path) -> None:
    model = _TinyCriticModel()
    changed = tmp_path / "changed_generator.pt"
    _save_tiny_critic_checkpoint(
        changed,
        model,
        critic_value=1.0,
        generator_delta=1.0,
    )

    with pytest.raises(ValueError, match="changes frozen generator tensors"):
        pretrain.load_structure_critic_predictors(model, [str(changed)])


def test_ensemble_data_path_list_parsing(tmp_path: Path) -> None:
    first = tmp_path / "fold_0"
    second = tmp_path / "fold_1"
    assert evaluate_checkpoint_ensemble._normalize_data_path_list(
        [f"{first},{second}"]
    ) == [str(first.resolve()), str(second.resolve())]
    assert evaluate_checkpoint_ensemble._normalize_data_path_list(None) is None


def test_checkpoint_resize_uses_real_task_mean_and_zero_blank() -> None:
    weights = torch.tensor(
        [
            [100.0, 100.0],  # blank row must not influence the task prior
            [1.0, 3.0],
            [5.0, 7.0],
        ]
    )
    expected = torch.empty((4, 2))
    base_model = types.SimpleNamespace(
        puzzle_emb=types.SimpleNamespace(weights=expected)
    )
    wrapped_model = types.SimpleNamespace(model=base_model)
    state_dict = {"model.puzzle_emb.weights": weights}

    _resize_puzzle_embedding_if_needed(state_dict, wrapped_model)  # type: ignore[arg-type]

    resized = state_dict["model.puzzle_emb.weights"]
    torch.testing.assert_close(resized[0], torch.zeros(2))
    torch.testing.assert_close(resized[1:], torch.tensor([[3.0, 5.0]]).expand(3, 2))


def test_fresh_stage_ignores_source_step_and_optimizer_state(monkeypatch) -> None:
    class RecordingOptimizer:
        def __init__(self) -> None:
            self.loaded_states: list[object] = []

        def load_state_dict(self, state: object) -> None:
            self.loaded_states.append(state)

    model = object()
    optimizer = RecordingOptimizer()
    source_optimizer_state = {"state": {7: {"momentum": 42.0}}}

    def fake_create_model(*_args, **_kwargs):
        return (
            model,
            [optimizer],
            [1.0e-4],
            {
                "step": 12345,
                "optimizer_state_dicts": [source_optimizer_state],
            },
        )

    monkeypatch.setattr(pretrain, "create_model", fake_create_model)
    config = types.SimpleNamespace(
        epochs=300_000,
        global_batch_size=768,
        max_steps=None,
        resume_checkpoint_state=False,
    )
    metadata = types.SimpleNamespace(total_groups=130, mean_puzzle_examples=3.5)

    state = init_train_state(config, metadata, rank=0, world_size=1)  # type: ignore[arg-type]

    assert state.model is model
    assert state.step == 0
    assert state.total_steps == int(300_000 * 130 * 3.5 / 768)
    assert state.carry is None
    assert optimizer.loaded_states == []


def test_full_ttt_airv_config_keeps_paper_scale_and_fresh_stage_invariants() -> None:
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        hydra_config = compose(config_name="cfg_full_ttt_airv_eval")
    config = PretrainConfig(**OmegaConf.to_container(hydra_config, resolve=True))  # type: ignore[arg-type]

    assert config.data_paths == config.data_paths_test
    assert config.epochs == 300_000
    assert config.eval_interval == 10_000
    assert config.epochs % config.eval_interval == 0
    snapshot_count = config.epochs // config.eval_interval
    assert snapshot_count == 30
    assert config.checkpoint_every_eval is True
    assert config.checkpoint_keep >= snapshot_count

    assert config.global_batch_size == 768
    assert config.lr == 1.0e-4
    assert config.puzzle_emb_lr == 1.0e-2
    assert config.optimizer == "adam_atan2"
    assert config.muon_lr == 0.02
    assert config.muon_momentum == 0.95
    assert config.lr_warmup_steps == 2_000
    assert config.lr_min_ratio == 1.0
    assert config.ema is True
    assert config.ema_rate == 0.999
    assert config.freeze_weights is False

    assert config.resume_checkpoint_state is False
    assert config.max_steps is None
    assert config.augment_train is False
    assert config.eval_seed is None

    assert len(config.evaluators) == 1
    evaluator_options = config.evaluators[0].__pydantic_extra__
    assert evaluator_options is not None
    assert evaluator_options["aggregated_voting"] is True
    assert evaluator_options["submission_K"] == 2
    assert 2 in evaluator_options["pass_Ks"]
    assert evaluator_options["task_group_prefixes"] == {
        "arc2_holdout30": "arc2_holdout30::",
        "arc15_hard100": "arc15_hard100::",
    }


def test_support_auxiliary_ttt_configs_retain_calibrated_objectives() -> None:
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    expected = {
        "cfg_full_ttt_airv_support_infonce_eval": {
            "loss": "infonce",
            "weight": 0.005,
        },
        "cfg_full_ttt_airv_support_vicreg_eval": {
            "loss": "vicreg",
            "weight": 0.02,
        },
        "cfg_full_ttt_airv_support_w1280_c4_vicreg_eval": {
            "loss": "vicreg",
            "weight": 0.02,
        },
    }

    for config_name, objective in expected.items():
        with initialize_config_dir(config_dir=str(config_dir), version_base=None):
            hydra_config = compose(config_name=config_name)
        config = PretrainConfig(  # type: ignore[arg-type]
            **OmegaConf.to_container(hydra_config, resolve=True)
        )

        assert config.support_context is True
        assert config.support_aux_loss == objective["loss"]
        assert config.support_aux_weight == objective["weight"]
        assert config.support_aux_warmup_steps == 2_000
        assert config.support_aux_max_examples == 4
        assert config.augment_train is False
        assert config.resume_checkpoint_state is False
        assert config.ema is True
        assert config.ema_rate == 0.999

        if config_name == "cfg_full_ttt_airv_support_w1280_c4_vicreg_eval":
            assert config.arch.hidden_size == 1280
            assert config.arch.L_cycles == 4

    assert config.support_aux_variance_weight == 1.0
    assert config.support_aux_covariance_weight == 0.01


def test_arc_task_groups_are_prefix_scoped() -> None:
    evaluator = ARC.__new__(ARC)
    evaluator.task_group_prefixes = {
        "arc2_holdout30": "arc2_holdout30::",
        "arc15_hard100": "arc15_hard100::",
    }
    assert evaluator._task_group("arc2_holdout30::16b78196") == "arc2_holdout30"
    assert evaluator._task_group("arc15_hard100::task_1") == "arc15_hard100"
    assert evaluator._task_group("unscoped") is None


@pytest.mark.parametrize(
    ("config_name", "data_suffix", "batch_size", "inference_steps", "l_cycles"),
    [
        (
            "cfg_local_arc1_smallest20b_muon_ttt",
            "arc1_smallest20b_aug4",
            16,
            16,
            4,
        ),
        (
            "cfg_local_arc1_smallest20b_muon_eval",
            "arc1_smallest20b_aug32",
            64,
            8,
            2,
        ),
        (
            "cfg_local_arc1_smallest20c_muon_ttt",
            "arc1_smallest20c_aug4",
            16,
            16,
            4,
        ),
        (
            "cfg_local_arc1_smallest20c_muon_eval",
            "arc1_smallest20c_aug32",
            64,
            8,
            2,
        ),
    ],
)
def test_muon_refinement_configs_preserve_matched_protocol(
    config_name: str,
    data_suffix: str,
    batch_size: int,
    inference_steps: int,
    l_cycles: int,
) -> None:
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        hydra_config = compose(config_name=config_name)
    config = PretrainConfig(  # type: ignore[arg-type]
        **OmegaConf.to_container(hydra_config, resolve=True)
    )

    assert config.optimizer == "muon"
    assert config.muon_lr == 0.002
    assert config.muon_momentum == 0.95
    assert config.lr == 3.0e-4
    assert config.weight_decay == 0.01
    assert config.lr_warmup_steps == 25
    assert config.ema_rate == 0.99
    assert config.seed == 42
    assert config.eval_seed == 4242
    assert config.global_batch_size == batch_size
    assert Path(config.data_paths[0]).name == data_suffix
    assert config.data_paths == config.data_paths_test
    assert config.arch.hidden_size == 256
    assert config.arch.num_heads == 8
    assert config.arch.basic_structure_aux is False
    assert config.arch.diffusion_num_inference_steps == inference_steps
    assert config.arch.L_cycles == l_cycles
