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
import pretrain
from pretrain import PretrainConfig, _resize_puzzle_embedding_if_needed, init_train_state


def test_drm_boundary_update_compat_supports_checkpoint_and_current_apis() -> None:
    calls: list[dict[str, object]] = []

    def old_update(carry, preds, timestep, mask_token_id, puzzle_prefix):
        calls.append({
            "carry": carry,
            "preds": preds,
            "timestep": timestep,
            "mask_token_id": mask_token_id,
            "puzzle_prefix": puzzle_prefix,
        })
        return "old-carry"

    grid = torch.tensor([[12]])
    kwargs = {
        "carry": "input-carry",
        "preds": {"preds": grid},
        "timestep": 4,
        "mask_token_id": 12,
        "puzzle_prefix": "prefix",
        "self_conditioning_weight": 0.0,
        "current_grid_tokens": grid,
        "return_grid_tokens": True,
    }
    carry, returned_grid = pretrain._update_drm_eval_carry_compat(
        old_update, kwargs, grid
    )
    assert carry == "old-carry"
    assert returned_grid is grid
    assert set(calls[0]) == {
        "carry", "preds", "timestep", "mask_token_id", "puzzle_prefix"
    }

    def new_update(carry, current_grid_tokens, return_grid_tokens=False):
        assert return_grid_tokens is True
        return "new-carry", current_grid_tokens + 1

    carry, returned_grid = pretrain._update_drm_eval_carry_compat(
        new_update, kwargs, grid
    )
    assert carry == "new-carry"
    torch.testing.assert_close(returned_grid, grid + 1)


def test_optional_drm_inference_metadata_defaults_historical_configs() -> None:
    metadata = evaluate_checkpoint._optional_drm_inference_metadata(
        types.SimpleNamespace()
    )

    assert metadata["drm_iddm"] == {
        "enabled": False,
        "lambda": 1.0,
        "transition": "hard_goal_stay_absorbing_mask_prior_flip",
    }
    assert not metadata["drm_running_confidence_remasking"]["enabled"]
    assert not metadata["drm_spatial_frontier"]["enabled"]
    assert metadata["drm_spatial_frontier"]["frontier"] == (
        "minimum_chebyshev_radius_then_confidence"
    )
    assert metadata["drm_stability_weighted_decoding"]["penalty"] == 5.0
    assert metadata["drm_time_annealed_perturbation_sampling"] == {
        "enabled": False,
        "maximum_scale": 0.2,
        "mixing_coefficient": 0.9,
        "start_remaining_fraction": 0.9,
        "end_remaining_fraction": 0.3,
        "schedule": "cosine",
        "quality_guards": (
            "per_example_mean_std_rescale_and_per_token_norm_projection"
        ),
    }


def test_optional_drm_inference_metadata_preserves_explicit_values() -> None:
    metadata = evaluate_checkpoint._optional_drm_inference_metadata(
        types.SimpleNamespace(
            diffusion_inference_iddm=True,
            diffusion_inference_iddm_lambda=0.25,
            diffusion_inference_running_confidence_remasking=True,
            diffusion_inference_spatial_frontier=True,
            diffusion_inference_stability_weighted_decoding=True,
            diffusion_inference_stability_penalty=2.5,
            diffusion_inference_time_annealed_perturbation=True,
            diffusion_inference_taps_maximum_scale=0.1,
            diffusion_inference_taps_mixing_coefficient=0.8,
            diffusion_inference_taps_start_remaining_fraction=0.7,
            diffusion_inference_taps_end_remaining_fraction=0.2,
            diffusion_inference_taps_schedule="linear",
        )
    )

    assert metadata["drm_iddm"]["enabled"]
    assert metadata["drm_iddm"]["lambda"] == 0.25
    assert metadata["drm_running_confidence_remasking"]["enabled"]
    assert metadata["drm_spatial_frontier"]["enabled"]
    assert metadata["drm_stability_weighted_decoding"]["enabled"]
    assert metadata["drm_stability_weighted_decoding"]["penalty"] == 2.5
    taps = metadata["drm_time_annealed_perturbation_sampling"]
    assert taps["enabled"]
    assert taps["maximum_scale"] == 0.1
    assert taps["mixing_coefficient"] == 0.8
    assert taps["start_remaining_fraction"] == 0.7
    assert taps["end_remaining_fraction"] == 0.2
    assert taps["schedule"] == "linear"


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


def test_conjoint_50k_continuation_uses_the_resumed_cosine_floor() -> None:
    schedule = dict(
        base_lr=3e-5,
        num_warmup_steps=2_000,
        num_training_steps=1_650_000,
        min_ratio=0.2,
    )
    start = pretrain.cosine_schedule_with_warmup_lr_lambda(
        1_600_000, **schedule
    )
    checkpoint_45k = pretrain.cosine_schedule_with_warmup_lr_lambda(
        1_645_000, **schedule
    )
    endpoint = pretrain.cosine_schedule_with_warmup_lr_lambda(
        1_650_000, **schedule
    )

    assert start == pytest.approx(6.054468794976839e-6)
    assert checkpoint_45k == pytest.approx(6.000545096384857e-6)
    assert endpoint == pytest.approx(6e-6)
    assert start > checkpoint_45k > endpoint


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
    args = _parse_args(_eval_suite_cli_args())
    assert args.num_aug == 1000
    assert args.arc2_group_name == "arc2_holdout30"
    assert args.arc15_group_name == "arc15_hard100"
    assert args.arc15_task_limit == 0


def test_eval_suite_accepts_full_arc2_metric_group() -> None:
    args = _parse_args(
        [*_eval_suite_cli_args(), "--arc2-group-name", "arc2_full120"]
    )
    assert args.arc2_group_name == "arc2_full120"


def test_eval_suite_accepts_fixed_label_independent_arc15_hard20() -> None:
    args = _parse_args(
        [
            *_eval_suite_cli_args(),
            "--arc15-group-name",
            "arc15_hard20",
            "--arc15-task-limit",
            "20",
        ]
    )
    assert args.arc15_group_name == "arc15_hard20"
    assert args.arc15_task_limit == 20


def test_eval_suite_allows_explicit_zero_augmentation_short_mode() -> None:
    args = _parse_args([*_eval_suite_cli_args(), "--num-aug", "0"])
    assert args.num_aug == 0


def test_conjoint_primary_ttt_disables_auxiliary_and_input_corruption() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_conjoint50k_full_eval.sh"
    ).read_text(encoding="utf-8")
    primary = launcher.split(
        'if test "$arm" = input_denoising_lite_no_aux; then', 1
    )[1].split(
        'elif test "$arm" = input_denoising_lite_continued_aux; then', 1
    )[0]
    assert "arch.input_denoising_aux_weight=0.0" in primary
    assert "arch.input_denoising_clean_probability=1.0" in primary
    assert 'expected_clean_probability=1.0' in primary


def test_conjoint_practical_ttt_anneals_to_clean_input_objective() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_conjoint50k_full_eval.sh"
    ).read_text(encoding="utf-8")
    annealed = launcher.split(
        'elif test "$arm" = input_denoising_lite_annealed_aux; then', 1
    )[1].split(
        'elif test "$arm" = input_denoising_lite_continued_aux; then', 1
    )[0]
    assert "arch.input_denoising_anneal_start_fraction=0.5" in annealed
    assert "arch.input_denoising_anneal_end_fraction=0.9" in annealed
    assert "expected_aux=0.03" in annealed
    assert "expected_clean_probability=0.5" in annealed
    assert "audit_finetune_input_denoising_endpoint.py" in launcher
    assert 'input_denoising_endpoint_audit.json' in launcher
    assert '--expected-step "$TTT_STEPS"' in launcher
    assert "scripts/compare_arc_shape_diagnostics.py" in launcher
    assert "paired_shape" in launcher
    assert "compare_shape_reports post_ttt matched_control" in launcher
    assert "assert len(submission) == 220" in launcher
    assert "assert len(queries) == 272" in launcher
    assert "'arc2_full120': 172" in launcher
    assert "'arc2_full120': 120" in launcher
    assert "{query['task_name'] for query in queries} == set(submission)" in launcher


def test_conjoint_evaluator_fails_closed_on_stale_annealing_code() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_conjoint50k_full_eval.sh"
    ).read_text(encoding="utf-8")

    assert "EVALUATOR_CODE_AUDIT_COMPLETE" in launcher
    assert "evaluator_code_audit.json" in launcher
    assert 'if ! test -f "$RUN_ROOT/EVALUATOR_CODE_AUDIT_COMPLETE"' not in launcher
    assert "_input_denoising_anneal_scale" in launcher
    assert "from models.recursive_reasoning import rm" in launcher
    assert "from scripts.compare_arc_candidate_ranks import" in launcher
    assert 'assert "paired_samples" in rank_signature.parameters' in launcher
    assert 'assert "seed" in rank_signature.parameters' in launcher
    assert 'assert "input_denoising_aux_scale" in model_source' in launcher
    assert "_optional_drm_inference_metadata(types.SimpleNamespace())" in launcher
    assert 'json.dumps(historical_inference_metadata, allow_nan=False)' in launcher
    assert '"historical_inference_report_compatibility"' in launcher
    assert "from scripts.analyze_arc_submission import analyze" in launcher
    assert 'shape_smoke["groups"]["group"]["top2_exact"] == 1.0' in launcher
    assert '"clean_tail_start": 0.0' in launcher
    assert '"clean_endpoint": 0.0' in launcher
    assert '"inference_input_denoising": False' in launcher
    for path in (
        'Path("finetune_checkpoint.py")',
        'Path("evaluate_checkpoint.py")',
        'Path("models/drm_rl.py")',
        'Path("scripts/summarize_conjoint_full_eval.py")',
        'Path("scripts/compare_arc_candidate_ranks.py")',
        'Path("scripts/compare_arc_shape_diagnostics.py")',
        'Path("scripts/analyze_arc_submission.py")',
        'Path("scripts/audit_ttt_data_separation.py")',
    ):
        assert path in launcher


def test_conjoint_health_monitor_emits_each_shared_milestone() -> None:
    monitor = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "monitor_gh200_w2048_conjoint_training_health.sh"
    ).read_text(encoding="utf-8")

    assert 'for step in "${STEPS[@]}"; do' in monitor
    assert 'for arm in input_denoising_lite matched_control; do' in monitor
    assert 'common_to${step}_comparison.json' in monitor
    assert 'latest_matched_training_health_comparison.json' in monitor
    assert 'common_to1650000_comparison.json' in monitor


def test_signal_rich_ttt_is_a_prespecified_full_suite_three_arm_screen() -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    launcher = (scripts / "run_gh200_w2048_signal_rich_ttt.sh").read_text(
        encoding="utf-8"
    )
    summarizer = (scripts / "summarize_signal_rich_ttt.py").read_text(
        encoding="utf-8"
    )
    monitor = (scripts / "monitor_gh200_w2048_signal_rich_ttt.sh").read_text(
        encoding="utf-8"
    )

    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in launcher
    assert "arc15_hard100_arc2_full120_aug32_seed20260808" in launcher
    assert "[uniform]=0.0" in launcher and "[uniform]=1.0" in launcher
    assert "[middle]=0.45" in launcher and "[middle]=0.55" in launcher
    assert "[high]=0.5" in launcher and "[high]=1.0" in launcher
    assert "for arm in uniform middle high" in launcher
    assert "for target in 3500 6250" in launcher
    assert "for arm in uniform high" in launcher
    assert "+arch.diffusion_training_timestep_min_fraction" in launcher
    assert "+arch.diffusion_training_timestep_max_fraction" in launcher
    assert "global_batch_size=\"$TTT_BATCH\"" in launcher
    assert "augment_train=true" in launcher
    assert "augment_dihedral=true" in launcher
    assert "augment_color=true" in launcher
    assert "augment_translate=true" in launcher
    assert "TP_GRPO_INSPIRED_RL_COMPLETE" in launcher
    assert "CONJOINT_RL_TRANSFER_FACTORIAL_COMPLETE" in launcher
    assert "query_labels_used_for_arm_continuation\": False" in summarizer
    assert "EXPECTED = {" in summarizer
    assert '625: {"uniform", "middle", "high"}' in summarizer
    assert '6250: {"uniform", "high"}' in summarizer
    assert "SIGNAL_RICH_TTT_COMPLETE" in monitor
    assert "tmux has-session" in monitor
    assert "watchdog_restart" in monitor


def test_conjoint_checkpoint_retention_and_eval_handoff_are_fail_closed() -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    training = (scripts / "run_gh200_w2048_conjoint_input_output_50k.sh").read_text(
        encoding="utf-8"
    )
    evaluator = (scripts / "run_gh200_w2048_conjoint50k_full_eval.sh").read_text(
        encoding="utf-8"
    )
    monitor = (scripts / "monitor_gh200_w2048_conjoint_checkpoints.sh").read_text(
        encoding="utf-8"
    )

    assert "checkpoint_interval_steps=5000" in training
    assert "checkpoint_keep=12" in training
    treatment = training.index("run_arm input_denoising_lite")
    control = training.index("run_arm matched_control")
    complete = training.index('touch "$RUN_ROOT/CONJOINT_50K_PRETRAIN_COMPLETE"')
    assert treatment < control < complete

    assert "'resume_checkpoint','resume_step'" in evaluator
    assert "manifest['resume_step']==manifest['start_step']" in evaluator
    assert "manifest['resume_checkpoint']==manifest['source_checkpoint']" in evaluator
    assert "'uninterrupted_from_start':True" in evaluator

    assert (
        'while ! test -f "$PRETRAIN_RUN/CONJOINT_50K_PRETRAIN_COMPLETE"'
        in evaluator
    )
    assert (
        'while ! test -f "$PRETRAIN_RUN/CHECKPOINT_AUDITS_COMPLETE"'
        in evaluator
    )
    pretrain_wait = evaluator.index("CONJOINT_50K_PRETRAIN_COMPLETE")
    audit_wait = evaluator.index("CHECKPOINT_AUDITS_COMPLETE")
    zero_shot = evaluator.index("for arm in source matched_control input_denoising_lite")
    assert pretrain_wait < audit_wait < zero_shot

    assert (
        "STEPS=(1605000 1610000 1615000 1620000 1625000 1630000 "
        "1635000 1640000 1645000 1650000)"
        in monitor
    )
    assert 'touch "$RUN_ROOT/CHECKPOINT_AUDITS_COMPLETE"' in monitor
    assert "for attempt in 1 2 3 4 5" in monitor
    assert '--output "$temporary"' in monitor
    assert 'mv "$temporary" "$out"' in monitor


def test_conjoint_launcher_reuses_validated_metrics_path_parser() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_conjoint50k_full_eval.sh"
    ).read_text(encoding="utf-8")

    # _row is exercised with the real evals/<stage>/<arm>/airvN/step_N shape
    # in test_summarize_conjoint_full_eval. Keep both launcher summary passes
    # on that parser instead of duplicating brittle negative path offsets.
    assert launcher.count(
        "from scripts.summarize_conjoint_full_eval import _row"
    ) == 3
    assert launcher.count("rows.append(_row(p))") == 2
    assert "p.parts[-2].removeprefix('airv')" not in launcher


def test_conjoint_airv128_confirmation_includes_fixed_auxiliary_control() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_conjoint50k_full_eval.sh"
    ).read_text(encoding="utf-8")
    confirmation = launcher.split("PY_CONFIRMATION_ARMS", 2)[1]
    assert "decision['qualifying_treatments']" in confirmation
    assert "decision['fixed_aux_control']" in confirmation
    assert "dict.fromkeys(arms)" in confirmation


def test_conjoint_early_local_eval_is_a_matched_fail_closed_handoff() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_local_w2048_conjoint_treatment_early_full_eval.sh"
    ).read_text(encoding="utf-8")

    assert (
        "SOURCE_SHA256="
        "760518d5b5fd84fa0cade62166f16c87d1f7db8496df4e8ee02b58ccad706d81"
        in launcher
    )
    assert '--forbidden-model-key-fragment input_denoiser' in launcher
    assert '--required-model-key-fragment input_denoiser' in launcher
    assert '--expected-required-key-count 28' in launcher
    assert 'manifest["resume_step"] == 1_600_000' in launcher
    assert 'manifest["realized_examples_per_batch"] == [51, 10, 3]' in launcher
    assert 'audit["query_labels_used_for_ttt"] is False' in launcher
    assert 'audit["manifests"]["airv32"]["sha256"]' in launcher

    # Both source and treatment use exactly the same data, batch, seed,
    # remasking, and ranking depth. Only config/checkpoint/embedded step differ.
    assert launcher.count('global_batch_size="$EVAL_BATCH"') == 2
    assert launcher.count('"data_paths=[$EVAL_DATA]"') == 2
    assert launcher.count('"data_paths_test=[$EVAL_DATA]"') == 2
    assert launcher.count('eval_seed="$EVAL_SEED"') == 2
    assert launcher.count(
        'arch.diffusion_inference_confidence_masking=false'
    ) == 2
    assert launcher.count('"evaluators.0.pass_Ks=[1,2,5,10,32]"') == 2
    assert launcher.index("SOURCE_OUT=") < launcher.index("REMOTE_COMPLETE=")
    assert "wait_for_local_cuda" in launcher
    assert 'touch "$RUN_ROOT/LOCAL_SOURCE_EVAL_COMPLETE"' in launcher
    assert 'touch "$RUN_ROOT/LOCAL_EARLY_EVAL_COMPLETE"' in launcher
    assert "scripts/compare_arc_candidate_ranks.py" in launcher
    assert '"$SOURCE_EVALUATOR_DIR/candidate_diagnostics.json"' in launcher
    assert '"$TREATMENT_EVALUATOR_DIR/candidate_diagnostics.json"' in launcher
    assert 'source_vs_treatment_candidate_ranks.json' in launcher
    assert launcher.count("scripts/analyze_arc_submission.py") == 2
    assert 'SOURCE_SHAPE_REPORT="$RUN_ROOT/source_shape_diagnostic.json"' in launcher
    assert (
        'TREATMENT_SHAPE_REPORT="$RUN_ROOT/treatment_shape_diagnostic.json"'
        in launcher
    )


def test_conjoint_full_evaluator_writes_shape_diagnostic_for_every_arm() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_conjoint50k_full_eval.sh"
    ).read_text(encoding="utf-8")

    evaluate_one = launcher.split("evaluate_one() {", 1)[1].split(
        "declare -A CONFIGS", 1
    )[0]
    assert "scripts/analyze_arc_submission.py" in evaluate_one
    assert 'submission_shape_diagnostic.json' in evaluate_one
    assert '--solutions "$data/test_puzzles.json"' in evaluate_one


def test_conjoint_airv128_feature_detects_optional_raw_view_export() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_conjoint50k_full_eval.sh"
    ).read_text(encoding="utf-8")

    assert "SAVE_VIEW_DIAGNOSTICS_SUPPORTED" in launcher
    assert "inspect.signature(ARC).parameters" in launcher
    assert 'test "$SAVE_VIEW_DIAGNOSTICS_SUPPORTED" = true' in launcher
    assert 'eval_overrides+=("+evaluators.0.save_view_diagnostics=true")' in launcher
    assert 'if test -s "$evaluator_dir/view_diagnostics.json"; then' in launcher
    assert "AIRV-$views complete without optional raw-view prefix replay" in launcher


def test_conjoint_endpoint_prefetch_validates_before_atomic_promotion() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "prefetch_local_w2048_conjoint_treatment_endpoint.sh"
    ).read_text(encoding="utf-8")

    assert 'REMOTE_COMPLETE="$REMOTE_RUN/PRETRAIN_COMPLETE"' in launcher
    assert 'STAGING="$MODEL_ROOT/.step_1650000.prefetch"' in launcher
    assert 'manifest["arm"] == "input_denoising_lite"' in launcher
    assert 'manifest["resume_step"] == 1_600_000' in launcher
    assert 'manifest["final_checkpoint_sha256"] == actual' in launcher
    assert launcher.index('PY_VALIDATE') < launcher.index('mv "$STAGING" "$FINAL"')
    assert 'test "$staging_sha" = "$final_sha"' in launcher
    assert 'touch "$RUN_ROOT/TREATMENT_ENDPOINT_PREFETCH_COMPLETE"' in launcher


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


@pytest.mark.parametrize(
    "module",
    (evaluate_checkpoint, evaluate_checkpoint_ensemble),
)
def test_checkpoint_evaluator_construction_fails_closed(module, monkeypatch) -> None:
    def fail(*_args, **_kwargs):
        raise ValueError("bad evaluator config")

    monkeypatch.setattr(module, "create_evaluators", fail)
    with pytest.raises(RuntimeError, match="Failed to instantiate evaluators"):
        module._create_evaluators_or_raise(object(), object())


def test_ensemble_step_override_is_authoritative_for_one_checkpoint() -> None:
    assert evaluate_checkpoint_ensemble._resolve_checkpoint_step(
        "step_10",
        override=25,
        checkpoint_count=1,
    ) == 25
    assert evaluate_checkpoint_ensemble._resolve_checkpoint_step(
        "step_10",
        override=None,
        checkpoint_count=2,
    ) == 10
    with pytest.raises(ValueError, match="single checkpoint"):
        evaluate_checkpoint_ensemble._resolve_checkpoint_step(
            "step_10",
            override=25,
            checkpoint_count=2,
        )


def test_ensemble_rebind_requires_an_explicit_evaluator_contract() -> None:
    calls: list[tuple[str, object]] = []

    class Rebindable:
        def rebind_data_path(self, data_path, metadata) -> None:
            calls.append((data_path, metadata))

    metadata = object()
    evaluate_checkpoint_ensemble._rebind_evaluators(
        [Rebindable()], "/tmp/views", metadata
    )
    assert calls == [("/tmp/views", metadata)]

    with pytest.raises(TypeError, match="cannot rebind"):
        evaluate_checkpoint_ensemble._rebind_evaluators(
            [object()], "/tmp/views", metadata
        )


def test_query_label_availability_is_read_from_dataset_manifests(
    tmp_path: Path,
) -> None:
    labeled = tmp_path / "labeled"
    challenge_only = tmp_path / "challenge_only"
    labeled.mkdir()
    challenge_only.mkdir()
    (challenge_only / "submission_dataset_manifest.json").write_text(
        '{"query_labels_available": false}', encoding="utf-8"
    )

    assert pretrain.query_labels_available_for_data_paths([str(labeled)]) is True
    assert (
        pretrain.query_labels_available_for_data_paths([str(challenge_only)])
        is False
    )
    with pytest.raises(ValueError, match="mix labeled and challenge-only"):
        pretrain.query_labels_available_for_data_paths(
            [str(labeled), str(challenge_only)]
        )


def test_challenge_only_trajectory_metadata_is_scrubbed() -> None:
    trajectory = {
        "inputs": torch.tensor([1]),
        "labels": torch.tensor([2]),
        "predictions": torch.tensor([[2]]),
        "is_final_correct": True,
        "is_any_step_correct": True,
        "correct_steps": [1],
        "first_correct_step": 1,
    }

    scrubbed = pretrain._scrub_query_label_trajectory_fields(trajectory)

    assert scrubbed["query_labels_available"] is False
    assert scrubbed["inputs"].tolist() == [1]
    assert scrubbed["predictions"].tolist() == [[2]]
    for key in (
        "labels",
        "is_final_correct",
        "is_any_step_correct",
        "correct_steps",
        "first_correct_step",
    ):
        assert key not in scrubbed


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


def test_dev50_input_denoising_config_uses_only_fixed_small_groups() -> None:
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        hydra_config = compose(
            config_name=(
                "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_"
                "input_denoising_arc15hard20_arc2holdout30_eval"
            )
        )
    config = PretrainConfig(  # type: ignore[arg-type]
        **OmegaConf.to_container(hydra_config, resolve=True)
    )

    assert config.arch.hidden_size == 2048
    options = config.evaluators[0].__pydantic_extra__
    assert options is not None
    assert options["task_group_prefixes"] == {
        "arc15_hard20": "arc15_hard20::",
        "arc2_holdout30": "arc2_holdout30::",
    }
    assert options["pass_Ks"] == [1, 2, 5, 10, 32]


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


def test_self_generated_error_launcher_pairs_proseco_with_dual_denoising() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_local_w2048_self_generated_error_ttt.sh"
    ).read_text(encoding="utf-8")

    assert (
        'adapt_arm dual_denoise_control "$PRIMARY_STEPS" dual_denoise_control'
        in launcher
    )
    assert 'adapt_arm proseco_full_draft "$PRIMARY_STEPS" proseco' in launcher
    assert '"proseco_causal_control": "dual_denoise_control"' in launcher
    assert '("proseco_full_draft", proseco_promote)' in launcher
    assert 'evaluate_arm 32 dual_denoise_control "$PRIMARY_STEPS"' in launcher
    assert 'evaluate_arm 32 proseco_full_draft "$PRIMARY_STEPS"' in launcher


def test_draft_refine_launcher_has_compute_matched_navira_screen() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_local_w2048_draft_refine_screen.sh"
    ).read_text(encoding="utf-8")

    assert "evaluate_arm 8 ordinary17 17 0 random" in launcher
    assert "evaluate_arm 8 ordinary33 33 0 random" in launcher
    assert "evaluate_arm 8 draft8_refine8_random25 8 1 random" in launcher
    assert "evaluate_arm 8 draft16_refine16_random25 16 1 random" in launcher
    assert "stochastic_confidence25_tau005" in launcher
    assert "stochastic_confidence25_tau020" in launcher
    assert '+eval_drm_refinement_sampling_temperature="$sampling_temperature"' in launcher
    assert '+eval_drm_refinement_score_pass="$score_pass"' in launcher
    assert '+eval_drm_refinement_passes="$passes"' in launcher
    assert "selection_order" in launcher
    assert "promoted_to_airv32" in launcher
    assert "CAPO_SEQUENCE_CALIBRATION_DIAGNOSTIC_COMPLETE" in launcher


def test_inference_batch_screen_is_compute_matched_and_label_free() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_inference_batch_screen.sh"
    ).read_text(encoding="utf-8")

    assert "run_arm 128 12" in launcher
    assert "run_arm 192 8" in launcher
    assert "run_arm 256 6" in launcher
    assert "run_arm 384 4" in launcher
    assert "run_arm 512 3" in launcher
    assert "run_arm 768 2" in launcher
    assert "max_eval_batches=\"$batches\"" in launcher
    assert "evaluators=[]" in launcher
    assert '"compute_matched_examples_per_arm": 1536' in launcher
    assert '"selection_metric": "examples_per_second"' in launcher
    assert "FAILED.json" in launcher
    assert "capacity arm failed" in launcher


def test_prism_launcher_is_support_only_frozen_and_compute_matched() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = (root / "scripts" / "run_local_w2048_prism_quality.sh").read_text(
        encoding="utf-8"
    )
    trainer = (root / "scripts" / "train_drm_prism_quality.py").read_text(
        encoding="utf-8"
    )

    assert "arc2_holdout30_aug0_seed626262" in launcher
    assert "--state-distribution completed_draft" in launcher
    assert "--unmasked-tokens 4" in launcher
    assert "--target-variants 8" in launcher
    assert "--prism-quality-head-checkpoint" in launcher
    assert "+eval_drm_refinement_score_pass=\"$score_pass\"" in launcher
    assert "best_compute_matched_control" in launcher
    assert "PRISM_QUALITY_GATE_PASSED" in launcher
    assert '"query_labels_loaded": False' in trainer
    assert '"drm_parameter_updates": 0' in trainer
    assert "train_state.model.requires_grad_(False)" in trainer
    assert '"holdout_unit": "whole puzzle identifier/task"' in trainer


def test_xflow_launcher_gates_rl_on_matched_alignment_screen() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_local_w2048_xflow_alignment_screen.sh"
    ).read_text(encoding="utf-8")

    assert "+x_prediction_alignment_weight=\"$weight\"" in launcher
    assert "+eval_drm_xflow=\"$xflow\"" in launcher
    assert "+eval_drm_xflow_interpolation=\"$interpolation\"" in launcher
    assert "xflow_linear" in launcher
    assert "xflow_spherical" in launcher
    assert "arXiv:2608.06529" in launcher
    assert "for nfe in 4 8 16" in launcher
    assert "matched_unaligned_xflow" in launcher
    assert "only if aligned xflow beats matched unaligned xflow" in launcher
    assert "SELF_GENERATED_ERROR_TTT_COMPLETE" in launcher


def test_xflow_policy_launcher_is_causal_and_drm_frozen() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_local_w2048_xflow_policy_grpo.sh"
    ).read_text(encoding="utf-8")
    trainer = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "train_drm_xflow_policy.py"
    ).read_text(encoding="utf-8")

    assert "XFLOW_POLICY_GATE_PASSED" in launcher
    assert "--xflow-policy-checkpoint" in launcher
    assert '--interpolation "$INTERPOLATION"' in launcher
    assert '+eval_drm_xflow_interpolation="$INTERPOLATION"' in launcher
    assert "arc2_holdout30_aug0_seed626262" in launcher
    assert '"query_labels_loaded": False' in trainer
    assert '"full_drm_parameter_updates": 0' in trainer
    assert "train_state.model.requires_grad_(False)" in trainer


def test_running_confidence_launcher_is_compute_matched_and_gated() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_running_confidence_remasking.sh"
    ).read_text(encoding="utf-8")

    assert "for mode in random historical_confidence running_confidence" in launcher
    assert 'arch.diffusion_inference_confidence_masking="$confidence"' in launcher
    assert (
        'arch.diffusion_inference_running_confidence_remasking="$running"'
        in launcher
    )
    assert '"evaluators.0.pass_Ks=[1,2,5,$views]"' in launcher
    assert 'assert calls == reference_calls' in launcher
    assert 'assert queries == reference_queries and len(queries) == 272' in launcher
    assert '"rcr_early_pass_improvement_vs_random": early_gain' in launcher
    assert '"rcr_no_pass8_coverage_loss_vs_random": no_max_loss' in launcher
    assert 'evaluate_mode running_confidence 32' in launcher
