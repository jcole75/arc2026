from __future__ import annotations

import importlib
import re
import time
from types import SimpleNamespace

from src.modules import confidence_filter as confidence_filter_mod
from src.modules import giotto as giotto_mod
from src.modules.config import expand_model_configurations
from src.modules.distributed_executor import _compute_subprocess_timeout
from src.modules.giotto import (
    GiottoSettings,
    build_giotto_inference_payload,
    build_giotto_ttt_items,
    filter_candidates,
    parse_output_token_ids,
    score_candidates,
    serialize_output_target,
)
from src.modules.pipeline_orchestrator import (
    ModelContext,
    TaskLoadResult,
    _build_train_args,
    _directory_has_model_weights,
    _effective_buffer_seconds,
    _limit_giotto_ttt_items,
    _resolve_model_runtime_budget,
    _resolve_giotto_runtime_settings,
    _run_giotto_task_ttt,
    _run_giotto_mode,
    prepare_initial_state,
)


class _DummyTokenizer:
    def __init__(self, mapping: dict[int, str]):
        self.mapping = mapping

    def convert_ids_to_tokens(self, token_ids):
        return [self.mapping[token_id] for token_id in token_ids]


def _tokenizer_for_text(serialized: str) -> tuple[_DummyTokenizer, list[int]]:
    tokens = re.findall(r"</s>|<pad>|<\|[^>]+?\|>", serialized)
    mapping = {idx: token for idx, token in enumerate(tokens)}
    return _DummyTokenizer(mapping), list(mapping.keys())


def test_parse_output_roundtrip_row_by_row():
    grid = [[1, 2], [3, 4]]
    serialized = serialize_output_target(grid, "row_by_row")
    tokenizer, token_ids = _tokenizer_for_text(serialized)
    assert parse_output_token_ids(tokenizer, token_ids, "row_by_row") == grid


def test_parse_output_roundtrip_snake():
    grid = [[1, 2], [3, 4]]
    serialized = serialize_output_target(grid, "snake")
    tokenizer, token_ids = _tokenizer_for_text(serialized)
    assert parse_output_token_ids(tokenizer, token_ids, "snake") == grid


def test_build_giotto_payload_and_filters():
    task = {
        "train": [
            {"input": [[1, 1], [1, 1]], "output": [[1, 1]]},
            {"input": [[2, 2], [2, 2]], "output": [[2, 2]]},
        ],
        "test": [{"input": [[1, 1], [1, 1]]}],
    }
    settings = GiottoSettings(enabled=True, generation_num_views=4)
    payload = build_giotto_inference_payload(task, settings, seed=123)
    assert len(payload["tasks"]) == 4
    assert len(payload["views"]) == 4

    valid = {"grid": [[1, 1]], "occurrence_count": 1, "beam_logprob": 0.0, "source_views": []}
    invalid_shape = {"grid": [[1, 1], [1, 1]], "occurrence_count": 1, "beam_logprob": 0.0, "source_views": []}
    filtered = filter_candidates(task, [valid, invalid_shape])
    assert filtered == [valid]


def test_build_giotto_ttt_items_returns_examples():
    task = {
        "train": [
            {"input": [[1]], "output": [[2]]},
            {"input": [[3]], "output": [[4]]},
        ],
        "test": [{"input": [[5]]}],
    }
    settings = GiottoSettings(enabled=True, ttt_color_permutations=1, ttt_demo_reorders=1)
    items = build_giotto_ttt_items(task, settings, task_key="abc", seed=7)
    assert items
    assert all("prompt" in item and "target" in item for item in items)


def test_build_giotto_ttt_items_excludes_actual_test_pair(monkeypatch):
    seen_prompt_tasks = []
    seen_targets = []

    monkeypatch.setattr(giotto_mod, "_apply_task_transform", lambda task, _name: task)
    monkeypatch.setattr(giotto_mod, "_apply_transform", lambda grid, _name: grid)
    monkeypatch.setattr(giotto_mod, "_make_color_map", lambda _rng: {i: i for i in range(10)})
    monkeypatch.setattr(giotto_mod, "_apply_color_map_to_task", lambda task, _color_map: task)
    monkeypatch.setattr(giotto_mod, "_apply_color_map_to_grid", lambda grid, _color_map: grid)
    monkeypatch.setattr(giotto_mod, "_sample_reorders", lambda _n, _count, _rng: [None])
    monkeypatch.setattr(giotto_mod, "_reorder_train_examples", lambda task, _permutation: task)
    monkeypatch.setattr(
        giotto_mod,
        "serialize_task_prompt",
        lambda task, _traversal: seen_prompt_tasks.append(task) or "prompt",
    )
    monkeypatch.setattr(
        giotto_mod,
        "serialize_output_target",
        lambda grid, _traversal: seen_targets.append(grid) or "target",
    )

    train_a = {"input": [[1]], "output": [[2]]}
    train_b = {"input": [[3]], "output": [[4]]}
    actual_test_input = [[9]]
    task = {
        "train": [train_a, train_b],
        "test": [{"input": actual_test_input, "output": [[8]]}],
    }
    settings = GiottoSettings(enabled=True, ttt_use_all_d4=False, ttt_color_permutations=1, ttt_demo_reorders=1)

    items = build_giotto_ttt_items(task, settings, task_key="abc", seed=7)

    assert items
    assert seen_prompt_tasks
    assert all(prompt_task["test"][0]["input"] in [train_a["input"], train_b["input"]] for prompt_task in seen_prompt_tasks)
    assert all(prompt_task["test"][0]["input"] != actual_test_input for prompt_task in seen_prompt_tasks)
    assert all(target in [train_a["output"], train_b["output"]] for target in seen_targets)


def test_giotto_model_config_resolves_env_override(tmp_path, monkeypatch):
    config_dir = tmp_path / "giotto-model"
    config_dir.mkdir()
    (config_dir / "config.json").write_text("{}")

    monkeypatch.setenv("GIOTTO_LONGT5_MODEL_PATH", str(config_dir))
    module = importlib.import_module("src.modules.config.model_configs.giotto_longt5")
    module = importlib.reload(module)

    assert module.MODEL_PATH == str(config_dir)


def test_giotto_model_config_uses_kaggle_safe_defaults(monkeypatch):
    import src.modules.config.env as env_mod

    monkeypatch.setattr(env_mod, "IS_KAGGLE", True, raising=False)
    monkeypatch.setattr(env_mod, "TEST_MODE", True, raising=False)
    cleaned_env = dict(getattr(env_mod, "_ENV", {}))
    for key in [
        "GIOTTO_MAX_INPUT_LENGTH",
        "GIOTTO_MAX_TARGET_LENGTH",
        "GIOTTO_MAX_GENERATION_LENGTH",
        "GIOTTO_USE_GRADIENT_CHECKPOINTING",
        "GIOTTO_USE_BF16",
        "GIOTTO_USE_FP16",
        "GIOTTO_TRAIN_BATCH_SIZE",
        "GIOTTO_EVAL_BATCH_SIZE",
        "GIOTTO_LOSS_VARIANT",
        "GIOTTO_LABEL_SMOOTHING",
        "GIOTTO_FOCAL_GAMMA",
        "GIOTTO_FOCAL_ALPHA",
    ]:
        cleaned_env.pop(key, None)
    monkeypatch.setattr(env_mod, "_ENV", cleaned_env, raising=False)
    monkeypatch.delenv("GIOTTO_MAX_INPUT_LENGTH", raising=False)
    monkeypatch.delenv("GIOTTO_MAX_TARGET_LENGTH", raising=False)
    monkeypatch.delenv("GIOTTO_MAX_GENERATION_LENGTH", raising=False)
    monkeypatch.delenv("GIOTTO_USE_GRADIENT_CHECKPOINTING", raising=False)
    monkeypatch.delenv("GIOTTO_USE_BF16", raising=False)
    monkeypatch.delenv("GIOTTO_USE_FP16", raising=False)
    monkeypatch.delenv("GIOTTO_TRAIN_BATCH_SIZE", raising=False)
    monkeypatch.delenv("GIOTTO_EVAL_BATCH_SIZE", raising=False)
    monkeypatch.delenv("GIOTTO_LOSS_VARIANT", raising=False)
    monkeypatch.delenv("GIOTTO_LABEL_SMOOTHING", raising=False)
    monkeypatch.delenv("GIOTTO_FOCAL_GAMMA", raising=False)
    monkeypatch.delenv("GIOTTO_FOCAL_ALPHA", raising=False)

    module = importlib.import_module("src.modules.config.model_configs.giotto_longt5")
    module = importlib.reload(module)

    assert module.MODEL_CONFIG["general"]["max_input_length"] == 2048
    assert module.MODEL_CONFIG["general"]["max_target_length"] == 512
    assert module.MODEL_CONFIG["general"]["max_generation_length"] == 512
    assert module.MODEL_CONFIG["training"]["gradient_checkpointing"] is True
    assert module.MODEL_CONFIG["training"]["use_bf16"] is False
    assert module.MODEL_CONFIG["training"]["use_fp16"] is False
    assert module.MODEL_CONFIG["training"]["train_batch_size"] == 1
    assert module.MODEL_CONFIG["training"]["loss_variant"] == "standard"
    assert module.MODEL_CONFIG["training"]["label_smoothing"] == 0.0
    assert module.MODEL_CONFIG["inference"]["eval_batch_size"] == 1


def test_giotto_model_config_respects_ttt_and_inference_knobs(monkeypatch):
    monkeypatch.setenv("GIOTTO_TRAIN_EPOCHS", "7")
    monkeypatch.setenv("GIOTTO_GENERATION_NUM_VIEWS", "9")
    monkeypatch.setenv("GIOTTO_GENERATION_BEAM_SIZE", "4")
    monkeypatch.setenv("GIOTTO_RETURN_TOP_K", "3")
    monkeypatch.setenv("GIOTTO_TTT_USE_ALL_D4", "false")
    monkeypatch.setenv("GIOTTO_TTT_COLOR_PERMUTATIONS", "5")
    monkeypatch.setenv("GIOTTO_TTT_DEMO_REORDERS", "6")
    monkeypatch.setenv("GIOTTO_TTT_TRAVERSALS", "row_by_row,snake")
    monkeypatch.setenv("GIOTTO_SCORING_USE_D4", "false")
    monkeypatch.setenv("GIOTTO_SCORING_TRAVERSALS", "snake")
    monkeypatch.setenv("GIOTTO_SCORING_CANDIDATE_LIMIT", "5")
    monkeypatch.setenv("GIOTTO_FILTERING_FALLBACK_ENABLED", "false")
    monkeypatch.setenv("GIOTTO_ADAPTIVE_BALANCED_SECONDS_PER_TASK", "480")
    monkeypatch.setenv("GIOTTO_ADAPTIVE_MAX_SECONDS_PER_TASK", "1200")

    module = importlib.import_module("src.modules.config.model_configs.giotto_longt5")
    module = importlib.reload(module)

    assert module.MODEL_CONFIG["training"]["num_train_epochs"] == 7
    giotto_cfg = module.MODEL_CONFIG["inference"]["giotto"]
    assert giotto_cfg["return_top_k"] == 3
    assert giotto_cfg["generation"]["num_views"] == 9
    assert giotto_cfg["generation"]["beam_size"] == 4
    assert giotto_cfg["ttt"]["use_all_d4"] is False
    assert giotto_cfg["ttt"]["color_permutations"] == 5
    assert giotto_cfg["ttt"]["demo_reorders"] == 6
    assert giotto_cfg["ttt"]["traversals"] == ["row_by_row", "snake"]
    assert giotto_cfg["scoring"]["use_d4"] is False
    assert giotto_cfg["scoring"]["traversals"] == ["snake"]
    assert giotto_cfg["scoring"]["candidate_limit"] == 5
    assert giotto_cfg["filtering_fallback_enabled"] is False
    assert giotto_cfg["adaptive"]["balanced_seconds_per_task"] == 480.0
    assert giotto_cfg["adaptive"]["max_seconds_per_task"] == 1200.0


def test_build_train_args_preserves_focal_loss_knobs():
    settings = {
        "general": {
            "max_input_length": 4096,
            "max_target_length": 1024,
        },
        "training": {
            "learning_rate": 8e-4,
            "label_smoothing": 0.0,
            "loss_variant": "focal",
            "focal_gamma": 1.5,
            "focal_alpha": 0.5,
            "focal_gamma_scaling_enabled": True,
            "focal_gamma_start": 1.0,
            "focal_gamma_end": 10.0,
            "eos_weight": 1.2,
            "position_weight_scheme": "exp",
            "position_weight_max": 1.0,
            "train_batch_size": 1,
            "gradient_checkpointing": True,
            "use_bf16": False,
            "use_fp16": False,
        },
    }

    def _getter(name, section=None, default=None):
        if section is None:
            return settings.get(name, default)
        block = settings.get(section, {})
        return block.get(name, default) if isinstance(block, dict) else default

    args = _build_train_args(SimpleNamespace(get=_getter, is_coda=False), seed=123, enable_tf=False)

    assert args["loss_variant"] == "focal"
    assert args["label_smoothing"] == 0.0
    assert args["focal_gamma"] == 1.5
    assert args["focal_alpha"] == 0.5
    assert args["focal_gamma_scaling_enabled"] is True
    assert args["focal_gamma_start"] == 1.0
    assert args["focal_gamma_end"] == 10.0
    assert args["eos_weight"] == 1.2
    assert args["position_weight_scheme"] == "exp"
    assert args["position_weight_max"] == 1.0


def test_giotto_loss_grid_config_expands_to_standard_and_focal():
    module = importlib.import_module("src.modules.config.model_configs.giotto_longt5_lossgrid")
    module = importlib.reload(module)

    combos = expand_model_configurations({module.MODEL_PATH: module.MODEL_CONFIG})

    assert len(combos) == 2
    params = [combo["parameters_used"] for combo in combos]
    assert {item["training.loss_variant"] for item in params} == {"standard", "focal"}
    standard = next(item for item in params if item["training.loss_variant"] == "standard")
    focal = next(item for item in params if item["training.loss_variant"] == "focal")
    assert standard["training.label_smoothing"] == 0.0
    assert standard["training.focal_gamma_scaling_enabled"] is False
    assert standard["training.position_weight_scheme"] == "none"
    assert focal["training.label_smoothing"] == 0.0
    assert focal["training.focal_gamma"] == 1.5
    assert focal["training.focal_alpha"] == 0.5
    assert focal["training.focal_gamma_scaling_enabled"] is True
    assert focal["training.position_weight_scheme"] == "exp"


def test_giotto_postprocess_grid_config_expands_postprocess_variants():
    module = importlib.import_module("src.modules.config.model_configs.giotto_longt5_postgrid")
    module = importlib.reload(module)

    combos = expand_model_configurations({module.MODEL_PATH: module.MODEL_CONFIG})

    assert len(combos) == 8
    params = [combo["parameters_used"] for combo in combos]
    assert {item["inference.giotto.filtering_fallback_enabled"] for item in params} == {False, True}
    assert {item["inference.giotto.scoring.candidate_limit"] for item in params} == {0, 4}
    assert {
        item["inference.giotto.scoring.traversals"]
        for item in params
    } == {
        ("row_by_row",),
        ("row_by_row", "snake"),
    }


def test_score_candidates_respects_candidate_limit(monkeypatch):
    calls: list[tuple[str, str]] = []

    def _fake_ll(_model, _tokenizer, prompt_text, target_text, _device, **_kwargs):
        calls.append((prompt_text, target_text))
        return float(len(calls))

    monkeypatch.setattr(giotto_mod, "teacher_forced_loglikelihood", _fake_ll)

    settings = GiottoSettings(
        enabled=True,
        return_top_k=1,
        scoring_use_d4=False,
        scoring_candidate_limit=2,
        scoring_traversals=("row_by_row",),
    )
    task = {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[1]]}]}
    candidates = [
        {"grid": [[1]], "occurrence_count": 5, "beam_logprob": -0.1, "source_views": []},
        {"grid": [[2]], "occurrence_count": 4, "beam_logprob": -0.2, "source_views": []},
        {"grid": [[3]], "occurrence_count": 1, "beam_logprob": -2.0, "source_views": []},
    ]

    scored = score_candidates(task, candidates, object(), object(), None, settings)

    assert len(calls) == 2
    assert scored[0]["grid"] == [[2]]
    assert any(item.get("unscored") for item in scored)


def test_confidence_filter_does_not_load_solutions_by_default(monkeypatch):
    monkeypatch.setattr(confidence_filter_mod, "CONFIDENCE_FILTER_USE_SOLUTIONS", False, raising=False)
    monkeypatch.setattr(confidence_filter_mod, "get_solutions_path", lambda _path: "/tmp/solutions.json")

    def _unexpected_load(_path):
        raise AssertionError("load_solutions should not be called when confidence-filter solution access is disabled")

    monkeypatch.setattr(confidence_filter_mod, "load_solutions", _unexpected_load)

    remaining, stats = confidence_filter_mod.apply_confidence_filter(
        predictions={"task_0": [[[1]]]},
        active_task_keys=["task_0"],
        model_specific_settings={},
        data_path="/tmp/challenges.json",
    )

    assert remaining == ["task_0"]
    assert stats is None


def test_directory_has_model_weights_accepts_adapter_only_checkpoint(tmp_path):
    checkpoint_dir = tmp_path / "adapter_only"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "adapter_config.json").write_text('{"base_model_name_or_path":"base"}')
    (checkpoint_dir / "adapter_model.safetensors").write_text("stub")

    assert _directory_has_model_weights(str(checkpoint_dir)) is True


def test_run_giotto_task_ttt_saves_adapter_only_checkpoint(monkeypatch, tmp_path):
    import src.modules.pipeline_orchestrator as po

    captured_args = {}
    reload_path = tmp_path / "giotto_task"

    class _DummyDataset:
        column_names = ["prompt", "correct_answer"]

        def remove_columns(self, _cols):
            return self

    monkeypatch.setattr(
        po,
        "_build_train_args",
        lambda _mc, **_kwargs: {
            "use_lora": True,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "max_input_length": 1024,
            "max_target_length": 256,
            "use_mixed_precision": False,
            "use_bf16": False,
            "use_fp16": False,
        },
    )
    monkeypatch.setattr(po, "_build_giotto_reload_path", lambda _task_key, _run_num: str(reload_path))
    monkeypatch.setattr(po, "cleanup_directories", lambda paths: None)

    def _fake_train_distributed(model_path, dataset, output_path, args):
        assert model_path == "base-model"
        assert dataset is train_ds
        captured_args.update(args)
        path = tmp_path / "giotto_task"
        path.mkdir(parents=True, exist_ok=True)
        (path / "adapter_config.json").write_text('{"base_model_name_or_path":"base-model"}')
        (path / "adapter_model.safetensors").write_text("stub")
        return {"ok": True}

    monkeypatch.setattr(po, "train_distributed", _fake_train_distributed)

    train_ds = _DummyDataset()
    settings = GiottoSettings(enabled=True, ttt_train_epochs=2)

    model_path, metrics = _run_giotto_task_ttt(
        SimpleNamespace(model_path="base-model"),
        settings,
        "task_0",
        0,
        train_ds,
    )

    assert captured_args["save_adapter_only"] is True
    assert model_path == str(reload_path)
    assert metrics == {"ok": True}


def test_giotto_runtime_settings_expand_for_long_budget():
    settings = GiottoSettings(
        enabled=True,
        generation_num_views=4,
        generation_beam_size=3,
        ttt_color_permutations=2,
        ttt_demo_reorders=2,
        ttt_traversals=("row_by_row",),
        scoring_traversals=("row_by_row",),
    )
    model_settings = {
        "inference": {
            "giotto": {
                "adaptive": {
                    "enabled": True,
                    "long_run_hours_threshold": 11.0,
                    "balanced_seconds_per_task": 360,
                    "max_seconds_per_task": 900,
                    "high_memory_gb": 14.0,
                    "balanced": {
                        "generation_num_views": 8,
                        "generation_beam_size": 4,
                        "scoring_traversals": ["row_by_row", "snake"],
                    },
                    "max": {
                        "generation_num_views": 12,
                        "generation_beam_size": 5,
                        "ttt_color_permutations": 3,
                        "ttt_demo_reorders": 3,
                        "ttt_traversals": ["row_by_row", "snake"],
                        "scoring_traversals": ["row_by_row", "snake"],
                        "oom_retries": 3,
                    },
                }
            }
        }
    }

    adjusted, info = _resolve_giotto_runtime_settings(
        settings,
        model_settings=model_settings,
        total_time_seconds=12 * 60 * 60,
        remaining_time_seconds=2 * 60 * 60,
        active_task_count=4,
        tasks_remaining=4,
        gpu_memory_gb=16.0,
    )

    assert info["profile"] == "max"
    assert adjusted.generation_num_views == 12
    assert adjusted.generation_beam_size == 5
    assert adjusted.ttt_color_permutations == 3
    assert adjusted.ttt_demo_reorders == 3
    assert adjusted.ttt_traversals == ("row_by_row", "snake")
    assert adjusted.scoring_traversals == ("row_by_row", "snake")
    assert adjusted.oom_retries == 3


def test_giotto_runtime_settings_shrink_for_short_budget():
    settings = GiottoSettings(
        enabled=True,
        ttt_train_epochs=2,
        generation_num_views=4,
        generation_beam_size=3,
        ttt_use_all_d4=True,
        ttt_color_permutations=2,
        ttt_demo_reorders=2,
        scoring_use_d4=True,
        scoring_candidate_limit=4,
        ttt_traversals=("row_by_row", "snake"),
        scoring_traversals=("row_by_row", "snake"),
    )
    model_settings = {
        "inference": {
            "giotto": {
                "adaptive": {
                    "enabled": True,
                    "fast_seconds_per_task": 240,
                    "fast": {
                        "ttt_train_epochs": 1,
                        "generation_num_views": 2,
                        "generation_beam_size": 2,
                        "ttt_use_all_d4": False,
                        "ttt_color_permutations": 1,
                        "ttt_demo_reorders": 1,
                        "ttt_max_items": 24,
                        "ttt_traversals": ["row_by_row"],
                        "scoring_use_d4": False,
                        "scoring_traversals": ["row_by_row"],
                        "scoring_candidate_limit": 2,
                        "oom_retries": 1,
                    },
                }
            }
        }
    }

    adjusted, info = _resolve_giotto_runtime_settings(
        settings,
        model_settings=model_settings,
        total_time_seconds=15 * 60,
        remaining_time_seconds=15 * 60,
        active_task_count=5,
        tasks_remaining=5,
        gpu_memory_gb=16.0,
    )

    assert info["profile"] == "fast"
    assert adjusted.ttt_train_epochs == 1
    assert adjusted.generation_num_views == 2
    assert adjusted.generation_beam_size == 2
    assert adjusted.ttt_use_all_d4 is False
    assert adjusted.ttt_color_permutations == 1
    assert adjusted.ttt_demo_reorders == 1
    assert adjusted.ttt_max_items == 24
    assert adjusted.ttt_traversals == ("row_by_row",)
    assert adjusted.scoring_use_d4 is False
    assert adjusted.scoring_traversals == ("row_by_row",)
    assert adjusted.scoring_candidate_limit == 2
    assert adjusted.oom_retries == 1


def test_limit_giotto_ttt_items_is_deterministic():
    items = [{"idx": idx} for idx in range(10)]

    first = _limit_giotto_ttt_items(items, max_items=4, seed=17)
    second = _limit_giotto_ttt_items(items, max_items=4, seed=17)
    third = _limit_giotto_ttt_items(items, max_items=4, seed=23)

    assert len(first) == 4
    assert first == second
    assert first != third


def test_effective_buffer_seconds_clamps_oversized_buffer(monkeypatch):
    import src.modules.pipeline_orchestrator as po

    monkeypatch.setattr(po.config, "TOTAL_TIME", 3600, raising=False)
    monkeypatch.setattr(po.config, "BUFFER_TIME", 7200, raising=False)
    monkeypatch.setattr(po, "_RUNTIME_BUFFER_WARNING_EMITTED", False, raising=False)

    effective = _effective_buffer_seconds()

    assert effective == 540.0


def test_distributed_executor_timeout_uses_short_run_remaining_budget(monkeypatch):
    import src.modules.distributed_executor as de

    monkeypatch.setattr(de, "TOTAL_TIME", 900, raising=False)
    monkeypatch.setattr(de, "BUFFER_TIME", 900, raising=False)
    monkeypatch.setattr(de, "START_TIME", time.time() - 480, raising=False)

    timeout = _compute_subprocess_timeout(min_seconds=120, reserve_seconds=15)

    assert 250 <= timeout <= 280


def test_resolve_model_runtime_budget_supports_explicit_and_proportional_limits(monkeypatch):
    import src.modules.pipeline_orchestrator as po

    start_time = time.time() - 600
    monkeypatch.setattr(po.config, "TOTAL_TIME", 3600, raising=False)
    monkeypatch.setattr(po.config, "BUFFER_TIME", 0, raising=False)
    monkeypatch.setattr(po.config, "MODEL_TIME_LIMIT_MINUTES", None, raising=False)
    monkeypatch.setattr(po.config, "MODEL_TIME_LIMITS_MINUTES", [], raising=False)
    monkeypatch.setattr(po.config, "MODEL_TIME_LIMITS_SECONDS", [1200.0, 900.0, 600.0], raising=False)
    monkeypatch.setattr(po.config, "MODEL_TIME_LIMIT_PROPORTIONAL", True, raising=False)
    monkeypatch.setattr(po.config, "MODEL_TIME_WEIGHTS", [1.0, 2.0, 1.0], raising=False)

    budget = _resolve_model_runtime_budget(start_time, model_idx=1, total_models=3)

    assert budget["enabled"] is True
    assert budget["explicit_seconds"] == 900.0
    assert budget["proportional_seconds"] > 1800.0
    assert budget["effective_seconds"] == 900.0
    assert budget["deadline"] is not None


def test_run_giotto_mode_persists_submission_after_each_task(monkeypatch):
    import src.modules.pipeline_orchestrator as po

    tasks = TaskLoadResult(
        all_task_data={
            "task_a_0": {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[1]]}]},
            "task_b_0": {"train": [{"input": [[2]], "output": [[2]]}], "test": [{"input": [[2]]}]},
        },
        submission_keys=["task_a_0", "task_b_0"],
        loaded_keys=["task_a_0", "task_b_0"],
        active_keys=["task_a_0", "task_b_0"],
    )
    state = prepare_initial_state(tasks)
    state.per_run_predictions[0] = {}
    state.per_model_predictions[0] = {key: [] for key in tasks.submission_keys}

    settings = {
        "general": {
            "max_input_length": 4096,
            "max_target_length": 1000,
        },
        "training": {
            "self_ensemble_count": 1,
        },
        "inference": {
            "giotto": {
                "enabled": True,
                "generation": {"num_views": 1, "beam_size": 1, "traversal": "row_by_row"},
                "ttt": {
                    "use_all_d4": False,
                    "color_permutations": 1,
                    "demo_reorders": 1,
                    "traversals": ["row_by_row"],
                },
                "scoring": {
                    "use_d4": False,
                    "traversals": ["row_by_row"],
                },
            }
        },
    }

    def _getter(name, section=None, default=None):
        if section is None:
            return settings.get(name, default)
        block = settings.get(section, {})
        return block.get(name, default) if isinstance(block, dict) else default

    mc = ModelContext(
        model_idx=0,
        model_path="local-dummy-model",
        model_basename="local-dummy-model",
        settings=settings,
        get=_getter,
        is_causal=False,
        is_coda=False,
        ttt_enabled=False,
        airv_enabled=False,
        self_ensemble_runs=1,
        task_group_size=None,
        model_averaging=False,
        ensemble={
            "enable_self_ensemble": True,
            "enable_model_ensemble": True,
            "enable_run_tracking": False,
        },
        scaling_enabled_for_model=False,
        prompt_general_prefix="",
        prompt_refine_prefix="",
        prompt_format="legacy",
        power_sampling_cfg=None,
    )

    class _DummyRunLogger:
        run_data = {}

        def log_model_run(self, *args, **kwargs):
            return None

        def log_model_end(self, *args, **kwargs):
            return None

    class _DummySessionLogger:
        def log_run_completion(self, *args, **kwargs):
            return None

    runtime = SimpleNamespace(
        run_logger=_DummyRunLogger(),
        session_logger=_DummySessionLogger(),
        start_time=time.time(),
        is_kaggle=False,
    )

    submission_snapshots = []

    def _fake_make_submission(predictions, task_keys, output_path):
        submission_snapshots.append({key: list(predictions.get(key, [])) for key in task_keys})
        return {}

    def _fake_postprocess(raw_pred, mc_arg, state_arg, model_idx, run_num, averaged_mode=False):
        task_key = next(iter(raw_pred))
        state_arg.aggregated_predictions[task_key] = [[[1]]]
        return {"raw_outputs": 1, "parsed_outputs": 1, "valid_outputs": 1}

    monkeypatch.setattr(po, "make_submission", _fake_make_submission)
    monkeypatch.setattr(po, "_accumulate_ttrl_candidates_for_raw_pred", lambda *args, **kwargs: None)
    monkeypatch.setattr(po, "_postprocess_and_aggregate", _fake_postprocess)
    monkeypatch.setattr(po, "_score_and_log", lambda *args, **kwargs: None)
    monkeypatch.setattr(po, "_filter_active_tasks", lambda state_arg, active_task_keys, model_settings: (active_task_keys, {}))

    remaining = _run_giotto_mode(
        runtime,
        tasks,
        state,
        mc,
        model_idx=0,
        logged_model_idx=0,
        current_model_settings=settings,
        active_task_keys=list(tasks.active_keys),
    )

    assert remaining == tasks.active_keys
    assert len(submission_snapshots) == 3
    assert submission_snapshots[0]["task_a_0"] == [[[1]]]
    assert submission_snapshots[0]["task_b_0"] == []
    assert submission_snapshots[1]["task_a_0"] == [[[1]]]
    assert submission_snapshots[1]["task_b_0"] == [[[1]]]
    assert submission_snapshots[2]["task_a_0"] == [[[1]]]
    assert submission_snapshots[2]["task_b_0"] == [[[1]]]


def test_run_giotto_mode_falls_back_to_base_inference_after_ttt_timeout(monkeypatch):
    import src.modules.pipeline_orchestrator as po

    tasks = TaskLoadResult(
        all_task_data={
            "task_a_0": {"train": [{"input": [[1]], "output": [[1]]}, {"input": [[2]], "output": [[2]]}], "test": [{"input": [[1]]}]},
            "task_b_0": {"train": [{"input": [[3]], "output": [[3]]}, {"input": [[4]], "output": [[4]]}], "test": [{"input": [[3]]}]},
        },
        submission_keys=["task_a_0", "task_b_0"],
        loaded_keys=["task_a_0", "task_b_0"],
        active_keys=["task_a_0", "task_b_0"],
    )
    state = prepare_initial_state(tasks)
    state.per_run_predictions[0] = {}
    state.per_model_predictions[0] = {key: [] for key in tasks.submission_keys}

    settings = {
        "general": {
            "max_input_length": 4096,
            "max_target_length": 1000,
        },
        "training": {
            "self_ensemble_count": 1,
            "num_train_epochs": 2,
        },
        "inference": {
            "giotto": {
                "enabled": True,
                "ttt_train_epochs": 2,
                "generation": {"num_views": 2, "beam_size": 2, "traversal": "row_by_row"},
                "ttt": {
                    "use_all_d4": False,
                    "color_permutations": 1,
                    "demo_reorders": 1,
                    "traversals": ["row_by_row"],
                    "max_items": 4,
                },
                "scoring": {
                    "use_d4": False,
                    "traversals": ["row_by_row"],
                    "candidate_limit": 2,
                },
            }
        },
    }

    def _getter(name, section=None, default=None):
        if section is None:
            return settings.get(name, default)
        block = settings.get(section, {})
        return block.get(name, default) if isinstance(block, dict) else default

    mc = ModelContext(
        model_idx=0,
        model_path="base-model",
        model_basename="giotto-longt5-arc-model",
        settings=settings,
        get=_getter,
        is_causal=False,
        is_coda=False,
        ttt_enabled=False,
        airv_enabled=False,
        self_ensemble_runs=1,
        task_group_size=None,
        model_averaging=False,
        ensemble={
            "enable_self_ensemble": True,
            "enable_model_ensemble": True,
            "enable_run_tracking": False,
        },
        scaling_enabled_for_model=False,
        prompt_general_prefix="",
        prompt_refine_prefix="",
        prompt_format="legacy",
        power_sampling_cfg=None,
    )

    class _DummyRunLogger:
        run_data = {}

        def log_model_run(self, *args, **kwargs):
            return None

        def log_model_end(self, *args, **kwargs):
            return None

    class _DummySessionLogger:
        def log_run_completion(self, *args, **kwargs):
            return None

    runtime = SimpleNamespace(
        run_logger=_DummyRunLogger(),
        session_logger=_DummySessionLogger(),
        start_time=time.time(),
        current_model_deadline=time.time() + 600,
        is_kaggle=False,
    )

    ttt_calls: list[str] = []
    infer_model_paths: list[str] = []

    def _fake_make_submission(predictions, task_keys, output_path):
        return {}

    def _fake_ttt(_mc, _settings, task_key, _run_num, _train_ds, **_kwargs):
        ttt_calls.append(task_key)
        if task_key == "task_a_0":
            raise TimeoutError("Training timeout")
        return "/tmp/adapter-checkpoint", {"ok": True}

    def _fake_infer(model_path, payload, _mc, **_kwargs):
        infer_model_paths.append(model_path)
        task_key = next(iter(payload))
        return {task_key: [{"texts": ["5 1 1 1"], "decoder": {"geom_name": "identity", "colmap_inv": {0: 0, 1: 1}}}]}

    def _fake_postprocess(raw_pred, mc_arg, state_arg, model_idx, run_num, averaged_mode=False):
        task_key = next(iter(raw_pred))
        state_arg.aggregated_predictions[task_key] = [[[1]]]
        return {"raw_outputs": 1, "parsed_outputs": 1, "valid_outputs": 1}

    monkeypatch.setattr(po, "make_submission", _fake_make_submission)
    monkeypatch.setattr(po, "_run_giotto_task_ttt", _fake_ttt)
    monkeypatch.setattr(po, "_infer_for_payload", _fake_infer)
    monkeypatch.setattr(po, "_accumulate_ttrl_candidates_for_raw_pred", lambda *args, **kwargs: None)
    monkeypatch.setattr(po, "_postprocess_and_aggregate", _fake_postprocess)
    monkeypatch.setattr(po, "_score_and_log", lambda *args, **kwargs: None)
    monkeypatch.setattr(po, "_filter_active_tasks", lambda state_arg, active_task_keys, model_settings: (active_task_keys, {}))
    monkeypatch.setattr(po, "cleanup_directories", lambda paths: None)

    remaining = _run_giotto_mode(
        runtime,
        tasks,
        state,
        mc,
        model_idx=0,
        logged_model_idx=0,
        current_model_settings=settings,
        active_task_keys=list(tasks.active_keys),
    )

    assert remaining == tasks.active_keys
    assert ttt_calls == ["task_a_0", "task_b_0"]
    assert infer_model_paths[0] == "base-model"
    assert infer_model_paths[1] == "/tmp/adapter-checkpoint"
    assert state.aggregated_predictions["task_a_0"] == [[[1]]]
    assert state.aggregated_predictions["task_b_0"] == [[[1]]]
