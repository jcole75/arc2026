from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace

from src.modules import confidence_filter as confidence_filter_mod
from src.modules import giotto as giotto_mod
from src.modules.config import expand_model_configurations
from src.modules.distributed_executor import _compute_subprocess_timeout
from src.modules.giotto import (
    GiottoSettings,
    append_empty_target_suffix,
    build_giotto_inference_payload,
    build_giotto_ttt_items,
    filter_candidates,
    format_output_target,
    format_task_prompt,
    parse_candidate_token_ids,
    parse_output_token_ids,
    score_candidates,
    serialize_task_prompt,
    serialize_output_target,
    select_giotto_candidates,
    validate_giotto_tokenizer_compatibility,
)
from src.modules.pipeline_orchestrator import (
    ModelContext,
    TaskLoadResult,
    _build_train_args,
    _cleanup_giotto_storage_after_persist,
    _directory_has_model_weights,
    _effective_buffer_seconds,
    _infer_for_payload,
    _is_oom_like_error,
    _limit_giotto_ttt_items,
    _maybe_enable_test_mode_via_env_or_taskid,
    _persist_submission_snapshot,
    _resolve_model_runtime_budget,
    _resolve_giotto_runtime_settings,
    _run_giotto_task_ttt,
    _run_giotto_mode,
    _run_giotto_mode_multiprocess,
    _verify_submission_snapshot_durable,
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


def test_snake_matches_released_giotto_formatter_boundaries():
    # Independent fixture from giotto-ai/giotto-arc-agi-model GridFormatter:
    # odd rows reverse both the pixels and start_row/end_row delimiters.
    grid = [[1, 2], [3, 4], [5, 6]]
    upstream = (
        "<|start_output|>"
        "<|start_row|><|color_1|><|color_2|><|end_row|>"
        "<|end_row|><|color_4|><|color_3|><|start_row|>"
        "<|start_row|><|color_5|><|color_6|><|end_row|>"
        "<|end_output|><|end_example|>"
    )
    assert serialize_output_target(grid, "snake") == upstream
    tokenizer, token_ids = _tokenizer_for_text(upstream)
    assert parse_output_token_ids(tokenizer, token_ids, "snake") == grid


def test_snake_parser_can_still_read_earlier_local_fixed_boundaries():
    earlier_output = (
        "<|start_output|>"
        "<|start_row|><|color_1|><|color_2|><|end_row|>"
        "<|start_row|><|color_4|><|color_3|><|end_row|>"
        "<|end_output|><|end_example|>"
    )
    tokenizer, token_ids = _tokenizer_for_text(earlier_output)
    assert parse_output_token_ids(tokenizer, token_ids, "snake") == [[1, 2], [3, 4]]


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


def test_giotto_settings_can_skip_task_ttt():
    settings = GiottoSettings.from_model_settings(
        {
            "inference": {
                "giotto": {
                    "enabled": True,
                    "ttt": {"skip_task_ttt": True},
                }
            }
        }
    )

    assert settings.skip_task_ttt is True


def test_build_giotto_inference_payload_limits_support_pairs():
    task = {
        "train": [
            {"input": [[1]], "output": [[2]]},
            {"input": [[3]], "output": [[4]]},
            {"input": [[5]], "output": [[6]]},
        ],
        "test": [{"input": [[7]]}],
    }
    settings = GiottoSettings(enabled=True, generation_num_views=3, inference_max_support_pairs=1)
    payload = build_giotto_inference_payload(task, settings, seed=123)
    assert len(payload["original_task"]["train"]) == 1
    assert len(payload["scoring_task"]["train"]) == 3
    assert all(len(view_task["train"]) == 1 for view_task in payload["tasks"])


def test_build_giotto_inference_payload_uses_all_support_by_default():
    task = {
        "train": [
            {"input": [[1]], "output": [[2]]},
            {"input": [[3]], "output": [[4]]},
            {"input": [[5]], "output": [[6]]},
        ],
        "test": [{"input": [[7]]}],
    }
    settings = GiottoSettings(enabled=True, generation_num_views=3)
    payload = build_giotto_inference_payload(task, settings, seed=123)
    assert len(payload["original_task"]["train"]) == 3
    assert len(payload["scoring_task"]["train"]) == 3
    assert all(len(view_task["train"]) == 3 for view_task in payload["tasks"])


def test_giotto_token_serialization_requires_arc_tokenizer():
    class Tokenizer:
        def get_vocab(self):
            return {"<pad>": 0, "</s>": 1}

    try:
        validate_giotto_tokenizer_compatibility(Tokenizer(), "giotto_tokens")
    except ValueError as exc:
        assert "ARC special tokens" in str(exc)
        assert "<|start_output|>" in str(exc)
    else:  # pragma: no cover - defensive
        raise AssertionError("missing Giotto tokens should fail loudly")


def test_legacy_serialization_allows_non_giotto_tokenizer():
    class Tokenizer:
        def get_vocab(self):
            return {"<pad>": 0, "</s>": 1}

    validate_giotto_tokenizer_compatibility(Tokenizer(), "legacy")


def test_legacy_encoding_uses_plain_codet5_prompt_contract():
    class Tokenizer:
        def __init__(self):
            self.calls = []

        def __call__(self, payload, **kwargs):
            self.calls.append((payload, kwargs))
            return {}

    tokenizer = Tokenizer()

    giotto_mod._encode_text(tokenizer, "solve: train ... toutput1 ", 128, None, "legacy")
    giotto_mod._encode_texts(tokenizer, ["prompt a", "prompt b"], 128, None, "legacy")

    assert tokenizer.calls[0][0] == "solve: train ... toutput1 "
    assert tokenizer.calls[1][0] == ["prompt a", "prompt b"]


def test_digits_holdout_serialization_uses_t5gemma_numeric_contract():
    task = {
        "train": [
            {"input": [[1, 2], [3, 4]], "output": [[5, 6], [7, 8]]},
            {"input": [[0]], "output": [[9]]},
        ],
        "test": [{"input": [[2, 1], [4, 3]]}],
    }
    settings = GiottoSettings(
        enabled=True,
        serialization_format="digits_holdout",
        ttt_use_all_d4=False,
        ttt_color_permutations=1,
        ttt_demo_reorders=1,
    )

    prompt = format_task_prompt(task, "row_by_row", settings.serialization_format)
    target = format_output_target([[5, 6], [7, 8]], "row_by_row", settings.serialization_format)
    items = build_giotto_ttt_items(task, settings, task_key="abc", seed=7)

    assert prompt == "12\n34=56\n78;0=9;21\n43="
    assert target == "56\n78"
    assert items
    assert all("=" in item["prompt"] for item in items)
    assert all(not item["prompt"].endswith("</s>") for item in items)
    assert all("<|start_output|>" not in item["target"] for item in items)


def test_parse_digits_holdout_candidate_token_ids_uses_text_grid_parser():
    class DigitsDecodeTokenizer:
        def decode(self, _token_ids, skip_special_tokens=True):
            return "12\n34"

    assert parse_candidate_token_ids(
        DigitsDecodeTokenizer(),
        [1, 2, 3],
        serialization_format="digits_holdout",
    ) == [[1, 2], [3, 4]]


def test_digits_holdout_encoding_uses_plain_text_contract():
    class Tokenizer:
        def __init__(self):
            self.calls = []

        def __call__(self, payload, **kwargs):
            self.calls.append((payload, kwargs))
            return {}

    tokenizer = Tokenizer()

    giotto_mod._encode_text(tokenizer, "12=34;56=", 128, None, "digits_holdout")
    giotto_mod._encode_texts(tokenizer, ["12=34;56=", "00=11;22="], 128, None, "digits_holdout")

    assert tokenizer.calls[0][0] == "12=34;56="
    assert tokenizer.calls[1][0] == ["12=34;56=", "00=11;22="]


def test_giotto_token_encoding_keeps_empty_target_pair_contract():
    class Tokenizer:
        def __init__(self):
            self.calls = []

        def __call__(self, payload, **kwargs):
            self.calls.append((payload, kwargs))
            return {}

    tokenizer = Tokenizer()

    giotto_mod._encode_text(tokenizer, "<|start_input|>", 128, None, "giotto_tokens")
    giotto_mod._encode_texts(tokenizer, ["<|start_input|>", "<|start_output|>"], 128, None, "giotto_tokens")

    assert tokenizer.calls[0][0] == [("<|start_input|>", "")]
    assert tokenizer.calls[1][0] == [("<|start_input|>", ""), ("<|start_output|>", "")]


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
    assert all(item["prompt"].endswith("</s>") for item in items)


def test_build_giotto_ttt_items_limits_support_pairs(monkeypatch):
    seen_prompt_tasks = []

    monkeypatch.setattr(giotto_mod, "_apply_task_transform", lambda task, _name: task)
    monkeypatch.setattr(giotto_mod, "_apply_transform", lambda grid, _name: grid)
    monkeypatch.setattr(giotto_mod, "_make_color_map", lambda _rng: {i: i for i in range(10)})
    monkeypatch.setattr(giotto_mod, "_apply_color_map_to_task", lambda task, _color_map: task)
    monkeypatch.setattr(giotto_mod, "_apply_color_map_to_grid", lambda grid, _color_map: grid)
    monkeypatch.setattr(
        giotto_mod,
        "serialize_task_prompt",
        lambda task, _traversal: seen_prompt_tasks.append(task) or "prompt",
    )

    task = {
        "train": [
            {"input": [[1]], "output": [[2]]},
            {"input": [[3]], "output": [[4]]},
            {"input": [[5]], "output": [[6]]},
        ],
        "test": [{"input": [[7]]}],
    }
    settings = GiottoSettings(
        enabled=True,
        ttt_use_all_d4=False,
        ttt_color_permutations=1,
        ttt_demo_reorders=1,
        ttt_max_support_pairs=1,
    )

    items = build_giotto_ttt_items(task, settings, task_key="abc", seed=7)

    assert items
    assert seen_prompt_tasks
    assert all(len(prompt_task["train"]) == 1 for prompt_task in seen_prompt_tasks)


def test_giotto_prompt_matches_upstream_shape_and_ttt_adds_empty_target_suffix():
    task = {
        "train": [
            {"input": [[1, 2]], "output": [[3, 4]]},
            {"input": [[5]], "output": [[6]]},
        ],
        "test": [{"input": [[7, 8]]}],
    }
    prompt = serialize_task_prompt(task, "row_by_row")
    assert prompt.startswith("<|row_by_row|><|start_example|><|start_input|>")
    assert "<|end_example|><|start_example|><|start_input|>" in prompt
    assert "<|start_example|><|start_example|>" not in prompt
    assert append_empty_target_suffix(prompt).endswith("<|end_input|></s>")


def test_giotto_legacy_serialization_uses_codet5_contract():
    task = {
        "train": [
            {"input": [[1]], "output": [[2]]},
            {"input": [[3]], "output": [[4]]},
        ],
        "test": [{"input": [[5]]}],
    }
    settings = GiottoSettings(
        enabled=True,
        serialization_format="legacy",
        ttt_use_all_d4=False,
        ttt_color_permutations=1,
        ttt_demo_reorders=1,
    )

    prompt = format_task_prompt(task, "row_by_row", settings.serialization_format)
    target = format_output_target([[2]], "row_by_row", settings.serialization_format)
    items = build_giotto_ttt_items(task, settings, task_key="abc", seed=7)

    assert prompt.startswith("solve: train")
    assert prompt.endswith("toutput1 ")
    assert "<|start_input|>" not in prompt
    assert target == " 1 1 1 2 2."
    assert items
    assert all(item["prompt"].startswith("solve: train") for item in items)
    assert all(not item["prompt"].endswith("</s>") for item in items)
    assert all("<|start_output|>" not in item["target"] for item in items)


def test_parse_legacy_candidate_token_ids_uses_text_grid_parser():
    class LegacyDecodeTokenizer:
        def decode(self, _token_ids, skip_special_tokens=True):
            return " 3 2 1 12 1 2."

    assert parse_candidate_token_ids(
        LegacyDecodeTokenizer(),
        [1, 2, 3],
        serialization_format="legacy",
    ) == [[1], [2]]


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

    assert module.MODEL_CONFIG["general"]["max_input_length"] == 10000
    assert module.MODEL_CONFIG["general"]["max_target_length"] == 1000
    assert module.MODEL_CONFIG["general"]["max_generation_length"] == 1000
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
    monkeypatch.setenv("GIOTTO_CANDIDATE_POOL_TOP_K", "7")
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
    assert giotto_cfg["candidate_pool_top_k"] == 7
    assert giotto_cfg["filtering_fallback_enabled"] is False
    assert giotto_cfg["adaptive"]["balanced_seconds_per_task"] == 480.0
    assert giotto_cfg["adaptive"]["max_seconds_per_task"] == 1200.0


def test_giotto_submission_best_defaults_to_score_first(monkeypatch):
    monkeypatch.delenv("GIOTTO_RERANK_POLICY", raising=False)

    module = importlib.import_module("src.modules.config.model_configs.giotto_longt5_submission_best")
    module = importlib.reload(module)

    assert module.MODEL_CONFIG["inference"]["giotto"]["rerank_policy"] == "score_first"


def test_giotto_submission_best_rerank_policy_env_override(monkeypatch):
    monkeypatch.setenv("GIOTTO_RERANK_POLICY", "occurrence_first")

    module = importlib.import_module("src.modules.config.model_configs.giotto_longt5_submission_best")
    module = importlib.reload(module)

    assert module.MODEL_CONFIG["inference"]["giotto"]["rerank_policy"] == "occurrence_first"


def test_t5gemma_giotto_defaults_to_task_parallel_not_ddp(monkeypatch):
    monkeypatch.setenv("T5GEMMA2_1B_TRAIN_NUM_PROCESSES", "4")
    monkeypatch.delenv("T5GEMMA2_1B_GIOTTO_TRAIN_NUM_PROCESSES", raising=False)
    monkeypatch.delenv("GIOTTO_TRAIN_NUM_PROCESSES", raising=False)

    module = importlib.import_module("src.modules.config.model_configs.t5gemma2_1b_numericchars_giotto")
    module = importlib.reload(module)

    assert module.MODEL_CONFIG["training"]["num_processes"] == 1
    assert module.MODEL_CONFIG["inference"]["giotto"]["worker_processes"] == 0


def test_t5gemma_giotto_scoring_enabled_env_override(monkeypatch):
    monkeypatch.setenv("T5GEMMA2_1B_GIOTTO_SCORING_ENABLED", "false")

    module = importlib.import_module("src.modules.config.model_configs.t5gemma2_1b_numericchars_giotto")
    module = importlib.reload(module)

    giotto_cfg = module.MODEL_CONFIG["inference"]["giotto"]
    assert giotto_cfg["scoring_enabled"] is False
    assert GiottoSettings.from_model_settings(module.MODEL_CONFIG).scoring_enabled is False


def test_t5gemma_giotto_train_process_override_is_explicit(monkeypatch):
    monkeypatch.setenv("T5GEMMA2_1B_TRAIN_NUM_PROCESSES", "4")
    monkeypatch.setenv("T5GEMMA2_1B_GIOTTO_TRAIN_NUM_PROCESSES", "2")

    module = importlib.import_module("src.modules.config.model_configs.t5gemma2_1b_numericchars_giotto")
    module = importlib.reload(module)

    assert module.MODEL_CONFIG["training"]["num_processes"] == 2


def test_codet5_giotto_configs_use_legacy_serialization(monkeypatch):
    monkeypatch.setenv("CODET5_GIOTTO_GENERATION_NUM_VIEWS", "6")
    monkeypatch.setenv("CODET5_GIOTTO_GENERATION_BEAM_SIZE", "4")
    monkeypatch.setenv("CODET5_GIOTTO_CANDIDATE_POOL_TOP_K", "9")
    monkeypatch.setenv("CODET5_GIOTTO_TTT_COLOR_PERMUTATIONS", "2")
    monkeypatch.setenv("CODET5_GIOTTO_USE_DYNAMIC_BATCHING", "true")
    monkeypatch.setenv("CODET5_GIOTTO_MAX_TOKENS_PER_BATCH", "12345")
    monkeypatch.setenv("CODET5_GIOTTO_MAX_BATCH_SIZE", "37")
    monkeypatch.setenv("CODET5_GIOTTO_OOM_BACKOFF_FACTOR", "0.87")
    monkeypatch.setenv("CODET5_GIOTTO_SCORING_BATCH_SIZE", "6")
    monkeypatch.setenv("CODET5_GIOTTO_SCORING_MAX_TOKENS_PER_BATCH", "23456")
    monkeypatch.setenv("CODET5_GIOTTO_SCORING_OOM_BACKOFF_FACTOR", "0.82")
    monkeypatch.delenv("CODET5_GIOTTO_RERANK_POLICY", raising=False)
    monkeypatch.delenv("GIOTTO_RERANK_POLICY", raising=False)
    monkeypatch.delenv("CODET5_GIOTTO_MAX_SUPPORT_PAIRS", raising=False)
    monkeypatch.delenv("CODET5_GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS", raising=False)
    monkeypatch.delenv("CODET5_GIOTTO_TTT_MAX_SUPPORT_PAIRS", raising=False)
    monkeypatch.delenv("GIOTTO_MAX_SUPPORT_PAIRS", raising=False)
    monkeypatch.delenv("GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS", raising=False)
    monkeypatch.delenv("GIOTTO_TTT_MAX_SUPPORT_PAIRS", raising=False)

    small = importlib.import_module("src.modules.config.model_configs.codet5_small_giotto")
    large = importlib.import_module("src.modules.config.model_configs.codet5_large_giotto")
    small = importlib.reload(small)
    large = importlib.reload(large)

    for module in (small, large):
        giotto_cfg = module.MODEL_CONFIG["inference"]["giotto"]
        assert giotto_cfg["enabled"] is True
        assert giotto_cfg["serialization_format"] == "legacy"
        assert giotto_cfg["generation"]["num_views"] == 6
        assert giotto_cfg["generation"]["beam_size"] == 4
        assert giotto_cfg["generation"]["use_dynamic_batching"] is True
        assert giotto_cfg["generation"]["max_tokens_per_batch"] == 12345
        assert giotto_cfg["generation"]["max_batch_size"] == 37
        assert giotto_cfg["generation"]["oom_backoff_factor"] == 0.87
        assert giotto_cfg["generation"]["max_support_pairs"] == 0
        assert giotto_cfg["ttt"]["max_support_pairs"] == 0
        assert giotto_cfg["candidate_pool_top_k"] == 9
        assert giotto_cfg["rerank_policy"] == "hybrid_slot2"
        assert giotto_cfg["hybrid_slot2_ratio_lte"] == 2.5
        assert giotto_cfg["hybrid_slot2_raw_min_occurrence"] == 20
        assert giotto_cfg["hybrid_slot2_raw_min_score_per_cell_rankpct"] == 0.85
        assert giotto_cfg["hybrid_slot2_low_occurrence_override_enabled"] is True
        assert giotto_cfg["hybrid_slot2_low_occurrence_max_occurrence"] == 2
        assert giotto_cfg["hybrid_slot2_low_occurrence_max_current_occurrence"] == 20
        assert giotto_cfg["hybrid_slot2_low_occurrence_min_score_per_cell_rankpct"] == 0.95
        assert giotto_cfg["hybrid_slot2_low_occurrence_min_score_per_cell_delta"] == 0.05
        assert giotto_cfg["hybrid_slot2_low_occurrence_min_score_per_cell_gain_vs_current"] == 0.2
        assert giotto_cfg["hybrid_slot2_low_occurrence_min_beam_rankpct"] == 0.5
        assert giotto_cfg["hybrid_slot2_near_top1_override_enabled"] is True
        assert giotto_cfg["hybrid_slot2_near_top1_min_similarity"] == 0.998
        assert giotto_cfg["hybrid_slot2_near_top1_min_similarity_gain_vs_current"] == 0.02
        assert giotto_cfg["hybrid_slot2_near_top1_min_occurrence"] == 40
        assert giotto_cfg["hybrid_slot2_near_top1_min_beam_rankpct"] == 0.95
        assert giotto_cfg["hybrid_slot2_weak_raw_override_enabled"] is True
        assert giotto_cfg["hybrid_slot2_weak_raw_max_current_occurrence"] == 10
        assert giotto_cfg["hybrid_slot2_weak_raw_min_occurrence"] == 6
        assert giotto_cfg["hybrid_slot2_weak_raw_min_occurrence_ratio_vs_current"] == 0.5
        assert giotto_cfg["hybrid_slot2_weak_raw_min_score_per_cell_gain_vs_current"] == 0.05
        assert giotto_cfg["hybrid_slot2_weak_raw_min_similarity_gain_vs_current"] == 0.0
        assert giotto_cfg["hybrid_slot2_small_consensus_raw_override_enabled"] is True
        assert giotto_cfg["hybrid_slot2_small_consensus_max_group_size"] == 4
        assert giotto_cfg["hybrid_slot2_small_consensus_min_agreement"] == 0.97
        assert giotto_cfg["hybrid_slot2_small_consensus_raw_min_occurrence"] == 12
        assert giotto_cfg["hybrid_slot2_small_consensus_raw_min_occurrence_rankpct"] == 0.95
        assert giotto_cfg["hybrid_slot2_small_consensus_raw_min_beam_rankpct"] == 0.98
        assert giotto_cfg["hybrid_slot2_small_consensus_raw_max_similarity_to_top1"] == 0.999
        assert giotto_cfg["hybrid_slot2_consensus_min_agreement"] == 0.9
        assert giotto_cfg["hybrid_slot2_consensus_top_k"] == ["4"]
        assert giotto_cfg["hybrid_slot2_consensus_weight_modes"] == ["occurrence"]
        assert giotto_cfg["hybrid_slot2_consensus_score_per_cell_weight"] == 0.5
        assert giotto_cfg["hybrid_slot2_slot1_swap_enabled"] is False
        assert giotto_cfg["hybrid_slot2_slot1_swap_max_occ_ratio"] == 1.15
        assert giotto_cfg["hybrid_slot2_slot1_swap_min_score_diff"] == 10.0
        assert giotto_cfg["hybrid_slot2_slot1_swap_min_pct_diff"] == 0.30
        assert giotto_cfg["hybrid_slot2_slot1_guard_enabled"] is True
        assert giotto_cfg["hybrid_slot2_slot1_guard_score_weight"] == 1.0
        assert giotto_cfg["hybrid_slot2_slot1_guard_occurrence_weight"] == 0.25
        assert giotto_cfg["hybrid_slot2_slot1_guard_beam_weight"] == 0.05
        assert giotto_cfg["hybrid_slot2_slot1_guard_max_occurrence_rank"] == 4
        assert giotto_cfg["hybrid_slot2_slot1_guard_max_occ_ratio"] == 2.0
        assert giotto_cfg["hybrid_slot2_slot1_guard_min_occurrence"] == 16.0
        assert giotto_cfg["hybrid_slot2_slot1_guard_min_score_per_cell_rankpct"] == 0.90
        assert giotto_cfg["hybrid_slot2_slot1_guard_min_score_per_cell_delta"] == 0.40
        assert giotto_cfg["hybrid_slot2_slot1_guard_min_beam_rankpct"] == 0.70
        assert giotto_cfg["ttt"]["color_permutations"] == 2
        assert giotto_cfg["scoring"]["batch_size"] == 6
        assert giotto_cfg["scoring"]["max_tokens_per_batch"] == 23456
        assert giotto_cfg["scoring"]["oom_backoff_factor"] == 0.82
        assert module.MODEL_CONFIG["inference"]["use_dynamic_batching"] is True
        assert module.MODEL_CONFIG["inference"]["max_tokens_per_batch"] == 12345
        assert module.MODEL_CONFIG["inference"]["dynamic_max_batch_size"] == 37
        assert module.MODEL_CONFIG["inference"]["giotto_oom_backoff_factor"] == 0.87


def test_codet5_giotto_default_consensus_settings_do_not_expand_grid(monkeypatch):
    monkeypatch.delenv("CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_TOP_K", raising=False)
    monkeypatch.delenv("GIOTTO_HYBRID_SLOT2_CONSENSUS_TOP_K", raising=False)
    monkeypatch.delenv("CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_WEIGHT_MODES", raising=False)
    monkeypatch.delenv("GIOTTO_HYBRID_SLOT2_CONSENSUS_WEIGHT_MODES", raising=False)

    module = importlib.import_module("src.modules.config.model_configs.codet5_small_giotto")
    module = importlib.reload(module)

    combos = expand_model_configurations({module.MODEL_PATH: module.MODEL_CONFIG})

    assert len(combos) == 1
    assert combos[0]["parameters_used"] == {}


def test_codet5_giotto_consensus_env_lists_remain_explicit_grid(monkeypatch):
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_TOP_K", "3,5")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_WEIGHT_MODES", "occurrence,rank")

    module = importlib.import_module("src.modules.config.model_configs.codet5_small_giotto")
    module = importlib.reload(module)

    combos = expand_model_configurations({module.MODEL_PATH: module.MODEL_CONFIG})

    assert len(combos) == 4
    params = [combo["parameters_used"] for combo in combos]
    assert {item["inference.giotto.hybrid_slot2_consensus_top_k"] for item in params} == {"3", "5"}
    assert {
        item["inference.giotto.hybrid_slot2_consensus_weight_modes"]
        for item in params
    } == {"occurrence", "rank"}


def test_codet5_giotto_rerank_policy_env_override(monkeypatch):
    monkeypatch.setenv("CODET5_GIOTTO_RERANK_POLICY", "occurrence_first")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_RATIO_LTE", "3.5")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_RAW_MIN_OCCURRENCE", "12")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_RAW_MIN_SCORE_PER_CELL_RANKPCT", "0.75")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_OVERRIDE_ENABLED", "false")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MAX_OCCURRENCE", "4")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MAX_CURRENT_OCCURRENCE", "9")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MIN_SCORE_PER_CELL_RANKPCT", "0.97")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MIN_SCORE_PER_CELL_DELTA", "0.15")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MIN_SCORE_PER_CELL_GAIN_VS_CURRENT", "0.33")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_LOW_OCCURRENCE_MIN_BEAM_RANKPCT", "0.75")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_NEAR_TOP1_OVERRIDE_ENABLED", "false")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_NEAR_TOP1_MIN_SIMILARITY", "0.99")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_NEAR_TOP1_MIN_SIMILARITY_GAIN_VS_CURRENT", "0.04")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_NEAR_TOP1_MIN_OCCURRENCE", "30")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_NEAR_TOP1_MIN_BEAM_RANKPCT", "0.9")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_WEAK_RAW_OVERRIDE_ENABLED", "false")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_WEAK_RAW_MAX_CURRENT_OCCURRENCE", "8")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_WEAK_RAW_MIN_OCCURRENCE", "5")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_WEAK_RAW_MIN_OCCURRENCE_RATIO_VS_CURRENT", "0.75")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_WEAK_RAW_MIN_SCORE_PER_CELL_GAIN_VS_CURRENT", "0.08")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_WEAK_RAW_MIN_SIMILARITY_GAIN_VS_CURRENT", "0.02")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_RAW_OVERRIDE_ENABLED", "false")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_MAX_GROUP_SIZE", "6")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_MIN_AGREEMENT", "0.93")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_RAW_MIN_OCCURRENCE", "22")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_RAW_MIN_OCCURRENCE_RANKPCT", "0.88")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_RAW_MIN_BEAM_RANKPCT", "0.77")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SMALL_CONSENSUS_RAW_MAX_SIMILARITY_TO_TOP1", "0.96")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_MIN_AGREEMENT", "0.95")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_TOP_K", "3,5")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_WEIGHT_MODES", "flat,rank")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_CONSENSUS_SCORE_PER_CELL_WEIGHT", "0")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_SWAP_ENABLED", "true")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_SWAP_MAX_OCC_RATIO", "1.05")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_SWAP_MIN_SCORE_DIFF", "2.5")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_SWAP_MIN_PCT_DIFF", "0.2")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_ENABLED", "false")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_SCORE_WEIGHT", "0.8")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_OCCURRENCE_WEIGHT", "0.3")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_BEAM_WEIGHT", "0.1")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MAX_OCCURRENCE_RANK", "5")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MAX_OCC_RATIO", "1.5")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MIN_OCCURRENCE", "12.0")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MIN_SCORE_PER_CELL_RANKPCT", "0.85")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MIN_SCORE_PER_CELL_DELTA", "0.35")
    monkeypatch.setenv("CODET5_GIOTTO_HYBRID_SLOT2_SLOT1_GUARD_MIN_BEAM_RANKPCT", "0.60")

    small = importlib.import_module("src.modules.config.model_configs.codet5_small_giotto")
    small = importlib.reload(small)
    giotto_cfg = small.MODEL_CONFIG["inference"]["giotto"]

    assert giotto_cfg["rerank_policy"] == "occurrence_first"
    assert giotto_cfg["hybrid_slot2_ratio_lte"] == 3.5
    assert giotto_cfg["hybrid_slot2_raw_min_occurrence"] == 12
    assert giotto_cfg["hybrid_slot2_raw_min_score_per_cell_rankpct"] == 0.75
    assert giotto_cfg["hybrid_slot2_low_occurrence_override_enabled"] is False
    assert giotto_cfg["hybrid_slot2_low_occurrence_max_occurrence"] == 4
    assert giotto_cfg["hybrid_slot2_low_occurrence_max_current_occurrence"] == 9
    assert giotto_cfg["hybrid_slot2_low_occurrence_min_score_per_cell_rankpct"] == 0.97
    assert giotto_cfg["hybrid_slot2_low_occurrence_min_score_per_cell_delta"] == 0.15
    assert giotto_cfg["hybrid_slot2_low_occurrence_min_score_per_cell_gain_vs_current"] == 0.33
    assert giotto_cfg["hybrid_slot2_low_occurrence_min_beam_rankpct"] == 0.75
    assert giotto_cfg["hybrid_slot2_near_top1_override_enabled"] is False
    assert giotto_cfg["hybrid_slot2_near_top1_min_similarity"] == 0.99
    assert giotto_cfg["hybrid_slot2_near_top1_min_similarity_gain_vs_current"] == 0.04
    assert giotto_cfg["hybrid_slot2_near_top1_min_occurrence"] == 30
    assert giotto_cfg["hybrid_slot2_near_top1_min_beam_rankpct"] == 0.9
    assert giotto_cfg["hybrid_slot2_weak_raw_override_enabled"] is False
    assert giotto_cfg["hybrid_slot2_weak_raw_max_current_occurrence"] == 8
    assert giotto_cfg["hybrid_slot2_weak_raw_min_occurrence"] == 5
    assert giotto_cfg["hybrid_slot2_weak_raw_min_occurrence_ratio_vs_current"] == 0.75
    assert giotto_cfg["hybrid_slot2_weak_raw_min_score_per_cell_gain_vs_current"] == 0.08
    assert giotto_cfg["hybrid_slot2_weak_raw_min_similarity_gain_vs_current"] == 0.02
    assert giotto_cfg["hybrid_slot2_small_consensus_raw_override_enabled"] is False
    assert giotto_cfg["hybrid_slot2_small_consensus_max_group_size"] == 6
    assert giotto_cfg["hybrid_slot2_small_consensus_min_agreement"] == 0.93
    assert giotto_cfg["hybrid_slot2_small_consensus_raw_min_occurrence"] == 22
    assert giotto_cfg["hybrid_slot2_small_consensus_raw_min_occurrence_rankpct"] == 0.88
    assert giotto_cfg["hybrid_slot2_small_consensus_raw_min_beam_rankpct"] == 0.77
    assert giotto_cfg["hybrid_slot2_small_consensus_raw_max_similarity_to_top1"] == 0.96
    assert giotto_cfg["hybrid_slot2_consensus_min_agreement"] == 0.95
    assert giotto_cfg["hybrid_slot2_consensus_top_k"] == ["3", "5"]
    assert giotto_cfg["hybrid_slot2_consensus_weight_modes"] == ["flat", "rank"]
    assert giotto_cfg["hybrid_slot2_consensus_score_per_cell_weight"] == 0.0
    assert giotto_cfg["hybrid_slot2_slot1_swap_enabled"] is True
    assert giotto_cfg["hybrid_slot2_slot1_swap_max_occ_ratio"] == 1.05
    assert giotto_cfg["hybrid_slot2_slot1_swap_min_score_diff"] == 2.5
    assert giotto_cfg["hybrid_slot2_slot1_swap_min_pct_diff"] == 0.2
    assert giotto_cfg["hybrid_slot2_slot1_guard_enabled"] is False
    assert giotto_cfg["hybrid_slot2_slot1_guard_score_weight"] == 0.8
    assert giotto_cfg["hybrid_slot2_slot1_guard_occurrence_weight"] == 0.3
    assert giotto_cfg["hybrid_slot2_slot1_guard_beam_weight"] == 0.1
    assert giotto_cfg["hybrid_slot2_slot1_guard_max_occurrence_rank"] == 5
    assert giotto_cfg["hybrid_slot2_slot1_guard_max_occ_ratio"] == 1.5
    assert giotto_cfg["hybrid_slot2_slot1_guard_min_occurrence"] == 12.0
    assert giotto_cfg["hybrid_slot2_slot1_guard_min_score_per_cell_rankpct"] == 0.85
    assert giotto_cfg["hybrid_slot2_slot1_guard_min_score_per_cell_delta"] == 0.35
    assert giotto_cfg["hybrid_slot2_slot1_guard_min_beam_rankpct"] == 0.60


def test_is_oom_like_error_matches_cuda_messages():
    assert _is_oom_like_error(RuntimeError("CUDA out of memory. Tried to allocate 24.00 MiB."))
    assert _is_oom_like_error(RuntimeError("torch.OutOfMemoryError: allocation failed"))
    assert not _is_oom_like_error(RuntimeError("plain validation failure"))


def test_infer_for_payload_retries_giotto_oom_with_smaller_eval_batch(monkeypatch):
    import src.modules.pipeline_orchestrator as po

    calls = []

    def fake_predict_distributed(model_path, infer_data, keys, settings):
        calls.append(int(settings.get("eval_batch_size") or 0))
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 24.00 MiB.")
        return {keys[0]: [{"texts": ["ok"], "decoder": {}}]}

    monkeypatch.setattr(po, "predict_distributed", fake_predict_distributed)
    mc = SimpleNamespace(
        settings={
            "inference": {
                "eval_batch_size": 8,
                "giotto": {
                    "enabled": True,
                    "oom_retries": 1,
                    "generation": {"beam_size": 5},
                },
            }
        },
        model_path="giotto-longt5",
        model_basename="giotto-longt5",
        airv_enabled=True,
        is_coda=False,
    )

    result = _infer_for_payload(
        "giotto-longt5",
        {"task_0": {"tasks": [{"train": [], "test": []}], "decs": [{}]}},
        mc,
    )

    assert calls == [8, 4]
    assert result["task_0"][0]["texts"] == ["ok"]


def test_infer_for_payload_retries_dynamic_giotto_oom_with_smaller_token_budget(monkeypatch):
    import src.modules.pipeline_orchestrator as po

    calls = []

    def fake_predict_distributed(model_path, infer_data, keys, settings):
        generation = settings["giotto"]["generation"]
        calls.append(
            (
                int(settings.get("max_tokens_per_batch") or 0),
                int(generation.get("max_tokens_per_batch") or 0),
                int(generation.get("max_batch_size") or 0),
            )
        )
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 24.00 MiB.")
        return {keys[0]: [{"texts": ["ok"], "decoder": {}}]}

    monkeypatch.setattr(po, "predict_distributed", fake_predict_distributed)
    mc = SimpleNamespace(
        settings={
            "inference": {
                "eval_batch_size": 8,
                "use_dynamic_batching": True,
                "max_tokens_per_batch": 100,
                "dynamic_max_batch_size": 10,
                "giotto_oom_backoff_factor": 0.9,
                "giotto": {
                    "enabled": True,
                    "oom_retries": 1,
                    "serialization_format": "legacy",
                    "generation": {
                        "beam_size": 5,
                        "use_dynamic_batching": True,
                        "max_tokens_per_batch": 100,
                        "max_batch_size": 10,
                        "oom_backoff_factor": 0.9,
                    },
                },
            }
        },
        model_path="giotto-longt5",
        model_basename="giotto-longt5",
        airv_enabled=True,
        is_coda=False,
    )

    result = _infer_for_payload(
        "giotto-longt5",
        {"task_0": {"tasks": [{"train": [], "test": []}], "decs": [{}]}},
        mc,
    )

    assert calls == [(100, 100, 10), (90, 90, 9)]
    assert result["task_0"][0]["texts"] == ["ok"]
    dynamic = result["task_0"][0]["giotto_dynamic_batching"]
    assert dynamic["effective_max_tokens_per_batch"] == 90
    assert dynamic["effective_max_batch_size"] == 9
    assert dynamic["parent_oom_count"] == 1
    assert dynamic["oom_count"] == 1


def test_giotto_generation_adapts_eval_batch_after_chunk_oom(monkeypatch, tmp_path):
    calls: list[int] = []

    class _FakeScore:
        def item(self):
            return 0.0

    class _FakeSequence:
        def tolist(self):
            return [1, 2, 3]

    class _FakeModel:
        def generate(self, **kwargs):
            batch_size = len(kwargs["input_ids"])
            calls.append(batch_size)
            if calls == [4]:
                raise RuntimeError("CUDA out of memory. Tried to allocate 24.00 MiB.")
            return SimpleNamespace(
                sequences=[_FakeSequence() for _ in range(batch_size)],
                sequences_scores=[_FakeScore() for _ in range(batch_size)],
            )

    def _fake_encode_texts(_tokenizer, texts, *_args, **_kwargs):
        return {"input_ids": [[0] for _ in texts]}

    task = {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[1]]}]}
    payload = {
        "original_task": task,
        "scoring_task": task,
        "tasks": [task for _ in range(5)],
        "views": [{"traversal": "row_by_row"} for _ in range(5)],
    }
    worker_settings = {
        "eval_batch_size": 4,
        "max_input_length": 128,
        "max_generation_length": 16,
        "num_beams": 1,
        "giotto": {
            "enabled": True,
            "serialization_format": "legacy",
            "return_top_k": 1,
            "filtering_enabled": False,
            "scoring_enabled": False,
            "diagnostics": {"enabled": True, "dir": str(tmp_path)},
            "generation": {"beam_size": 1},
        },
    }

    monkeypatch.setattr(giotto_mod, "_encode_texts", _fake_encode_texts)
    monkeypatch.setattr(giotto_mod, "parse_candidate_token_ids", lambda *_args, **_kwargs: [[1]])

    result = giotto_mod.run_giotto_batch_inference(
        _FakeModel(),
        SimpleNamespace(decode=lambda *_args, **_kwargs: ""),
        None,
        {"task_0": payload},
        worker_settings,
    )

    assert calls == [4, 2, 2, 1]
    assert result["task_0"]["predecoded_grids"] == [[[1]]]
    diagnostics = json.loads((tmp_path / "task_0.json").read_text())
    assert diagnostics["counts"]["raw"] == 5
    assert diagnostics["counts"]["unique"] == 1
    assert diagnostics["selected_candidates"][0]["occurrence_count"] == 5
    assert diagnostics["selected_candidates"][0]["beam_logprob_stats"]["count"] == 5
    assert diagnostics["selected_candidates"][0]["shape"] == [1, 1]
    assert diagnostics["selected_candidates"][0]["shape_occurrence_count"] == 1
    assert diagnostics["selected_candidates"][0]["matches_test_input_shape"] is True


def test_giotto_generation_dynamic_batching_uses_token_budget(monkeypatch):
    calls: list[int] = []

    class _FakeScore:
        def item(self):
            return 0.0

    class _FakeSequence:
        def tolist(self):
            return [1, 2, 3]

    class _FakeModel:
        def generate(self, **kwargs):
            batch_size = len(kwargs["input_ids"])
            calls.append(batch_size)
            return SimpleNamespace(
                sequences=[_FakeSequence() for _ in range(batch_size)],
                sequences_scores=[_FakeScore() for _ in range(batch_size)],
            )

    def _fake_encode_texts(_tokenizer, texts, *_args, **_kwargs):
        return {"input_ids": [[0] for _ in texts]}

    task = {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[1]]}]}
    payload = {
        "original_task": task,
        "scoring_task": task,
        "tasks": [task for _ in range(5)],
        "views": [{"traversal": "row_by_row"} for _ in range(5)],
    }
    worker_settings = {
        "eval_batch_size": 2,
        "max_input_length": 128,
        "max_generation_length": 16,
        "num_beams": 1,
        "use_dynamic_batching": True,
        "max_tokens_per_batch": 50,
        "dynamic_max_batch_size": 4,
        "giotto": {
            "enabled": True,
            "serialization_format": "legacy",
            "return_top_k": 1,
            "filtering_enabled": False,
            "scoring_enabled": False,
            "generation": {
                "beam_size": 1,
                "use_dynamic_batching": True,
                "max_tokens_per_batch": 50,
                "max_batch_size": 4,
            },
        },
    }

    monkeypatch.setattr(giotto_mod, "_estimate_giotto_prompt_tokens", lambda *_args, **_kwargs: 10)
    monkeypatch.setattr(giotto_mod, "_encode_texts", _fake_encode_texts)
    monkeypatch.setattr(giotto_mod, "parse_candidate_token_ids", lambda *_args, **_kwargs: [[1]])

    result = giotto_mod.run_giotto_batch_inference(
        _FakeModel(),
        SimpleNamespace(decode=lambda *_args, **_kwargs: ""),
        None,
        {"task_0": payload},
        worker_settings,
    )

    assert calls == [4, 1]
    assert result["task_0"]["predecoded_grids"] == [[[1]]]


def test_giotto_dynamic_batching_oom_backs_off_by_ten_percent(monkeypatch):
    calls: list[int] = []

    class _FakeScore:
        def item(self):
            return 0.0

    class _FakeSequence:
        def tolist(self):
            return [1, 2, 3]

    class _FakeModel:
        def generate(self, **kwargs):
            batch_size = len(kwargs["input_ids"])
            calls.append(batch_size)
            if len(calls) == 1:
                raise RuntimeError("CUDA out of memory. Tried to allocate 24.00 MiB.")
            return SimpleNamespace(
                sequences=[_FakeSequence() for _ in range(batch_size)],
                sequences_scores=[_FakeScore() for _ in range(batch_size)],
            )

    def _fake_encode_texts(_tokenizer, texts, *_args, **_kwargs):
        return {"input_ids": [[0] for _ in texts]}

    task = {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[1]]}]}
    payload = {
        "original_task": task,
        "scoring_task": task,
        "tasks": [task for _ in range(10)],
        "views": [{"traversal": "row_by_row"} for _ in range(10)],
    }
    worker_settings = {
        "eval_batch_size": 2,
        "max_input_length": 128,
        "max_generation_length": 16,
        "num_beams": 1,
        "use_dynamic_batching": True,
        "max_tokens_per_batch": 100,
        "dynamic_max_batch_size": 10,
        "giotto_oom_backoff_factor": 0.9,
        "giotto": {
            "enabled": True,
            "serialization_format": "legacy",
            "return_top_k": 1,
            "filtering_enabled": False,
            "scoring_enabled": False,
            "generation": {
                "beam_size": 1,
                "use_dynamic_batching": True,
                "max_tokens_per_batch": 100,
                "max_batch_size": 10,
                "oom_backoff_factor": 0.9,
            },
        },
    }

    monkeypatch.setattr(giotto_mod, "_estimate_giotto_prompt_tokens", lambda *_args, **_kwargs: 10)
    monkeypatch.setattr(giotto_mod, "_encode_texts", _fake_encode_texts)
    monkeypatch.setattr(giotto_mod, "parse_candidate_token_ids", lambda *_args, **_kwargs: [[1]])

    result = giotto_mod.run_giotto_batch_inference(
        _FakeModel(),
        SimpleNamespace(decode=lambda *_args, **_kwargs: ""),
        None,
        {"task_0": payload},
        worker_settings,
    )

    assert calls == [10, 9, 1]
    dynamic = result["task_0"]["giotto_dynamic_batching"]
    assert dynamic["initial_max_tokens_per_batch"] == 100
    assert dynamic["effective_max_tokens_per_batch"] == 90
    assert dynamic["initial_max_batch_size"] == 10
    assert dynamic["effective_max_batch_size"] == 9
    assert dynamic["oom_count"] == 1
    assert result["task_0"]["predecoded_candidate_metadata"][0]["giotto_dynamic_batching"] == dynamic


def test_kaggle_competition_rerun_forces_test_mode_off(monkeypatch):
    import src.modules.pipeline_orchestrator as po

    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "true")
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setattr(po.config, "IS_KAGGLE", True, raising=False)
    monkeypatch.setattr(po.config, "TEST_MODE", True, raising=False)
    monkeypatch.setattr(po.config, "DATA_PATH", "/kaggle/input/arc-agi_evaluation_challenges.json", raising=False)
    monkeypatch.setattr(
        po.config,
        "get_data_path",
        lambda: "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json",
        raising=False,
    )

    _maybe_enable_test_mode_via_env_or_taskid()

    assert os.environ["TEST_MODE"] == "false"
    assert po.config.TEST_MODE is False
    assert po.config.DATA_PATH.endswith("arc-agi_test_challenges.json")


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


def test_build_train_args_allows_swp_start_only_interval():
    settings = {
        "general": {
            "max_input_length": 4096,
            "max_target_length": 1024,
        },
        "training": {
            "use_swp": True,
            "swp_scale": 0.25,
            "swp_step_interval": 0,
            "swp_apply_at_start": True,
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

    assert args["use_swp"] is True
    assert args["swp_scale"] == 0.25
    assert args["swp_step_interval"] == 0
    assert args["swp_apply_at_start"] is True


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
    assert scored[0]["grid"] == [[1]]
    assert scored[0]["score_components"] == [
        {"transform": "identity", "traversal": "row_by_row", "loglikelihood": 1.0}
    ]
    assert any(item.get("unscored") for item in scored)


def test_score_candidates_batches_teacher_forced_components(monkeypatch):
    calls: list[tuple[list[str], list[str]]] = []

    def _fake_batch_ll(_model, _tokenizer, prompt_texts, target_texts, _device, **_kwargs):
        calls.append((list(prompt_texts), list(target_texts)))
        offset = sum(len(batch[0]) for batch in calls[:-1])
        return [float(offset + idx + 1) for idx in range(len(prompt_texts))]

    monkeypatch.setattr(giotto_mod, "teacher_forced_loglikelihood_batch", _fake_batch_ll)

    settings = GiottoSettings(
        enabled=True,
        return_top_k=1,
        scoring_use_d4=False,
        scoring_candidate_limit=3,
        scoring_traversals=("row_by_row",),
        scoring_batch_size=2,
    )
    task = {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[1]]}]}
    candidates = [
        {"grid": [[1]], "occurrence_count": 5, "beam_logprob": -0.1, "source_views": []},
        {"grid": [[2]], "occurrence_count": 4, "beam_logprob": -0.2, "source_views": []},
        {"grid": [[3]], "occurrence_count": 3, "beam_logprob": -0.3, "source_views": []},
    ]

    scored = score_candidates(task, candidates, object(), object(), None, settings)

    assert [len(batch[0]) for batch in calls] == [2, 1]
    assert [item["score"] for item in scored] == [1.0, 2.0, 3.0]
    assert scored[0]["grid"] == [[1]]
    assert scored[0]["score_components"] == [
        {"transform": "identity", "traversal": "row_by_row", "loglikelihood": 1.0}
    ]


def test_select_giotto_candidates_occurrence_policy_keeps_ranked_order():
    settings = GiottoSettings(enabled=True, return_top_k=2, rerank_policy="occurrence_first")
    ranked = [
        {"grid": [[1]], "occurrence_count": 30, "score": -10.0, "beam_logprob": -0.1},
        {"grid": [[2]], "occurrence_count": 20, "score": -100.0, "beam_logprob": -0.2},
        {"grid": [[3]], "occurrence_count": 20, "score": -1.0, "beam_logprob": -0.3},
    ]

    selected = select_giotto_candidates(ranked, settings)

    assert [item["grid"] for item in selected] == [[[1]], [[2]]]


def test_select_giotto_candidates_score_first_keeps_unscored_last():
    settings = GiottoSettings(enabled=True, return_top_k=2, rerank_policy="score_first")
    ranked = [
        {"grid": [[1]], "occurrence_count": 8, "score": float("-inf"), "beam_logprob": -0.01},
        {"grid": [[2]], "occurrence_count": 2, "score": -40.0, "beam_logprob": -0.20},
        {"grid": [[3]], "occurrence_count": 3, "score": -264.0, "beam_logprob": -0.10},
    ]

    selected = select_giotto_candidates(ranked, settings)

    assert [item["grid"] for item in selected] == [[[2]], [[3]]]


def test_build_giotto_ttt_items_keeps_single_demo_tasks():
    task = {
        "train": [{"input": [[1, 2]], "output": [[3, 4]]}],
        "test": [{"input": [[9, 9]]}],
    }
    settings = GiottoSettings(
        enabled=True,
        ttt_use_all_d4=False,
        ttt_color_permutations=1,
        ttt_demo_reorders=1,
    )

    items = build_giotto_ttt_items(task, settings, task_key="single-demo")

    assert items
    assert items[0]["prompt_task"]["train"] == []
    assert items[0]["target_grid"]
    assert len(items[0]["target_grid"]) == 1
    assert len(items[0]["target_grid"][0]) == 2
    assert items[0]["prompt_task"]["test"][0]["input"]


def test_select_giotto_candidates_beam_similarity_slot2_overrides_low_occurrence_beam():
    first = [[1 for _col in range(10)] for _row in range(10)]
    similar = [row[:] for row in first]
    similar[9][9] = 2
    low_occurrence_beam = [[2 for _col in range(10)] for _row in range(10)]
    settings = GiottoSettings(enabled=True, return_top_k=2, rerank_policy="beam_then_similarity_slot2")
    ranked = [
        {"grid": first, "occurrence_count": 100, "score": -10.0, "beam_logprob": -0.10},
        {"grid": [[3]], "occurrence_count": 8, "score": -20.0, "beam_logprob": -0.50},
        {"grid": low_occurrence_beam, "occurrence_count": 1, "score": -30.0, "beam_logprob": -0.01},
        {"grid": similar, "occurrence_count": 4, "score": -40.0, "beam_logprob": -0.80},
    ]

    selected = select_giotto_candidates(ranked, settings)

    assert [item["grid"] for item in selected] == [first, similar]
    assert selected[1]["selection_reason"] == "beam_similarity_low_occurrence_override"
    assert selected[1]["_giotto_same_shape_top1_similarity"] == 0.99


def test_select_giotto_candidates_beam_similarity_slot2_keeps_nonweak_beam_candidate():
    first = [[1 for _col in range(10)] for _row in range(10)]
    similar = [row[:] for row in first]
    similar[9][9] = 2
    beam_candidate = [[2 for _col in range(10)] for _row in range(10)]
    settings = GiottoSettings(enabled=True, return_top_k=2, rerank_policy="beam_then_similarity_slot2")
    ranked = [
        {"grid": first, "occurrence_count": 100, "score": -10.0, "beam_logprob": -0.10},
        {"grid": beam_candidate, "occurrence_count": 2, "score": -30.0, "beam_logprob": -0.01},
        {"grid": similar, "occurrence_count": 4, "score": -40.0, "beam_logprob": -0.80},
    ]

    selected = select_giotto_candidates(ranked, settings)

    assert [item["grid"] for item in selected] == [first, beam_candidate]
    assert selected[1]["selection_reason"] == "beam_similarity_slot2_beam"


def test_select_giotto_candidates_hybrid_promotes_raw_score_per_cell_slot2():
    settings = GiottoSettings(
        enabled=True,
        return_top_k=2,
        rerank_policy="hybrid_slot2",
        hybrid_slot2_consensus_min_group_size=99,
    )
    ranked = [
        {"grid": [[1]], "occurrence_count": 30, "score": -10.0, "beam_logprob": -0.1},
        {"grid": [[2]], "occurrence_count": 20, "score": -100.0, "beam_logprob": -0.2},
        {"grid": [[3]], "occurrence_count": 20, "score": -1.0, "beam_logprob": -0.3},
    ]

    selected = select_giotto_candidates(ranked, settings)

    assert [item["grid"] for item in selected] == [[[1]], [[3]]]
    assert selected[1]["selection_reason"] == "hybrid_raw_score_per_cell"
    assert selected[1]["_giotto_score_per_cell_rankpct"] == 1.0


def test_select_giotto_candidates_hybrid_slot1_swap_is_opt_in():
    ranked = [
        {"grid": [[1]], "occurrence_count": 100, "score": -100.0, "beam_logprob": -0.10},
        {"grid": [[2]], "occurrence_count": 90, "score": -1.0, "beam_logprob": -0.20},
        {"grid": [[3]], "occurrence_count": 10, "score": -50.0, "beam_logprob": -0.30},
    ]
    disabled = GiottoSettings(
        enabled=True,
        return_top_k=2,
        rerank_policy="hybrid_slot2",
        hybrid_slot2_consensus_min_group_size=99,
        hybrid_slot2_slot1_guard_enabled=False,
        hybrid_slot2_slot1_swap_enabled=False,
    )
    enabled = GiottoSettings(
        enabled=True,
        return_top_k=2,
        rerank_policy="hybrid_slot2",
        hybrid_slot2_consensus_min_group_size=99,
        hybrid_slot2_slot1_guard_enabled=False,
        hybrid_slot2_slot1_swap_enabled=True,
        hybrid_slot2_slot1_swap_max_occ_ratio=1.15,
        hybrid_slot2_slot1_swap_min_score_diff=10.0,
        hybrid_slot2_slot1_swap_min_pct_diff=0.30,
    )

    disabled_selected = select_giotto_candidates(ranked, disabled)
    enabled_selected = select_giotto_candidates(ranked, enabled)

    assert [item["grid"] for item in disabled_selected] == [[[1]], [[2]]]
    assert [item["grid"] for item in enabled_selected] == [[[2]], [[1]]]
    assert enabled_selected[0]["selection_reason"] == "slot1_swap_override"


def test_select_giotto_candidates_hybrid_slot1_guard():
    ranked = [
        {"grid": [[1]], "occurrence_count": 100, "score": -100.0, "beam_logprob": -10.0},
        {"grid": [[2]], "occurrence_count": 90, "score": -1.0, "beam_logprob": -0.1},
        {"grid": [[3]], "occurrence_count": 10, "score": -50.0, "beam_logprob": -2.0},
    ]
    settings = GiottoSettings(
        enabled=True,
        return_top_k=2,
        rerank_policy="hybrid_slot2",
        hybrid_slot2_consensus_min_group_size=99,
        hybrid_slot2_slot1_guard_enabled=True,
        hybrid_slot2_slot1_guard_min_occurrence=16.0,
        hybrid_slot2_slot1_guard_max_occ_ratio=2.0,
        hybrid_slot2_slot1_guard_min_score_per_cell_rankpct=0.50,
        hybrid_slot2_slot1_guard_min_score_per_cell_delta=0.20,
        hybrid_slot2_slot1_guard_min_beam_rankpct=0.50,
    )

    selected = select_giotto_candidates(ranked, settings)
    assert [item["grid"] for item in selected] == [[[2]], [[1]]]
    assert selected[0]["selection_reason"] == "slot1_guard_override"


def test_select_giotto_candidates_hybrid_uses_consensus_when_raw_gate_fails():
    settings = GiottoSettings(enabled=True, return_top_k=2, rerank_policy="hybrid_slot2")
    common_prefix = [1, 1, 1, 1]
    ranked = [
        {"grid": [[9]], "occurrence_count": 100, "score": -10.0, "beam_logprob": -0.1},
        {"grid": [common_prefix, [1, 1, 1, 2]], "occurrence_count": 10, "score": -100.0, "beam_logprob": -0.2},
        {"grid": [common_prefix, [1, 1, 1, 3]], "occurrence_count": 9, "score": -90.0, "beam_logprob": -0.3},
        {"grid": [common_prefix, [1, 1, 1, 4]], "occurrence_count": 8, "score": -80.0, "beam_logprob": -0.4},
    ]

    selected = select_giotto_candidates(ranked, settings)

    assert selected[0]["grid"] == [[9]]
    assert selected[1]["grid"] == [common_prefix, [1, 1, 1, 2]]
    assert selected[1]["is_consensus"] is True
    assert selected[1]["selection_reason"] == "hybrid_consensus"
    assert selected[1]["consensus_agreement"] >= 0.9


def test_select_giotto_candidates_hybrid_low_occurrence_override_replaces_raw_slot2():
    settings = GiottoSettings(
        enabled=True,
        return_top_k=2,
        rerank_policy="hybrid_slot2",
        hybrid_slot2_consensus_min_group_size=99,
    )
    ranked = [
        {"grid": [[1]], "occurrence_count": 30, "score": -10.0, "beam_logprob": -0.10},
        {"grid": [[2]], "occurrence_count": 8, "score": -100.0, "beam_logprob": -0.20},
        {"grid": [[3]], "occurrence_count": 2, "score": -1.0, "beam_logprob": -0.05},
    ]

    selected = select_giotto_candidates(ranked, settings)

    assert [item["grid"] for item in selected] == [[[1]], [[3]]]
    assert selected[1]["selection_reason"] == "hybrid_low_occurrence_override"
    assert selected[1]["_giotto_score_per_cell_rankpct"] == 1.0
    assert selected[1]["_giotto_beam_logprob_rankpct"] == 1.0


def test_select_giotto_candidates_hybrid_can_disable_low_occurrence_override():
    settings = GiottoSettings(
        enabled=True,
        return_top_k=2,
        rerank_policy="hybrid_slot2",
        hybrid_slot2_consensus_min_group_size=99,
        hybrid_slot2_low_occurrence_override_enabled=False,
    )
    ranked = [
        {"grid": [[1]], "occurrence_count": 30, "score": -10.0, "beam_logprob": -0.10},
        {"grid": [[2]], "occurrence_count": 8, "score": -100.0, "beam_logprob": -0.20},
        {"grid": [[3]], "occurrence_count": 2, "score": -1.0, "beam_logprob": -0.05},
    ]

    selected = select_giotto_candidates(ranked, settings)

    assert [item["grid"] for item in selected] == [[[1]], [[2]]]


def test_select_giotto_candidates_hybrid_low_occurrence_override_keeps_strong_raw_slot2():
    settings = GiottoSettings(
        enabled=True,
        return_top_k=2,
        rerank_policy="hybrid_slot2",
        hybrid_slot2_consensus_min_group_size=99,
    )
    ranked = [
        {"grid": [[1]], "occurrence_count": 100, "score": -10.0, "beam_logprob": -0.10},
        {"grid": [[2]], "occurrence_count": 86, "score": -100.0, "beam_logprob": -0.20},
        {"grid": [[3]], "occurrence_count": 2, "score": -1.0, "beam_logprob": -0.05},
    ]

    selected = select_giotto_candidates(ranked, settings)

    assert [item["grid"] for item in selected] == [[[1]], [[2]]]


def test_select_giotto_candidates_hybrid_near_top1_override_replaces_score_slot2():
    settings = GiottoSettings(
        enabled=True,
        return_top_k=2,
        rerank_policy="hybrid_slot2",
        hybrid_slot2_consensus_min_group_size=99,
        hybrid_slot2_low_occurrence_override_enabled=False,
        hybrid_slot2_near_top1_min_similarity=0.70,
        hybrid_slot2_near_top1_min_similarity_gain_vs_current=0.50,
        hybrid_slot2_near_top1_min_occurrence=40,
        hybrid_slot2_near_top1_min_beam_rankpct=0.50,
    )
    ranked = [
        {"grid": [[1, 1], [1, 1]], "occurrence_count": 100, "score": -10.0, "beam_logprob": -0.10},
        {"grid": [[2, 2], [2, 2]], "occurrence_count": 40, "score": -1.0, "beam_logprob": -0.20},
        {"grid": [[1, 1], [1, 2]], "occurrence_count": 40, "score": -100.0, "beam_logprob": -0.05},
    ]

    selected = select_giotto_candidates(ranked, settings)

    assert [item["grid"] for item in selected] == [[[1, 1], [1, 1]], [[1, 1], [1, 2]]]
    assert selected[1]["selection_reason"] == "hybrid_near_top1_override"
    assert selected[1]["_giotto_same_shape_top1_similarity"] == 0.75


def test_select_giotto_candidates_hybrid_weak_raw_override_replaces_low_occurrence_slot2():
    settings = GiottoSettings(
        enabled=True,
        return_top_k=2,
        rerank_policy="hybrid_slot2",
        hybrid_slot2_consensus_min_group_size=99,
        hybrid_slot2_low_occurrence_override_enabled=False,
        hybrid_slot2_near_top1_override_enabled=False,
        hybrid_slot2_weak_raw_max_current_occurrence=10,
        hybrid_slot2_weak_raw_min_occurrence=6,
        hybrid_slot2_weak_raw_min_occurrence_ratio_vs_current=0.5,
        hybrid_slot2_weak_raw_min_score_per_cell_gain_vs_current=0.05,
        hybrid_slot2_weak_raw_min_similarity_gain_vs_current=0.0,
    )
    ranked = [
        {"grid": [[1, 1], [1, 2]], "occurrence_count": 10, "score": -10.0, "beam_logprob": -0.10},
        {"grid": [[1, 2], [2, 2]], "occurrence_count": 9, "score": -100.0, "beam_logprob": -0.05},
        {"grid": [[1, 1], [2, 2]], "occurrence_count": 6, "score": -1.0, "beam_logprob": -0.20},
    ]

    selected = select_giotto_candidates(ranked, settings)

    assert [item["grid"] for item in selected] == [[[1, 1], [1, 2]], [[1, 1], [2, 2]]]
    assert selected[1]["selection_reason"] == "hybrid_weak_raw_score_per_cell_override"
    assert selected[1]["_giotto_same_shape_top1_similarity"] == 0.75


def test_select_giotto_candidates_hybrid_weak_raw_override_requires_similarity_guard():
    settings = GiottoSettings(
        enabled=True,
        return_top_k=2,
        rerank_policy="hybrid_slot2",
        hybrid_slot2_consensus_min_group_size=99,
        hybrid_slot2_low_occurrence_override_enabled=False,
        hybrid_slot2_near_top1_override_enabled=False,
        hybrid_slot2_weak_raw_min_similarity_gain_vs_current=0.0,
    )
    ranked = [
        {"grid": [[1, 1], [1, 1]], "occurrence_count": 10, "score": -10.0, "beam_logprob": -0.10},
        {"grid": [[1, 1], [1, 2]], "occurrence_count": 9, "score": -100.0, "beam_logprob": -0.05},
        {"grid": [[2, 2], [2, 2]], "occurrence_count": 6, "score": -1.0, "beam_logprob": -0.20},
    ]

    selected = select_giotto_candidates(ranked, settings)

    assert [item["grid"] for item in selected] == [[[1, 1], [1, 1]], [[1, 1], [1, 2]]]


def test_select_giotto_candidates_hybrid_small_consensus_raw_override():
    settings = GiottoSettings(
        enabled=True,
        return_top_k=2,
        rerank_policy="hybrid_slot2",
        hybrid_slot2_low_occurrence_override_enabled=False,
        hybrid_slot2_near_top1_override_enabled=False,
        hybrid_slot2_weak_raw_override_enabled=False,
        hybrid_slot2_small_consensus_raw_min_occurrence_rankpct=0.50,
        hybrid_slot2_small_consensus_raw_min_beam_rankpct=0.50,
    )
    consensus_grid = [[1 for _col in range(8)] for _row in range(8)]
    replacement = [row[:] for row in consensus_grid]
    replacement[7][7] = 2
    wrong_variant_1 = [row[:] for row in consensus_grid]
    wrong_variant_2 = [row[:] for row in consensus_grid]
    wrong_variant_2[0][0] = 3
    wrong_variant_3 = [row[:] for row in consensus_grid]
    wrong_variant_3[0][1] = 4
    ranked = [
        {"grid": [[9]], "occurrence_count": 100, "score": -10.0, "beam_logprob": -0.10},
        {"grid": replacement, "occurrence_count": 16, "score": -100.0, "beam_logprob": -0.05},
        {"grid": wrong_variant_1, "occurrence_count": 15, "score": -90.0, "beam_logprob": -0.20},
        {"grid": wrong_variant_2, "occurrence_count": 14, "score": -80.0, "beam_logprob": -0.30},
        {"grid": wrong_variant_3, "occurrence_count": 13, "score": -70.0, "beam_logprob": -0.40},
    ]

    selected = select_giotto_candidates(ranked, settings)

    assert selected[0]["grid"] == [[9]]
    assert selected[1]["grid"] == replacement
    assert selected[1]["selection_reason"] == "hybrid_small_consensus_raw_override"


def test_hybrid_small_consensus_raw_override_respects_group_size_guard():
    settings = GiottoSettings(enabled=True, rerank_policy="hybrid_slot2")
    first = {"grid": [[9]], "occurrence_count": 100}
    current_second = {
        "grid": [[1]],
        "is_consensus": True,
        "consensus_group_size": 8,
        "consensus_agreement": 0.99,
    }
    raw_replacement = {
        "grid": [[2]],
        "occurrence_count": 20,
        "_giotto_occurrence_rankpct": 1.0,
        "_giotto_beam_logprob_rankpct": 1.0,
        "_giotto_same_shape_top1_similarity": 0.0,
    }

    assert (
        giotto_mod._rank_hybrid_small_consensus_raw_slot2(
            [first, current_second, raw_replacement],
            first,
            current_second,
            settings,
        )
        == []
    )


def test_hybrid_consensus_ranking_can_use_score_per_cell_tiebreak():
    exclude_key = ((9,),)
    low_score_high_agreement = {
        "grid": [[1]],
        "is_consensus": True,
        "consensus_agreement": 0.99,
        "consensus_group_size": 4,
        "occurrence_count": 40,
        "score": -10.0,
        "beam_logprob": -0.1,
        "_giotto_score_per_cell_rankpct": 0.0,
    }
    high_score_lower_agreement = {
        "grid": [[2]],
        "is_consensus": True,
        "consensus_agreement": 0.98,
        "consensus_group_size": 4,
        "occurrence_count": 30,
        "score": -9.0,
        "beam_logprob": -0.2,
        "_giotto_score_per_cell_rankpct": 1.0,
    }

    score_weighted = GiottoSettings(
        enabled=True,
        rerank_policy="hybrid_slot2",
        hybrid_slot2_consensus_score_per_cell_weight=0.5,
    )
    agreement_only = GiottoSettings(
        enabled=True,
        rerank_policy="hybrid_slot2",
        hybrid_slot2_consensus_score_per_cell_weight=0.0,
    )

    assert (
        giotto_mod._rank_hybrid_consensus_slot2(
            [low_score_high_agreement, high_score_lower_agreement],
            exclude_key,
            score_weighted,
        )[0]["grid"]
        == [[2]]
    )
    assert (
        giotto_mod._rank_hybrid_consensus_slot2(
            [low_score_high_agreement, high_score_lower_agreement],
            exclude_key,
            agreement_only,
        )[0]["grid"]
        == [[1]]
    )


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


def test_giotto_storage_cleanup_waits_for_snapshot_and_stays_in_reload_root(monkeypatch, tmp_path):
    import src.modules.pipeline_orchestrator as po

    monkeypatch.setattr(po.config, "RELOAD_PATH", str(tmp_path / "model_fine_tuned"))
    monkeypatch.setattr(po.config, "PRESERVE_FINETUNED_MODEL", False)
    monkeypatch.setenv("GIOTTO_CLEANUP_AFTER_PERSIST", "true")

    reload_path = po._build_giotto_reload_path("task/0", 0)
    reload_dir = tmp_path / "model_fine_tuned_giotto" / "run_1" / "task_0"
    reload_dir.mkdir(parents=True)
    (reload_dir / "model.safetensors").write_bytes(b"weights")
    (reload_dir / "optimizer.pt").write_bytes(b"optimizer")
    prepared_dir = reload_dir.parent / "task_0__train_dataset_prepared__pid12__34"
    prepared_dir.mkdir()
    (prepared_dir / "state.arrow").write_bytes(b"dataset")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "must-keep.bin").write_bytes(b"keep")

    deferred = _cleanup_giotto_storage_after_persist(
        "task/0",
        0,
        predictions_persisted=False,
        model_path=reload_path,
        reason="before atomic snapshot",
    )
    assert deferred["status"] == "deferred"
    assert reload_dir.exists()
    assert prepared_dir.exists()

    cleaned = _cleanup_giotto_storage_after_persist(
        "task/0",
        0,
        predictions_persisted=True,
        model_path=reload_path,
        reason="after atomic snapshot",
    )
    assert cleaned["status"] == "cleaned"
    assert cleaned["removed_bytes"] >= len(b"weights") + len(b"optimizer") + len(b"dataset")
    assert cleaned["retained_bytes"] == 0
    assert not reload_dir.exists()
    assert not prepared_dir.exists()
    assert (outside / "must-keep.bin").is_file()


def test_giotto_storage_cleanup_preserves_artifacts_when_opted_out(monkeypatch, tmp_path):
    import src.modules.pipeline_orchestrator as po

    monkeypatch.setattr(po.config, "RELOAD_PATH", str(tmp_path / "model_fine_tuned"))
    monkeypatch.setattr(po.config, "PRESERVE_FINETUNED_MODEL", False)
    monkeypatch.setenv("GIOTTO_CLEANUP_AFTER_PERSIST", "false")
    reload_dir = tmp_path / "model_fine_tuned_giotto" / "run_1" / "task_0"
    reload_dir.mkdir(parents=True)
    (reload_dir / "model.safetensors").write_bytes(b"weights")

    result = _cleanup_giotto_storage_after_persist(
        "task_0",
        0,
        predictions_persisted=True,
        reason="explicit retention test",
    )

    assert result["status"] == "disabled"
    assert result["removed_bytes"] == 0
    assert result["retained_bytes"] == len(b"weights")
    assert reload_dir.exists()


def test_giotto_storage_cleanup_retains_failed_artifact_without_prediction(monkeypatch, tmp_path):
    import src.modules.pipeline_orchestrator as po

    monkeypatch.setattr(po.config, "RELOAD_PATH", str(tmp_path / "model_fine_tuned"))
    monkeypatch.setattr(po.config, "PRESERVE_FINETUNED_MODEL", False)
    monkeypatch.setenv("GIOTTO_CLEANUP_AFTER_PERSIST", "true")
    reload_dir = tmp_path / "model_fine_tuned_giotto" / "run_1" / "task_0"
    reload_dir.mkdir(parents=True)
    (reload_dir / "optimizer.pt").write_bytes(b"failed")

    result = _cleanup_giotto_storage_after_persist(
        "task_0",
        0,
        predictions_persisted=True,
        cleanup_allowed=False,
        reason="inference produced no prediction",
    )

    assert result["status"] == "retained_failed"
    assert result["removed_bytes"] == 0
    assert result["retained_bytes"] == len(b"failed")
    assert reload_dir.exists()


def test_giotto_failed_task_cleanup_is_terminal_after_durable_snapshot(monkeypatch, tmp_path):
    import src.modules.pipeline_orchestrator as po

    monkeypatch.setattr(po.config, "RELOAD_PATH", str(tmp_path / "model_fine_tuned"))
    monkeypatch.setattr(po.config, "PRESERVE_FINETUNED_MODEL", False)
    monkeypatch.delenv("GIOTTO_CLEANUP_AFTER_PERSIST", raising=False)
    reload_dir = tmp_path / "model_fine_tuned_giotto" / "run_1" / "task_0"
    reload_dir.mkdir(parents=True)
    (reload_dir / "optimizer.pt").write_bytes(b"failed")

    # Local research runs retain failed checkpoints even at a task terminal
    # boundary unless the deployment explicitly enables cleanup.
    preserved = _cleanup_giotto_storage_after_persist(
        "task_0",
        0,
        predictions_persisted=True,
        cleanup_allowed=False,
        terminal_stage=True,
        reason="local terminal snapshot",
    )
    assert preserved["status"] == "disabled"
    assert reload_dir.exists()

    monkeypatch.setenv("GIOTTO_CLEANUP_AFTER_PERSIST", "true")
    cleaned = _cleanup_giotto_storage_after_persist(
        "task_0",
        0,
        predictions_persisted=True,
        cleanup_allowed=False,
        terminal_stage=True,
        reason="Kaggle terminal snapshot",
    )
    assert cleaned["status"] == "cleaned"
    assert cleaned["removed_bytes"] == len(b"failed")
    assert cleaned["retained_bytes"] == 0
    assert not reload_dir.exists()


def test_giotto_final_sweep_retains_tasks_without_confirmed_completion(monkeypatch, tmp_path):
    import src.modules.pipeline_orchestrator as po

    monkeypatch.setattr(po.config, "RELOAD_PATH", str(tmp_path / "model_fine_tuned"))
    monkeypatch.setattr(po.config, "PRESERVE_FINETUNED_MODEL", False)
    monkeypatch.setenv("GIOTTO_CLEANUP_AFTER_PERSIST", "true")
    reload_dir = tmp_path / "model_fine_tuned_giotto" / "run_1" / "task_0"
    reload_dir.mkdir(parents=True)
    (reload_dir / "optimizer.pt").write_bytes(b"failed")
    unconfirmed = reload_dir.parent / "unconfirmed"
    unconfirmed.mkdir()
    (unconfirmed / "optimizer.pt").write_bytes(b"possibly active")

    result = po._cleanup_giotto_run_storage_after_persist(
        [
            {"base_key": "task_0", "task_keys": ["task_0"]},
            {"base_key": "unconfirmed", "task_keys": ["unconfirmed"]},
        ],
        0,
        predictions_persisted=True,
        eligible_task_keys={"task_0"},
        terminal_stage=False,
        reason="verified final submission",
    )

    assert result["status"] == "retained_failed"
    assert result["removed_bytes"] == len(b"failed")
    assert result["retained_bytes"] == len(b"possibly active")
    assert not reload_dir.exists()
    assert (unconfirmed / "optimizer.pt").read_bytes() == b"possibly active"


def test_submission_snapshot_empty_key_is_a_successful_noop(monkeypatch):
    import src.modules.pipeline_orchestrator as po

    def _unexpected_writer(*_args, **_kwargs):
        raise AssertionError("empty submission snapshot must not invoke a writer")

    monkeypatch.setattr(po, "make_submission", _unexpected_writer)
    monkeypatch.setattr(po, "make_submission_with_consensus", _unexpected_writer)

    assert _persist_submission_snapshot(SimpleNamespace(), [], reason="empty Giotto wave") is True
    assert _persist_submission_snapshot(
        SimpleNamespace(),
        [],
        reason="empty Giotto durable wave",
        verify_durable=True,
    ) is False


def test_durable_snapshot_rejects_missing_temp_write(monkeypatch, tmp_path):
    import src.modules.pipeline_orchestrator as po

    target = tmp_path / "submission.json"
    previous = {"task_a": [{"attempt_1": [[0]], "attempt_2": [[0]]}]}
    target.write_text(json.dumps(previous), encoding="utf-8")
    monkeypatch.setattr(po.config, "SUBMISSION_PATH", str(target))
    monkeypatch.setattr(
        po,
        "make_submission",
        lambda *_args, **_kwargs: (
            {"task_a": [{"attempt_1": [[1]], "attempt_2": [[1]]}]},
            {},
        ),
    )
    monkeypatch.setattr(po, "get_nested_setting", lambda *args, **kwargs: {})

    assert _persist_submission_snapshot(
        SimpleNamespace(aggregated_predictions={}),
        ["task_a"],
        reason="simulated disk-full writer",
        verify_durable=True,
    ) is False
    assert json.loads(target.read_text(encoding="utf-8")) == previous
    assert list(tmp_path.glob(".submission.json.giotto-*.tmp")) == []


def test_durable_snapshot_accepts_real_make_submission_dict(monkeypatch, tmp_path):
    import src.modules.pipeline_orchestrator as po

    target = tmp_path / "submission.json"
    monkeypatch.setattr(po.config, "SUBMISSION_PATH", str(target))
    # Keep this on the production make_submission path.  The consensus branch
    # returns a tuple, while make_submission returns the dict being verified.
    monkeypatch.setattr(po, "get_nested_setting", lambda *args, **kwargs: {})

    assert _persist_submission_snapshot(
        SimpleNamespace(aggregated_predictions={"task_a_0": [[[1]]]}),
        ["task_a_0"],
        reason="real dict writer",
        verify_durable=True,
    ) is True
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "task_a": [{"attempt_1": [[1]], "attempt_2": [[0]]}],
    }


def test_durable_snapshot_verifier_rejects_missing_file(tmp_path):
    expected = {"task_a": [{"attempt_1": [[1]], "attempt_2": [[0]]}]}

    assert _verify_submission_snapshot_durable(expected, tmp_path / "missing.json") is False


def test_durable_snapshot_verifier_rejects_different_file(tmp_path):
    expected = {"task_a": [{"attempt_1": [[1]], "attempt_2": [[0]]}]}
    target = tmp_path / "submission.json"
    target.write_text(
        json.dumps({"task_a": [{"attempt_1": [[9]], "attempt_2": [[0]]}]}),
        encoding="utf-8",
    )

    assert _verify_submission_snapshot_durable(expected, target) is False


def test_durable_snapshot_verifier_rejects_partial_json_file(tmp_path):
    expected = {"task_a": [{"attempt_1": [[1]], "attempt_2": [[0]]}]}
    target = tmp_path / "submission.json"
    target.write_text('{"task_a": [', encoding="utf-8")

    assert _verify_submission_snapshot_durable(expected, target) is False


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
        SimpleNamespace(model_path="base-model", get=lambda name, section=None, default=None: default),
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


def test_run_giotto_mode_persists_submission_after_each_task(monkeypatch, tmp_path):
    import src.modules.pipeline_orchestrator as po

    monkeypatch.setattr(po.config, "SUBMISSION_PATH", str(tmp_path / "submission.json"))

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
        group_itemized_test_items=True,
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
        payload = {key: list(predictions.get(key, [])) for key in task_keys}
        submission_snapshots.append(payload)
        Path(output_path).write_text(json.dumps(payload), encoding="utf-8")
        return payload, {}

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


def test_run_giotto_mode_falls_back_to_base_inference_after_ttt_timeout(monkeypatch, tmp_path):
    import src.modules.pipeline_orchestrator as po

    monkeypatch.setattr(po.config, "SUBMISSION_PATH", str(tmp_path / "submission.json"))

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
        group_itemized_test_items=True,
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
        payload = {key: list(predictions.get(key, [])) for key in task_keys}
        Path(output_path).write_text(json.dumps(payload), encoding="utf-8")
        return payload, {}

    def _fake_ttt(_mc, _settings, task_key, _run_num, _train_ds, **_kwargs):
        ttt_calls.append(task_key)
        if task_key == "task_a":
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
    assert ttt_calls == ["task_a", "task_b"]
    assert infer_model_paths[0] == "base-model"
    assert infer_model_paths[1] == "/tmp/adapter-checkpoint"
    assert state.aggregated_predictions["task_a_0"] == [[[1]]]
    assert state.aggregated_predictions["task_b_0"] == [[[1]]]


def test_run_giotto_mode_decode_only_uses_base_model_without_task_ttt(monkeypatch):
    import src.modules.pipeline_orchestrator as po

    tasks = TaskLoadResult(
        all_task_data={
            "task_a_0": {
                "train": [{"input": [[1]], "output": [[1]]}, {"input": [[2]], "output": [[2]]}],
                "test": [{"input": [[1]]}],
            },
        },
        submission_keys=["task_a_0"],
        loaded_keys=["task_a_0"],
        active_keys=["task_a_0"],
    )
    state = prepare_initial_state(tasks)
    state.per_run_predictions[0] = {}
    state.per_model_predictions[0] = {key: [] for key in tasks.submission_keys}

    settings = {
        "general": {"max_input_length": 4096, "max_target_length": 1000},
        "training": {"self_ensemble_count": 1, "num_train_epochs": 1},
        "inference": {
            "giotto": {
                "enabled": True,
                "generation": {"num_views": 1, "beam_size": 1, "traversal": "row_by_row"},
                "ttt": {"skip_task_ttt": True, "max_items": 4},
                "scoring": {"use_d4": False, "traversals": ["row_by_row"], "candidate_limit": 1},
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
        model_path="saved-ttt-model",
        model_basename="codet5-small-saved-ttt",
        settings=settings,
        get=_getter,
        is_causal=False,
        is_coda=False,
        ttt_enabled=False,
        airv_enabled=False,
        self_ensemble_runs=1,
        task_group_size=None,
        group_itemized_test_items=True,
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

    runtime = SimpleNamespace(
        run_logger=_DummyRunLogger(),
        session_logger=SimpleNamespace(log_run_completion=lambda *args, **kwargs: None),
        start_time=time.time(),
        current_model_deadline=time.time() + 600,
        is_kaggle=False,
    )
    infer_model_paths: list[str] = []

    def _fake_infer(model_path, payload, _mc, **_kwargs):
        infer_model_paths.append(model_path)
        task_key = next(iter(payload))
        return {task_key: [{"texts": ["5 1 1 1"], "decoder": {"geom_name": "identity", "colmap_inv": {0: 0, 1: 1}}}]}

    def _fake_postprocess(raw_pred, mc_arg, state_arg, model_idx, run_num, averaged_mode=False):
        task_key = next(iter(raw_pred))
        state_arg.aggregated_predictions[task_key] = [[[1]]]
        return {"raw_outputs": 1, "parsed_outputs": 1, "valid_outputs": 1}

    monkeypatch.setattr(po, "build_giotto_ttt_items", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("TTT built")))
    monkeypatch.setattr(po, "_run_giotto_task_ttt", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("TTT ran")))
    monkeypatch.setattr(po, "make_submission", lambda predictions, task_keys, output_path: {})
    monkeypatch.setattr(po, "_infer_for_payload", _fake_infer)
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

    assert remaining == ["task_a_0"]
    assert infer_model_paths == ["saved-ttt-model"]
    assert state.aggregated_predictions["task_a_0"] == [[[1]]]


def test_giotto_multiprocess_persists_partial_wave_before_stop(monkeypatch, tmp_path):
    import torch.multiprocessing as torch_mp
    import src.modules.pipeline_orchestrator as po

    monkeypatch.setattr(po.config, "SUBMISSION_PATH", str(tmp_path / "submission.json"))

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
        "general": {"max_input_length": 10000, "max_target_length": 1000},
        "training": {"self_ensemble_count": 1},
        "inference": {
            "giotto": {
                "enabled": True,
                "force_single_worker": False,
                "disable_task_sharding": False,
                "worker_processes": 2,
                "return_top_k": 2,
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
        model_path="giotto-base-model",
        model_basename="giotto-base-model",
        settings=settings,
        get=_getter,
        is_causal=False,
        is_coda=False,
        ttt_enabled=False,
        airv_enabled=False,
        self_ensemble_runs=1,
        task_group_size=None,
        group_itemized_test_items=True,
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

    class _FakeManager:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def dict(self):
            return {}

        def Queue(self):
            class _FakeQueue:
                def __init__(self):
                    self.items = []

                def put(self, item):
                    self.items.append(item)

            return _FakeQueue()

    class _FakeProc:
        def __init__(self, exitcode=0, pid=1000):
            self.exitcode = exitcode
            self.pid = pid

        def is_alive(self):
            return False

        def join(self, timeout=None):
            return None

    queue_ref = {}
    restarted_ranks = []

    def _fake_start_queue_workers(_mp, _payload, shared_dict, work_queue, *, nprocs):
        assert nprocs == 2
        assert len(work_queue.items) == 2
        queue_ref["queue"] = work_queue
        shared_dict[0] = {
            "raw_predictions": {
                "task_a_0": [
                    {"texts": ["5 1 1 1"], "decoder": {"geom_name": "identity", "colmap_inv": {0: 0, 1: 1}}}
                ]
            },
            "stats": {"ttt_items": 1, "inference_items": 1, "raw_outputs": 1, "parsed_outputs": 1, "valid_outputs": 1},
            "errors": [],
            "completed_keys": ["task_a_0"],
            "stop_requested": True,
            "active_unit": None,
        }
        shared_dict[1] = {
            "raw_predictions": {},
            "stats": {"ttt_items": 0, "inference_items": 0},
            "errors": [
                {
                    "bucket": "inference_errors",
                    "task_key": "task_b_0",
                    "stage": "giotto_inference",
                    "error": "deadline reached",
                    "stop": True,
                }
            ],
            "completed_keys": [],
            "stop_requested": True,
            "active_unit": {"base_key": "task_b", "task_keys": ["task_b_0"]},
        }
        return SimpleNamespace(processes=[_FakeProc(exitcode=0, pid=1001), _FakeProc(exitcode=1, pid=1002)])

    def _fake_start_queue_worker(_mp, rank, _payload, _shared_dict, work_queue):
        restarted_ranks.append(rank)
        assert rank == 1
        assert work_queue.items[-1]["task_keys"] == ["task_b_0"]
        return _FakeProc(exitcode=0, pid=2001)

    submission_snapshots = []

    def _fake_make_submission(predictions, task_keys, output_path):
        payload = {key: list(predictions.get(key, [])) for key in task_keys}
        submission_snapshots.append(payload)
        Path(output_path).write_text(json.dumps(payload), encoding="utf-8")
        return payload, {}

    def _fake_postprocess(raw_pred, mc_arg, state_arg, model_idx, run_num, averaged_mode=False):
        assert "task_a_0" in raw_pred
        state_arg.aggregated_predictions["task_a_0"] = [[[1]]]
        return {"raw_outputs": 1, "parsed_outputs": 1, "valid_outputs": 1}

    monkeypatch.setattr(torch_mp, "Manager", lambda: _FakeManager())
    monkeypatch.setattr(po, "_start_giotto_queue_workers", _fake_start_queue_workers)
    monkeypatch.setattr(po, "_start_giotto_queue_worker", _fake_start_queue_worker)
    monkeypatch.setattr(po, "make_submission", _fake_make_submission)
    monkeypatch.setattr(po, "make_submission_with_consensus", lambda predictions, task_keys, output_path, **_kwargs: _fake_make_submission(predictions, task_keys, output_path))
    monkeypatch.setattr(po, "get_nested_setting", lambda *args, **kwargs: {})
    monkeypatch.setattr(po, "_accumulate_ttrl_candidates_for_raw_pred", lambda *args, **kwargs: None)
    monkeypatch.setattr(po, "_postprocess_and_aggregate", _fake_postprocess)
    monkeypatch.setattr(po, "_score_and_log", lambda *args, **kwargs: None)
    monkeypatch.setattr(po, "_filter_active_tasks", lambda state_arg, active_task_keys, model_settings: (active_task_keys, {}))

    remaining = _run_giotto_mode_multiprocess(
        runtime,
        tasks,
        state,
        mc,
        model_idx=0,
        logged_model_idx=0,
        current_model_settings=settings,
        active_task_keys=list(tasks.active_keys),
        worker_count=2,
    )

    assert remaining == tasks.active_keys
    assert len(submission_snapshots) == 2
    assert submission_snapshots[0]["task_a_0"] == [[[1]]]
    assert submission_snapshots[0]["task_b_0"] == []
    assert submission_snapshots[1]["task_a_0"] == [[[1]]]
    assert submission_snapshots[1]["task_b_0"] == []
    assert restarted_ranks == [1]
    assert queue_ref["queue"].items[-1]["task_keys"] == ["task_b_0"]
