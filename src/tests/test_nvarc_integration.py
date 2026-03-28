from __future__ import annotations

import importlib
from pathlib import Path
import sys

try:
    from src.modules.dataset_generator import _prepare_prompt_task
    from src.modules.grid_utils import makeprompt, output_to_grid
    from src.modules.inference_worker import (
        _assemble_predictions_nvarc_notebook,
        _build_nvarc_notebook_scoring_tasks,
    )
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.modules.dataset_generator import _prepare_prompt_task
    from src.modules.grid_utils import makeprompt, output_to_grid
    from src.modules.inference_worker import (  # type: ignore
        _assemble_predictions_nvarc_notebook,
        _build_nvarc_notebook_scoring_tasks,
    )


def test_makeprompt_nvarc_chat_format():
    task = {
        "train": [
            {"input": [[1, 2], [3, 4]], "output": [[4, 3], [2, 1]]},
        ],
        "test": [
            {"input": [[5, 6], [7, 8]]},
        ],
    }

    prompt = makeprompt(task, style="nvarc_chat")

    expected = (
        "<|im_start|>user\n12\n34<|im_end|><|im_start|>assistant\n43\n21<|im_end|>"
        "<|im_start|>user\n56\n78<|im_end|><|im_start|>assistant\n"
    )
    assert prompt == expected


def test_makeprompt_nvarc_chat_ignores_symbol_encoding(monkeypatch):
    import src.modules.grid_utils as grid_utils

    monkeypatch.setitem(grid_utils.SYMBOL_ENCODING, "enabled", True)
    monkeypatch.setitem(grid_utils.SYMBOL_ENCODING, "scheme", "letters")

    task = {
        "train": [
            {"input": [[1, 2]], "output": [[3, 4]]},
        ],
        "test": [
            {"input": [[5, 6]]},
        ],
    }

    prompt = grid_utils.makeprompt(task, style="nvarc_chat")
    assert "12" in prompt
    assert "34" in prompt
    assert "56" in prompt
    assert "bc" not in prompt
    assert "de" not in prompt


def test_output_to_grid_truncates_chat_sentinels():
    text = "43\n21<|im_end|><|im_start|>user\n999\n999"
    assert output_to_grid(text) == [[4, 3], [2, 1]]


def test_nvarc_model_config_resolves_env_override(tmp_path, monkeypatch):
    config_dir = tmp_path / "nvarc-model"
    config_dir.mkdir()
    (config_dir / "config.json").write_text("{}")

    monkeypatch.setenv("NVARC_MODEL_PATH", str(config_dir))
    monkeypatch.delenv("QWEN3_4B_GRIDS15_SFT139_PATH", raising=False)

    module = importlib.import_module("src.modules.config.model_configs.nvarc_qwen3_4b")
    module = importlib.reload(module)

    assert module.MODEL_PATH == str(config_dir)


def test_nvarc_model_config_enables_notebook_dfs(monkeypatch):
    monkeypatch.setenv("NVARC_GENERATION_MODE", "nvarc_notebook_dfs")
    monkeypatch.setenv("NVARC_NOTEBOOK_DFS_MIN_PROB", "0.2")
    monkeypatch.setenv("NVARC_EVAL_BATCH_SIZE", "16")

    module = importlib.import_module("src.modules.config.model_configs.nvarc_qwen3_4b")
    module = importlib.reload(module)

    inference_cfg = module.MODEL_CONFIG["inference"]
    assert inference_cfg["generation_mode"] == "nvarc_notebook_dfs"
    assert inference_cfg["dfs_min_prob"] == 0.2
    assert inference_cfg["eval_batch_size"] == 16


def test_nvarc_model_config_matches_notebook_training_defaults(monkeypatch):
    monkeypatch.setenv("NVARC_LEARNING_RATE", "2e-5")
    monkeypatch.setenv("NVARC_WEIGHT_DECAY", "0.0")
    monkeypatch.setenv("NVARC_OPTIM", "adamw_torch")
    monkeypatch.setenv("NVARC_LR_SCHEDULER_TYPE", "cosine")
    monkeypatch.setenv("NVARC_LORA_R", "64")
    monkeypatch.setenv("NVARC_LORA_ALPHA", "64")
    monkeypatch.setenv("NVARC_LORA_DROPOUT", "0.0")

    module = importlib.import_module("src.modules.config.model_configs.nvarc_qwen3_4b")
    module = importlib.reload(module)

    training_cfg = module.MODEL_CONFIG["training"]
    assert training_cfg["learning_rate"] == 2e-5
    assert training_cfg["weight_decay"] == 0.0
    assert training_cfg["optimizer"] == "adamw"
    assert training_cfg["lr_scheduler_type"] == "cosine"
    assert training_cfg["label_smoothing"] == 0.0
    assert training_cfg["loss_variant"] == "standard"
    assert training_cfg["lora"]["r"] == 64
    assert training_cfg["lora"]["alpha"] == 64.0
    assert training_cfg["lora"]["dropout"] == 0.0


def test_nvarc_model_config_enables_unsloth_backend(monkeypatch):
    monkeypatch.setenv("NVARC_FAST_BACKEND", "unsloth")
    monkeypatch.setenv("NVARC_UNSLOTH_USE_RSLORA", "true")
    monkeypatch.setenv("NVARC_UNSLOTH_TEMP", "/tmp/unsloth_offload")

    module = importlib.import_module("src.modules.config.model_configs.nvarc_qwen3_4b")
    module = importlib.reload(module)

    general_cfg = module.MODEL_CONFIG["general"]
    assert general_cfg["fast_backend"] == "unsloth"
    assert general_cfg["unsloth"]["use_rslora"] is True
    assert general_cfg["unsloth"]["temporary_location"] == "/tmp/unsloth_offload"


def test_prepare_prompt_task_trims_nvarc_examples_to_fit():
    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return list(range(len(text)))

    base_example = {"input": [[1, 2]], "output": [[3, 4]]}
    task = {
        "train": [base_example, base_example, base_example, base_example],
        "test": [{"input": [[5, 6]]}],
    }

    one_example_prompt = makeprompt({"train": [base_example], "test": task["test"]}, style="nvarc_chat")
    max_input_tokens = len(one_example_prompt)

    trimmed_task, raw_prompt, formatted_prompt, prompt_tokens, trimmed_examples = _prepare_prompt_task(
        task,
        prompt_style="nvarc_chat",
        format_prompt=lambda text: text,
        max_input_tokens=max_input_tokens,
        tokenizer=FakeTokenizer(),
    )

    assert trimmed_examples == 3
    assert len(trimmed_task["train"]) == 1
    assert raw_prompt == formatted_prompt
    assert prompt_tokens <= max_input_tokens


def test_build_nvarc_notebook_scoring_tasks_matches_notebook_count():
    task = {
        "train": [
            {"input": [[1, 2]], "output": [[3, 4]]},
            {"input": [[5, 6]], "output": [[7, 8]]},
        ],
        "test": [{"input": [[9, 0]]}],
    }

    scoring_tasks = _build_nvarc_notebook_scoring_tasks(task, [[1, 1], [2, 2]], seed=123)

    assert len(scoring_tasks) == 8
    assert all("train" in scored and "test" in scored for scored in scoring_tasks)
    assert all(len(scored["test"]) == 1 for scored in scoring_tasks)
    assert all("output" in scored["test"][0] for scored in scoring_tasks)


def test_assemble_predictions_nvarc_notebook_orders_by_kgmon_score():
    registry = [
        {
            "base_key": "task_1",
            "out_index": 0,
            "prompt": "ignored",
            "decoder": {},
            "nvarc_candidates": [
                {
                    "solution": [[1, 1], [1, 1]],
                    "beam_score": 0.2,
                    "score_aug": [0.5, 0.4],
                },
                {
                    "solution": [[2, 2], [2, 2]],
                    "beam_score": 0.1,
                    "score_aug": [1.8, 1.6],
                },
                {
                    "solution": [[1, 1], [1, 1]],
                    "beam_score": 0.3,
                    "score_aug": [0.6, 0.4],
                },
            ],
        }
    ]

    assembled = _assemble_predictions_nvarc_notebook(
        registry,
        {},
        {
            "nvarc_notebook_num_guesses": 2,
            "nvarc_notebook_selection_algorithm": "score_kgmon",
        },
    )

    assert "task_1" in assembled
    texts = assembled["task_1"][0]["texts"]
    assert texts[0] == "11\n11"
    assert texts[1] == "22\n22"
