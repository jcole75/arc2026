from __future__ import annotations

import bz2
import importlib
import json
import pickle
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

try:
    from src.modules.dataset_generator import _prepare_prompt_task
    from src.modules.grid_utils import makeprompt, output_prefix, output_to_grid
    from src.modules.inference_worker import (
        _ModelLoader,
        _assemble_predictions_nvarc_notebook,
        _build_nvarc_notebook_scoring_tasks,
    )
    from src.modules.nvarc_notebook_runner import (
        _Seq2SeqNotebookFormatter,
        _build_causal_notebook_loss_trainer_class,
        _build_causal_notebook_batches,
        _build_seq2seq_batches,
        _build_training_deadline_callback,
        _prepare_causal_notebook_score_payload,
        _validate_cuda_runtime_arch,
        _resolve_vllm_runtime_settings,
        _score_causal_notebook_candidates_batched,
        _train_seq2seq_for_puzzle,
        run_nvarc_notebook_subset,
    )
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.modules.dataset_generator import _prepare_prompt_task
    from src.modules.grid_utils import makeprompt, output_prefix, output_to_grid
    from src.modules.inference_worker import (  # type: ignore
        _ModelLoader,
        _assemble_predictions_nvarc_notebook,
        _build_nvarc_notebook_scoring_tasks,
    )
    from src.modules.nvarc_notebook_runner import (  # type: ignore
        _Seq2SeqNotebookFormatter,
        _build_causal_notebook_loss_trainer_class,
        _build_causal_notebook_batches,
        _build_seq2seq_batches,
        _build_training_deadline_callback,
        _prepare_causal_notebook_score_payload,
        _validate_cuda_runtime_arch,
        _resolve_vllm_runtime_settings,
        _score_causal_notebook_candidates_batched,
        _train_seq2seq_for_puzzle,
        run_nvarc_notebook_subset,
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


def test_cuda_arch_validation_allows_l4_sparse_torch_arch_list(monkeypatch, capsys):
    monkeypatch.delenv("NVARC_STRICT_CUDA_ARCH_CHECK", raising=False)

    _validate_cuda_runtime_arch(
        "NVIDIA L4",
        (8, 9),
        {"sm_100", "sm_120", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"},
    )

    assert "does not include exact sm_89" in capsys.readouterr().out


def test_cuda_arch_validation_rejects_older_than_runtime(monkeypatch):
    monkeypatch.delenv("NVARC_STRICT_CUDA_ARCH_CHECK", raising=False)

    with pytest.raises(RuntimeError, match="does not support Tesla P100"):
        _validate_cuda_runtime_arch("Tesla P100", (6, 0), {"sm_70", "sm_75"})


def test_cuda_arch_validation_strict_mode_requires_exact_match(monkeypatch):
    monkeypatch.setenv("NVARC_STRICT_CUDA_ARCH_CHECK", "1")

    with pytest.raises(RuntimeError, match="does not list exact support"):
        _validate_cuda_runtime_arch("NVIDIA L4", (8, 9), {"sm_80", "sm_86", "sm_90"})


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


def test_external_nvarc_cut_to_len_left_truncates_without_dropping_support(monkeypatch):
    external_dir = Path(__file__).resolve().parents[2] / "external" / "nvarc_notebook"
    monkeypatch.syspath_prepend(str(external_dir))
    sys.modules.pop("arc_loader", None)
    arc_loader = importlib.import_module("arc_loader")

    class FakeTokenizer:
        def encode(self, text):
            return [ord(ch) for ch in str(text)]

        def decode(self, token_ids, **kwargs):
            return "".join(chr(int(token_id)) for token_id in token_ids)

    formatter = arc_loader.QwenFormatter(FakeTokenizer())
    task = {
        "train": [{"input": [[1, 2]], "output": [[3, 4]]}],
        "test": [{"input": [[5, 6]]}],
    }
    dataset = arc_loader.ArcDataset(queries={"task": task}, keys=["task"])
    full_prompt = dataset.get("task", formatter)["input"]

    trimmed = dataset.cut_to_len(
        formatter=formatter,
        name="input",
        max_len=37,
        left_truncation=True,
    )

    assert trimmed.keys == ["task"]
    assert trimmed.queries["task"]["train"] == task["train"]
    assert trimmed.get("task", formatter)["input"] == full_prompt[-37:]
    assert len(formatter.tokenizer.encode(trimmed.get("task", formatter)["input"])) == 37


def test_external_nvarc_cut_to_len_env_left_truncates_ttt_text(monkeypatch):
    external_dir = Path(__file__).resolve().parents[2] / "external" / "nvarc_notebook"
    monkeypatch.syspath_prepend(str(external_dir))
    sys.modules.pop("arc_loader", None)
    arc_loader = importlib.import_module("arc_loader")

    class FakeTokenizer:
        def encode(self, text):
            return [ord(ch) for ch in str(text)]

        def decode(self, token_ids, **kwargs):
            return "".join(chr(int(token_id)) for token_id in token_ids)

    monkeypatch.setenv("NVARC_LEFT_TRUNCATION", "true")
    formatter = arc_loader.QwenFormatter(FakeTokenizer())
    task = {
        "train": [{"input": [[1, 2]], "output": [[3, 4]]}],
        "test": [{"input": [[5, 6]]}],
    }
    replies = {"task": [[[7, 8]]]}
    dataset = arc_loader.ArcDataset(queries={"task": task}, replies=replies, keys=["task"])
    reply = dataset.get("task", formatter)["reply"]
    max_len = len(formatter.tokenizer.encode(reply)) + 25

    trimmed = dataset.cut_to_len(formatter=formatter, name="text", max_len=max_len)
    sample = trimmed.get("task", formatter)

    assert trimmed.keys == ["task"]
    assert trimmed.queries["task"]["train"] == task["train"]
    assert sample["text"].endswith(reply)
    assert len(formatter.tokenizer.encode(sample["text"])) <= max_len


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


def test_nvarc_model_config_defaults_to_notebook_runner(monkeypatch):
    import src.modules.config.env as env_mod
    monkeypatch.delenv("NVARC_USE_NOTEBOOK_RUNNER", raising=False)
    monkeypatch.delitem(env_mod._ENV, "NVARC_USE_NOTEBOOK_RUNNER", raising=False)

    module = importlib.import_module("src.modules.config.model_configs.nvarc_qwen3_4b")
    module = importlib.reload(module)

    general_cfg = module.MODEL_CONFIG["general"]
    assert general_cfg["use_notebook_runner"] is True


def test_resolve_notebook_runner_settings():
    from src.modules.pipeline_orchestrator import ModelContext, _resolve_notebook_runner_settings

    settings = {"general": {"use_notebook_runner": True}}

    def _getter(name, section=None, default=None):
        block = settings.get(section or "general", {})
        return block.get(name, default) if isinstance(block, dict) else default

    mc = ModelContext(
        model_idx=0,
        model_path="/tmp/model",
        model_basename="qwen",
        settings=settings,
        get=_getter,
        is_causal=True,
        is_coda=False,
        ttt_enabled=True,
        airv_enabled=True,
        self_ensemble_runs=1,
        task_group_size=None,
        group_itemized_test_items=False,
        model_averaging=False,
        ensemble={},
        scaling_enabled_for_model=False,
        prompt_general_prefix="",
        prompt_refine_prefix="",
        prompt_format="legacy",
        power_sampling_cfg=None,
    )

    use, configured = _resolve_notebook_runner_settings(mc)
    assert use is True
    assert configured == "nvarc"

    settings["general"]["notebook_runner"] = "architects_2025"
    use, configured = _resolve_notebook_runner_settings(mc)
    assert use is True
    assert configured == "architects_2025"


def test_nvarc_model_config_defaults_match_best_single_task_sweep(monkeypatch):
    import src.modules.config.env as env_mod

    for name in (
        "NVARC_ENABLE_EMBED_LORA",
        "NVARC_TASK_GROUP_SIZE",
        "NVARC_LEARNING_RATE",
        "NVARC_LORA_R",
        "NVARC_LORA_ALPHA",
        "NVARC_USE_GRADIENT_CHECKPOINTING",
        "NVARC_USE_BF16",
    ):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delitem(env_mod._ENV, name, raising=False)

    module = importlib.import_module("src.modules.config.model_configs.nvarc_qwen3_4b")
    module = importlib.reload(module)

    general_cfg = module.MODEL_CONFIG["general"]
    training_cfg = module.MODEL_CONFIG["training"]
    assert general_cfg["enable_embed_lora"] is False
    assert training_cfg["task_group_size"] == 0
    assert training_cfg["learning_rate"] == 5e-6
    assert training_cfg["gradient_checkpointing"] is False
    assert training_cfg["use_bf16"] is False
    assert training_cfg["lora"]["r"] == 64
    assert training_cfg["lora"]["alpha"] == 128.0


def test_nvarc_model_config_defaults_to_vllm_global_inference_and_unsloth_reload(monkeypatch):
    import src.modules.config.env as env_mod

    monkeypatch.delenv("NVARC_DISABLE_UNSLOTH_INFERENCE_IMPORT", raising=False)
    monkeypatch.delenv("NVARC_GLOBAL_INFERENCE_BACKEND", raising=False)
    monkeypatch.delitem(env_mod._ENV, "NVARC_DISABLE_UNSLOTH_INFERENCE_IMPORT", raising=False)
    monkeypatch.delitem(env_mod._ENV, "NVARC_GLOBAL_INFERENCE_BACKEND", raising=False)

    module = importlib.import_module("src.modules.config.model_configs.nvarc_qwen3_4b")
    module = importlib.reload(module)

    inference_cfg = module.MODEL_CONFIG["inference"]
    assert inference_cfg["disable_unsloth_import"] is False
    assert inference_cfg["nvarc_notebook_global_inference_backend"] == "vllm"


def test_build_inference_settings_passes_disable_unsloth_import(monkeypatch):
    monkeypatch.setitem(sys.modules, "joblib", SimpleNamespace())

    from src.modules.pipeline_orchestrator import build_inference_settings

    settings = build_inference_settings(
        {
            "general": {"prompt_format": "nvarc_chat"},
            "inference": {"disable_unsloth_import": True},
        },
        "/tmp/qwen-model",
        airv_enabled=True,
    )

    assert settings["disable_unsloth_import"] is True
    assert settings["general_settings_override"]["fast_backend"] == "transformers"


def test_build_inference_settings_can_disable_4bit_for_inference(monkeypatch):
    monkeypatch.setitem(sys.modules, "joblib", SimpleNamespace())

    from src.modules.pipeline_orchestrator import build_inference_settings

    settings = build_inference_settings(
        {
            "general": {
                "prompt_format": "nvarc_chat",
                "bitsandbytes": {"enabled": True, "load_in_4bit": True},
            },
            "inference": {
                "inference_load_in_4bit": False,
                "inference_torch_dtype": "bfloat16",
            },
        },
        "/tmp/qwen-model",
        airv_enabled=True,
    )

    bnb_cfg = settings["general_settings_override"]["bitsandbytes"]
    assert bnb_cfg["enabled"] is False
    assert bnb_cfg["load_in_4bit"] is False
    assert settings["general_settings_override"]["torch_dtype"] == "bfloat16"


def test_prepare_causal_notebook_score_payload_honors_aug_limit():
    class FakeAugDataset:
        def __init__(self, rows):
            self._rows = list(rows)

        def augment(self, **kwargs):
            return self

        def cut_to_len(self, **kwargs):
            return self

        def as_list(self, formatter):
            return list(self._rows)

    class FakeArcLoader:
        @staticmethod
        def ArcDataset(**kwargs):
            return FakeAugDataset(
                [
                    {"input": "q1", "reply": "a1"},
                    {"input": "q2", "reply": "a2"},
                    {"input": "q3", "reply": "a3"},
                    {"input": "q4", "reply": "a4"},
                ]
            )

    queries, answers = _prepare_causal_notebook_score_payload(
        arc_loader=FakeArcLoader,
        formatter=object(),
        base_key="task_1_0",
        base_task={"train": [], "test": []},
        solution_grid=[[1]],
        max_input_length=128,
        aug_limit=2,
    )

    assert queries == ["q1", "q2"]
    assert answers == ["a1", "a2"]


def test_score_causal_notebook_candidates_batched_honors_aug_limit_and_batch_size():
    class FakeAugDataset:
        def __init__(self, rows):
            self._rows = list(rows)

        def augment(self, **kwargs):
            return self

        def cut_to_len(self, **kwargs):
            return self

        def as_list(self, formatter):
            return list(self._rows)

    class FakeArcLoader:
        @staticmethod
        def ArcDataset(**kwargs):
            return FakeAugDataset(
                [
                    {"input": "q1", "reply": "a1"},
                    {"input": "q2", "reply": "a2"},
                    {"input": "q3", "reply": "a3"},
                    {"input": "q4", "reply": "a4"},
                ]
            )

    batch_calls: list[list[str]] = []

    class FakeArcSolver:
        @staticmethod
        def calc_scores(queries, answers, tokenizer, model):
            batch_calls.append(list(queries))
            return [float(idx) for idx, _ in enumerate(queries, start=1)]

    scored = _score_causal_notebook_candidates_batched(
        arc_loader=FakeArcLoader,
        arc_solver=FakeArcSolver,
        formatter=object(),
        tokenizer=object(),
        model=object(),
        requests=[
            {
                "grid_key": ("task_1_0", ((1,),)),
                "base_key": "task_1_0",
                "base_task": {"train": [], "test": []},
                "solution_grid": [[1]],
            },
            {
                "grid_key": ("task_2_0", ((2,),)),
                "base_key": "task_2_0",
                "base_task": {"train": [], "test": []},
                "solution_grid": [[2]],
            },
        ],
        max_input_length=128,
        aug_limit=3,
        score_batch_size=2,
    )

    assert batch_calls == [["q1", "q2"], ["q3", "q1"], ["q2", "q3"]]
    assert scored[("task_1_0", ((1,),))] == [1.0, 2.0, 1.0]
    assert scored[("task_2_0", ((2,),))] == [2.0, 1.0, 2.0]


def test_seq2seq_model_config_can_enable_unsloth_backend(monkeypatch):
    monkeypatch.setenv("ARC_FAST_BACKEND", "unsloth")
    monkeypatch.setenv("ARC_UNSLOTH_USE_RSLORA", "false")
    monkeypatch.setenv("ARC_UNSLOTH_TEMP", "/tmp/arc_unsloth")
    monkeypatch.setenv("ARC_UNSLOTH_LOCAL_FILES_ONLY", "true")

    module = importlib.import_module("src.modules.config.model_configs.codet5_small")
    module = importlib.reload(module)

    general_cfg = module.MODEL_CONFIG["general"]
    assert general_cfg["fast_backend"] == "unsloth"
    assert general_cfg["unsloth"]["use_rslora"] is False
    assert general_cfg["unsloth"]["temporary_location"] == "/tmp/arc_unsloth"
    assert general_cfg["unsloth"]["local_files_only"] is True


def test_seq2seq_model_config_can_enable_notebook_runner(monkeypatch):
    monkeypatch.setenv("CODET5_USE_NOTEBOOK_RUNNER", "true")

    module = importlib.import_module("src.modules.config.model_configs.codet5_small")
    module = importlib.reload(module)

    general_cfg = module.MODEL_CONFIG["general"]
    assert general_cfg["use_notebook_runner"] is True


def test_notebook_training_deadline_callback_requests_stop():
    callback = _build_training_deadline_callback(0.0, label="[test]")
    state = SimpleNamespace(global_step=7)
    control = SimpleNamespace(should_training_stop=False, should_epoch_stop=False)
    updated = callback.on_step_end(None, state, control)
    assert updated.should_training_stop is True
    assert updated.should_epoch_stop is True


def test_seq2seq_training_respects_deadline(monkeypatch):
    class FakeModel:
        def __init__(self):
            self.config = SimpleNamespace(use_cache=True)
            self._param = torch.nn.Parameter(torch.zeros(1, requires_grad=True))

        def parameters(self):
            return [self._param]

        def train(self):
            return self

        def eval(self):
            return self

        def gradient_checkpointing_enable(self):
            return None

    rows = [{"prompt": "x", "correct_answer": "y"}]
    tokenizer = SimpleNamespace()

    with pytest.raises(TimeoutError):
        _train_seq2seq_for_puzzle(
            model=FakeModel(),
            tokenizer=tokenizer,
            device=SimpleNamespace(type="cpu"),
            rows=rows,
            training_settings={"train_batch_size": 1, "gradient_accumulation_steps": 1},
            max_input_length=8,
            max_target_length=8,
            use_mixed_precision=False,
            end_time=0.0,
        )


def test_seq2seq_training_honors_configured_focal_loss(monkeypatch):
    import src.modules.nvarc_notebook_runner as runner

    captured: dict[str, object] = {}

    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 9

        def __call__(
            self,
            texts=None,
            *,
            text_target=None,
            return_tensors=None,
            padding=None,
            truncation=None,
            max_length=None,
        ):
            items = list(text_target if text_target is not None else texts or [])
            width = max(1, min(int(max_length or 4), 4))
            tokens = [[1] * width for _ in items]
            if width >= 2:
                tokens = [[1, 2] + [0] * (width - 2) for _ in items]
            attention = [[1 if token != 0 else 0 for token in row] for row in tokens]
            return {
                "input_ids": torch.tensor(tokens, dtype=torch.long),
                "attention_mask": torch.tensor(attention, dtype=torch.long),
            }

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(use_cache=True)
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def gradient_checkpointing_enable(self):
            return None

        def prepare_decoder_input_ids_from_labels(self, labels):
            return torch.where(labels.eq(-100), torch.zeros_like(labels), labels.clamp(min=0))

        def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, labels=None):
            target_len = decoder_input_ids.size(1) if decoder_input_ids is not None else labels.size(1)
            logits = self.weight * torch.ones(
                input_ids.size(0),
                target_len,
                6,
                device=input_ids.device,
            )
            return SimpleNamespace(logits=logits, loss=logits.sum() * 0.0)

    def fake_compute_seq2seq_loss(logits, labels, **kwargs):
        captured["kwargs"] = dict(kwargs)
        return logits.sum() * 0.0 + 0.75

    monkeypatch.setattr(runner, "compute_seq2seq_loss", fake_compute_seq2seq_loss)

    metrics = _train_seq2seq_for_puzzle(
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        device=torch.device("cpu"),
        rows=[{"prompt": "abc", "correct_answer": "xy"}],
        training_settings={
            "train_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "learning_rate": 5e-5,
            "loss_variant": "focal",
            "label_smoothing": 0.0,
            "focal_gamma": 1.0,
            "focal_alpha": 0.2,
            "focal_gamma_scaling_enabled": True,
            "focal_gamma_start": 1.0,
            "focal_gamma_end": 10.0,
            "focal_dice_weight": 0.0,
            "eos_weight": 1.2,
            "position_weight_scheme": "exp",
            "position_weight_max": 1.0,
        },
        max_input_length=8,
        max_target_length=8,
        use_mixed_precision=False,
        end_time=None,
    )

    assert metrics["train_rows"] == 1
    assert metrics["train_steps"] == 1
    assert metrics["loss_mean"] == pytest.approx(0.75)
    assert captured["kwargs"]["loss_variant"] == "focal"
    assert captured["kwargs"]["label_smoothing"] == 0.0
    assert captured["kwargs"]["focal_gamma"] == 1.0
    assert captured["kwargs"]["focal_alpha"] == 0.2
    assert captured["kwargs"]["focal_gamma_scaling_enabled"] is True
    assert captured["kwargs"]["focal_gamma_start"] == 1.0
    assert captured["kwargs"]["focal_gamma_end"] == 10.0
    assert captured["kwargs"]["focal_dice_weight"] == 0.0
    assert captured["kwargs"]["poly_epsilon"] == 0.0
    assert captured["kwargs"]["poly_degree"] == 1
    assert captured["kwargs"]["eos_weight"] == 1.2
    assert captured["kwargs"]["position_weight_scheme"] == "exp"
    assert captured["kwargs"]["position_weight_max"] == 1.0
    assert captured["kwargs"]["proc_or_tok"].eos_token_id == 9
    assert captured["kwargs"]["initial_lr"] == pytest.approx(5e-5)
    assert captured["kwargs"]["current_lr"] == pytest.approx(5e-5)


def test_causal_notebook_loss_trainer_honors_focal_settings(monkeypatch):
    import src.modules.nvarc_notebook_runner as runner

    captured: dict[str, object] = {}

    class FakeBaseTrainer:
        def __init__(self, *args, **kwargs):
            self.args = kwargs.get("args", SimpleNamespace(learning_rate=2e-5))
            self.accelerator = SimpleNamespace(num_processes=1)
            self.optimizer = None

    def fake_token_focal_loss(logits, labels, gamma=2.0, alpha=0.25):
        captured["gamma"] = gamma
        captured["alpha"] = alpha
        return torch.ones_like(labels, dtype=torch.float32)

    def fake_token_ce_loss(*args, **kwargs):
        raise AssertionError("Standard CE should not be used for focal notebook training.")

    def fake_token_loss_weights(labels, proc_or_tok=None, eos_weight=1.0, pos_scheme="none", pos_max=1.0):
        captured["eos_weight"] = eos_weight
        captured["pos_scheme"] = pos_scheme
        captured["pos_max"] = pos_max
        captured["eos_token_id"] = getattr(proc_or_tok, "eos_token_id", None)
        return torch.ones_like(labels, dtype=torch.float32)

    monkeypatch.setattr(runner, "token_focal_loss", fake_token_focal_loss)
    monkeypatch.setattr(runner, "token_ce_loss", fake_token_ce_loss)
    monkeypatch.setattr(runner, "token_loss_weights", fake_token_loss_weights)

    trainer_cls = _build_causal_notebook_loss_trainer_class(
        FakeBaseTrainer,
        training_settings={
            "loss_variant": "focal",
            "focal_gamma": 1.5,
            "focal_alpha": 0.35,
            "focal_gamma_scaling_enabled": False,
            "eos_weight": 1.2,
            "position_weight_scheme": "exp",
            "position_weight_max": 1.0,
        },
        tokenizer=SimpleNamespace(eos_token_id=15),
    )
    trainer = trainer_cls(args=SimpleNamespace(learning_rate=2e-5))

    class FakeModel:
        def __call__(self, input_ids=None, attention_mask=None):
            return SimpleNamespace(logits=torch.zeros((1, 4, 6), dtype=torch.float32))

    loss = trainer.compute_loss(
        FakeModel(),
        {
            "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1, 1]], dtype=torch.long),
            "labels": torch.tensor([[-100, 1, 2, 3]], dtype=torch.long),
        },
    )

    assert float(loss.item()) == pytest.approx(1.0)
    assert captured["gamma"] == pytest.approx(1.5)
    assert captured["alpha"] == pytest.approx(0.35)
    assert captured["eos_weight"] == pytest.approx(1.2)
    assert captured["pos_scheme"] == "exp"
    assert captured["pos_max"] == pytest.approx(1.0)
    assert captured["eos_token_id"] == 15


def test_seq2seq_model_config_defaults_trm_off(monkeypatch):
    monkeypatch.delenv("ARC_CODET5_TRM_ENABLED", raising=False)
    monkeypatch.delenv("ARC_CODET5_REFINE_MODE", raising=False)

    module = importlib.import_module("src.modules.config.model_configs.codet5_small")
    module = importlib.reload(module)

    training_cfg = module.MODEL_CONFIG["training"]
    inference_cfg = module.MODEL_CONFIG["inference"]
    assert training_cfg["trm"]["enabled"] is False
    assert inference_cfg["trm"]["enabled"] is False
    assert inference_cfg["refine_mode"] == "none"


def test_seq2seq_model_config_can_enable_trm(monkeypatch):
    monkeypatch.setenv("ARC_CODET5_TRM_ENABLED", "true")
    monkeypatch.setenv("ARC_CODET5_REFINE_MODE", "both")

    module = importlib.import_module("src.modules.config.model_configs.codet5_small")
    module = importlib.reload(module)

    training_cfg = module.MODEL_CONFIG["training"]
    inference_cfg = module.MODEL_CONFIG["inference"]
    assert training_cfg["trm"]["enabled"] is True
    assert inference_cfg["trm"]["enabled"] is True
    assert inference_cfg["refine_mode"] == "both"


def test_codet5_nvarc_global_focal_grid_search_expands_standard_and_focal(monkeypatch):
    module = importlib.import_module("scripts.codet5_nvarc_global_focal_grid_search")

    fake_model_settings = {
        "/tmp/model": {
            "general": {},
            "training": {
                "loss_variant": "focal",
                "focal_gamma": 1.0,
                "focal_alpha": 0.2,
                "focal_gamma_scaling_enabled": True,
                "focal_gamma_start": 1.0,
                "focal_gamma_end": 10.0,
                "focal_dice_weight": 0.0,
            },
            "inference": {},
        }
    }
    monkeypatch.setattr(module.CFG, "MODEL_SETTINGS", fake_model_settings, raising=False)

    module.setup_grid(train_augs=8, eval_augs=2)
    combos = module.CFG.expand_model_configurations(module.CFG.MODEL_SETTINGS)

    assert module.CFG.MODEL_SETTINGS["/tmp/model"]["general"]["use_notebook_runner"] is True
    assert module.CFG.MODEL_SETTINGS["/tmp/model"]["training"]["self_ensemble_count"] == 1
    assert module.CFG.MODEL_SETTINGS["/tmp/model"]["training"]["task_group_size"] is None
    assert module.CFG.MODEL_SETTINGS["/tmp/model"]["training"]["nvarc_use_notebook_aug_counts"] is True
    assert module.CFG.MODEL_SETTINGS["/tmp/model"]["inference"]["nvarc_use_notebook_aug_counts"] is True
    assert module.CFG.MODEL_SETTINGS["/tmp/model"]["ensembling"]["enable_self_ensemble"] is False
    assert len(combos) == 2

    params = [combo["parameters_used"] for combo in combos]
    assert {item["training.loss_variant"] for item in params} == {"standard", "focal"}
    standard = next(item for item in params if item["training.loss_variant"] == "standard")
    focal = next(item for item in params if item["training.loss_variant"] == "focal")
    assert standard["training.focal_gamma_scaling_enabled"] is False
    assert focal["training.focal_gamma_scaling_enabled"] is True
    assert focal["training.focal_gamma"] == 1.0
    assert focal["training.focal_alpha"] == 0.2
    assert focal["training.focal_gamma_start"] == 1.0
    assert focal["training.focal_gamma_end"] == 10.0


def test_nvarc_qwen_global_focal_grid_search_expands_standard_and_focal(monkeypatch):
    module = importlib.import_module("scripts.nvarc_qwen_global_focal_grid_search")

    fake_model_settings = {
        "/tmp/model": {
            "general": {"max_length": 4096},
            "training": {
                "loss_variant": "standard",
            },
            "inference": {
                "max_generation_length": 800,
            },
            "ensembling": {},
        }
    }
    monkeypatch.setattr(module.CFG, "MODEL_SETTINGS", fake_model_settings, raising=False)

    module.setup_grid(
        SimpleNamespace(
            train_augs=8,
            eval_augs=2,
            max_seq_length=4096,
            focal_gamma=2.0,
            focal_alpha=0.25,
            focal_gamma_scaling_enabled=False,
            focal_gamma_start=2.0,
            focal_gamma_end=2.0,
        )
    )
    combos = module.CFG.expand_model_configurations(module.CFG.MODEL_SETTINGS)

    assert module.CFG.MODEL_SETTINGS["/tmp/model"]["general"]["use_notebook_runner"] is True
    assert module.CFG.MODEL_SETTINGS["/tmp/model"]["training"]["self_ensemble_count"] == 1
    assert module.CFG.MODEL_SETTINGS["/tmp/model"]["training"]["task_group_size"] is None
    assert module.CFG.MODEL_SETTINGS["/tmp/model"]["inference"]["nvarc_notebook_global_inference_backend"] == "vllm"
    assert module.CFG.MODEL_SETTINGS["/tmp/model"]["ensembling"]["enable_self_ensemble"] is False
    assert len(combos) == 2

    params = [combo["parameters_used"] for combo in combos]
    assert {item["training.loss_variant"] for item in params} == {"standard", "focal"}
    focal = next(item for item in params if item["training.loss_variant"] == "focal")
    assert focal["training.focal_gamma"] == 2.0
    assert focal["training.focal_alpha"] == 0.25
    assert focal["training.focal_gamma_scaling_enabled"] is False


def test_nvarc_qwen_single_task_lr_lora_grid_search_sets_legacy_runner(monkeypatch):
    module = importlib.import_module("scripts.nvarc_qwen_single_task_lr_lora_grid_search")

    fake_model_settings = {
        "/tmp/model": {
            "general": {"max_length": 3072},
            "training": {
                "lora": {
                    "enabled": True,
                    "r": 64,
                    "alpha": 64.0,
                }
            },
            "inference": {
                "max_generation_length": 800,
            },
        }
    }
    monkeypatch.setattr(module.CFG, "MODEL_SETTINGS", fake_model_settings, raising=False)

    module.setup_grid(
        SimpleNamespace(
            train_augs=8,
            eval_augs=2,
            max_seq_length=4096,
            learning_rates="8e-6,2e-5,5e-5",
            lora_pairs="16:32,32:64,64:128",
        )
    )
    combos = module.CFG.expand_model_configurations(module.CFG.MODEL_SETTINGS)

    training_cfg = module.CFG.MODEL_SETTINGS["/tmp/model"]["training"]
    inference_cfg = module.CFG.MODEL_SETTINGS["/tmp/model"]["inference"]
    general_cfg = module.CFG.MODEL_SETTINGS["/tmp/model"]["general"]

    assert general_cfg["use_notebook_runner"] is True
    assert training_cfg["task_group_size"] == 1
    assert training_cfg["nvarc_use_notebook_aug_counts"] is True
    assert inference_cfg["nvarc_use_notebook_aug_counts"] is True
    assert training_cfg["lora"]["_grid_zip_groups"] == [["r", "alpha"]]
    assert len(combos) == 9

    params = [combo["parameters_used"] for combo in combos]
    assert {item["training.learning_rate"] for item in params} == {8e-6, 2e-5, 5e-5}
    assert {
        (item["training.lora.r"], item["training.lora.alpha"])
        for item in params
    } == {(16, 32.0), (32, 64.0), (64, 128.0)}


def test_nvarc_qwen_single_task_lr_lora_grid_search_detects_prior_combo(tmp_path):
    module = importlib.import_module("scripts.nvarc_qwen_single_task_lr_lora_grid_search")

    report_dir = tmp_path / "test_reports"
    report_dir.mkdir()
    (report_dir / "prior.json").write_text(
        json.dumps(
            {
                "combinations": [
                    {
                        "parameters_used": {
                            "training.learning_rate": 2e-5,
                            "training.lora.r": 32,
                            "training.lora.alpha": 64,
                        }
                    }
                ]
            }
        )
    )

    combos = [
        {
            "model_settings": {
                "/tmp/model": {
                    "training": {
                        "learning_rate": 2e-5,
                        "lora": {"r": 32, "alpha": 64.0},
                    }
                }
            },
            "parameters_used": {},
        },
        {
            "model_settings": {
                "/tmp/model": {
                    "training": {
                        "learning_rate": 5e-5,
                        "lora": {"r": 64, "alpha": 128.0},
                    }
                }
            },
            "parameters_used": {},
        },
    ]

    duplicates = module.find_duplicate_lr_lora_combos(combos, report_dir)

    assert duplicates == {("2e-05", 32, "64"): ["prior.json"]}


def test_nvarc_qwen_single_task_lr_lora_grid_search_defaults_to_hard_cluster_expansion(tmp_path):
    module = importlib.import_module("scripts.nvarc_qwen_single_task_lr_lora_grid_search")

    data_path = tmp_path / "arc-agi-1-5_challenges.json"
    data_path.write_text(
        json.dumps(
            {
                "task_18": {
                    "train": [{"input": [[1]], "output": [[1]]}],
                    "test": [{"input": [[1]]}, {"input": [[2]]}],
                },
                "task_31": {
                    "train": [{"input": [[3]], "output": [[3]]}],
                    "test": [{"input": [[3]]}],
                },
            }
        )
    )

    task_ids, source, selected_path = module.resolve_test_mode_task_ids(
        "",
        hard_task_ids="task_18,task_31",
        data_path=str(data_path),
    )

    assert source == "hard_cluster"
    assert selected_path == str(data_path)
    assert task_ids == ["task_18_0", "task_18_1", "task_31_0"]


def test_nvarc_qwen_single_task_followup_grid_search_includes_kaggle_profile(monkeypatch):
    module = importlib.import_module("scripts.nvarc_qwen_single_task_followup_grid_search")

    fake_model_settings = {
        "/tmp/model": {
            "general": {"max_length": 3072},
            "training": {
                "lora": {
                    "enabled": True,
                    "r": 64,
                    "alpha": 64.0,
                }
            },
            "inference": {
                "max_generation_length": 800,
            },
        }
    }
    monkeypatch.setattr(module.CFG, "MODEL_SETTINGS", fake_model_settings, raising=False)

    module.setup_grid(
        SimpleNamespace(
            train_augs=8,
            eval_augs=2,
            max_seq_length=4096,
            max_combinations=None,
        )
    )
    combos = module.CFG.expand_model_configurations(module.CFG.MODEL_SETTINGS)

    assert len(combos) == len(module.FOLLOWUP_PROFILES)
    params = [combo["parameters_used"] for combo in combos]
    assert any(
        item["training.learning_rate"] == 5e-5
        and item["training.lora.r"] == 256
        and item["training.lora.alpha"] == 32.0
        and item["general.enable_embed_lora"] is True
        and item["training.gradient_checkpointing"] is True
        and item["training.use_bf16"] is True
        for item in params
    )


def test_nvarc_qwen_single_task_followup_grid_search_uses_notebook_faithful_max_seq_length_default():
    module = importlib.import_module("scripts.nvarc_qwen_single_task_followup_grid_search")

    parser = module._build_parser()
    args = parser.parse_args([])

    assert args.max_seq_length == 3072


def test_nvarc_qwen_single_task_followup_grid_search_detects_prior_profile(tmp_path):
    module = importlib.import_module("scripts.nvarc_qwen_single_task_followup_grid_search")

    report_dir = tmp_path / "test_reports"
    report_dir.mkdir()
    (report_dir / "prior.json").write_text(
        json.dumps(
            {
                "combinations": [
                    {
                        "parameters_used": {
                            "training.learning_rate": 5e-5,
                            "training.lora.r": 256,
                            "training.lora.alpha": 32.0,
                            "general.enable_embed_lora": True,
                            "training.gradient_checkpointing": True,
                            "training.use_bf16": True,
                        }
                    }
                ]
            }
        )
    )

    combos = [
        {
            "parameters_used": {
                "training.learning_rate": 5e-5,
                "training.lora.r": 256,
                "training.lora.alpha": 32.0,
                "general.enable_embed_lora": True,
                "training.gradient_checkpointing": True,
                "training.use_bf16": True,
            }
        }
    ]

    duplicates = module.find_duplicate_profiles(combos, report_dir)

    assert duplicates == {("5e-05", 256, "32", True, True, True): ["prior.json"]}


def test_nvarc_qwen_single_task_followup_grid_search_recovers_completed_profiles_from_truncated_json(tmp_path):
    module = importlib.import_module("scripts.nvarc_qwen_single_task_followup_grid_search")

    report_path = tmp_path / "partial.json"
    report_path.write_text(
        "{"
        '"combinations": ['
        '{"status": "success", "parameters_used": {"training.learning_rate": 5e-5, "training.lora.r": 256, '
        '"training.lora.alpha": 32.0, "general.enable_embed_lora": true, '
        '"training.gradient_checkpointing": true, "training.use_bf16": true}},'
        '{"status": "success", "parameters_used": {"training.learning_rate": 1e-5'
    )

    completed = module.find_completed_profiles_in_artifacts([report_path])

    assert completed == {("5e-05", 256, "32", True, True, True): ["partial.json"]}


def test_nvarc_qwen_single_task_followup_grid_search_resume_html_skips_completed_profile(tmp_path):
    module = importlib.import_module("scripts.nvarc_qwen_single_task_followup_grid_search")

    report_path = tmp_path / "partial.html"
    report_path.write_text(
        """
        <html><body><table><tbody>
        <tr class='status-success'>
          <td>6</td>
          <td></td>
          <td>1.0s</td>
          <td>success</td>
          <td>
            <div class='parameters-cell'>
              <div class='param-item'><strong>general.enable_embed_lora</strong>=<code>True</code></div>
              <div class='param-item'><strong>training.learning_rate</strong>=<code>5e-05</code></div>
              <div class='param-item'><strong>training.gradient_checkpointing</strong>=<code>True</code></div>
              <div class='param-item'><strong>training.use_bf16</strong>=<code>True</code></div>
              <div class='param-item'><strong>lora.r</strong>=<code>256</code></div>
              <div class='param-item'><strong>lora.alpha</strong>=<code>32.0</code></div>
            </div>
          </td>
          <td><code></code></td>
        </tr>
        </tbody></table></body></html>
        """
    )

    profiles, completed, resume_artifacts = module._select_profiles(
        SimpleNamespace(
            max_combinations=None,
            resume_report=[str(report_path)],
        )
    )

    assert len(resume_artifacts) == 1
    assert completed == {("5e-05", 256, "32", True, True, True): ["partial.html"]}
    assert all(profile["name"] != "kaggle_r256_gc_lr5e-5" for profile in profiles)
    assert len(profiles) == len(module.FOLLOWUP_PROFILES) - 1


def test_nvarc_qwen_single_task_followup_grid_search_resolve_report_artifact_paths_supports_comma_lists(tmp_path):
    module = importlib.import_module("scripts.nvarc_qwen_single_task_followup_grid_search")

    first = tmp_path / "first.json"
    second = tmp_path / "second.html"
    first.write_text("{}")
    second.write_text("<html></html>")

    resolved = module._resolve_report_artifact_paths([f"{first},{second}"])

    assert resolved == [first.resolve(), second.resolve()]



def test_nvarc_qwen_single_task_inference_grid_search_pins_best_training_defaults(monkeypatch):
    module = importlib.import_module("scripts.nvarc_qwen_single_task_inference_grid_search")

    fake_model_settings = {
        "/tmp/model": {
            "general": {"max_length": 3072},
            "training": {
                "lora": {
                    "enabled": True,
                    "r": 32,
                    "alpha": 64.0,
                }
            },
            "inference": {
                "max_generation_length": 800,
            },
        }
    }
    monkeypatch.setattr(module.CFG, "MODEL_SETTINGS", fake_model_settings, raising=False)

    module.setup_grid(
        SimpleNamespace(
            train_augs=8,
            eval_augs=2,
            max_seq_length=4096,
            max_combinations=None,
        )
    )
    combos = module.CFG.expand_model_configurations(module.CFG.MODEL_SETTINGS)

    general_cfg = module.CFG.MODEL_SETTINGS["/tmp/model"]["general"]
    training_cfg = module.CFG.MODEL_SETTINGS["/tmp/model"]["training"]
    inference_cfg = module.CFG.MODEL_SETTINGS["/tmp/model"]["inference"]

    assert general_cfg["use_notebook_runner"] is True
    assert general_cfg["enable_embed_lora"] is False
    assert training_cfg["task_group_size"] == 1
    assert training_cfg["learning_rate"] == 5e-6
    assert training_cfg["gradient_checkpointing"] is True
    assert training_cfg["use_bf16"] is False
    assert training_cfg["lora"]["r"] == 64
    assert training_cfg["lora"]["alpha"] == 128.0
    assert inference_cfg["dfs_min_prob"] == [0.2, 0.15, 0.25, 0.2, 0.15, 0.15, 0.2, 0.15, 0.2, 0.15]
    assert len(combos) == len(module.INFERENCE_PROFILES)

    params = [combo["parameters_used"] for combo in combos]
    assert {item["inference.dfs_min_prob"] for item in params} == {0.15, 0.2, 0.25}
    assert {item["inference.nvarc_notebook_num_guesses"] for item in params} == {2, 3, 4}
    assert {item["inference.nvarc_notebook_selection_algorithm"] for item in params} == {
        "score_kgmon",
        "score_full_probmul_3",
        "score_beam_only_probmul_3",
    }


def test_nvarc_qwen_single_task_inference_grid_search_detects_prior_profile(tmp_path):
    module = importlib.import_module("scripts.nvarc_qwen_single_task_inference_grid_search")

    report_dir = tmp_path / "test_reports"
    report_dir.mkdir()
    (report_dir / "prior.json").write_text(
        json.dumps(
            {
                "combinations": [
                    {
                        "parameters_used": {
                            "inference.dfs_min_prob": 0.15,
                            "inference.nvarc_notebook_num_guesses": 3,
                            "inference.nvarc_notebook_selection_algorithm": "score_full_probmul_3",
                            "inference.nvarc_notebook_rerank_enabled": True,
                        }
                    }
                ]
            }
        )
    )

    combos = [
        {
            "parameters_used": {
                "inference.dfs_min_prob": 0.15,
                "inference.nvarc_notebook_num_guesses": 3,
                "inference.nvarc_notebook_selection_algorithm": "score_full_probmul_3",
                "inference.nvarc_notebook_rerank_enabled": True,
            }
        }
    ]

    duplicates = module.find_duplicate_profiles(combos, report_dir)

    assert duplicates == {("0.15", 3, "score_full_probmul_3", True): ["prior.json"]}


def test_nvarc_qwen_single_task_inference_grid_search_uses_notebook_faithful_max_seq_length_default():
    module = importlib.import_module("scripts.nvarc_qwen_single_task_inference_grid_search")

    parser = module._build_parser()
    args = parser.parse_args([])

    assert args.max_seq_length == 3072



def test_nvarc_qwen_single_task_joint_grid_search_sets_up_curated_profiles(monkeypatch):
    module = importlib.import_module("scripts.nvarc_qwen_single_task_joint_grid_search")

    fake_model_settings = {
        "/tmp/model": {
            "general": {"max_length": 3072},
            "training": {
                "lora": {
                    "enabled": True,
                    "r": 32,
                    "alpha": 64.0,
                }
            },
            "inference": {
                "max_generation_length": 800,
            },
        }
    }
    monkeypatch.setattr(module.CFG, "MODEL_SETTINGS", fake_model_settings, raising=False)

    module.setup_grid(
        SimpleNamespace(
            train_augs="8",
            eval_augs=2,
            max_seq_length=4096,
            max_combinations=None,
            learning_rates="5e-6,8e-6",
            gradient_accumulation_steps="1",
        )
    )
    combos = module.CFG.expand_model_configurations(module.CFG.MODEL_SETTINGS)

    general_cfg = module.CFG.MODEL_SETTINGS["/tmp/model"]["general"]
    training_cfg = module.CFG.MODEL_SETTINGS["/tmp/model"]["training"]
    inference_cfg = module.CFG.MODEL_SETTINGS["/tmp/model"]["inference"]

    assert general_cfg["use_notebook_runner"] is True
    assert general_cfg["enable_embed_lora"] is False
    assert training_cfg["task_group_size"] == 1
    assert training_cfg["gradient_checkpointing"] is True
    assert training_cfg["use_bf16"] is False
    assert training_cfg["lora"]["r"] == [64, 64, 64, 64, 64, 64, 64, 64]
    assert training_cfg["lora"]["alpha"] == [128.0, 128.0, 128.0, 128.0, 128.0, 128.0, 128.0, 128.0]

    profiles = module._build_joint_profiles(
        learning_rates=[5e-6, 8e-6],
        train_augs=[8],
        gradient_accumulation_steps=[1],
    )
    assert len(combos) == len(profiles)

    params = [combo["parameters_used"] for combo in combos]
    assert {
        (
            item["training.learning_rate"],
            item["training.lora.r"],
            item["training.lora.alpha"],
            item["inference.dfs_min_prob"],
            item["inference.nvarc_notebook_num_guesses"],
            item["inference.nvarc_notebook_selection_algorithm"],
            item["inference.nvarc_notebook_rerank_enabled"],
        )
        for item in params
    } == {
        (5e-6, 64, 128.0, 0.25, 2, "score_kgmon", True),
        (5e-6, 64, 128.0, 0.20, 2, "score_full_probmul_3", True),
        (5e-6, 64, 128.0, 0.25, 2, "score_full_probmul_3", True),
        (5e-6, 64, 128.0, 0.15, 3, "score_beam_only_probmul_3", False),
        (8e-6, 64, 128.0, 0.25, 2, "score_kgmon", True),
        (8e-6, 64, 128.0, 0.20, 2, "score_full_probmul_3", True),
        (8e-6, 64, 128.0, 0.25, 2, "score_full_probmul_3", True),
        (8e-6, 64, 128.0, 0.15, 3, "score_beam_only_probmul_3", False),
    }
    assert inference_cfg["nvarc_notebook_num_guesses"] == [2, 2, 2, 2, 2, 2, 3, 3]


def test_nvarc_qwen_single_task_joint_grid_search_detects_prior_inference_sweep_combo(tmp_path):
    module = importlib.import_module("scripts.nvarc_qwen_single_task_joint_grid_search")

    report_dir = tmp_path / "test_reports"
    report_dir.mkdir()
    (report_dir / "nvarc_qwen_single_task_inference_grid_search_report_prior.json").write_text(
        json.dumps(
            {
                "combinations": [
                    {
                        "parameters_used": {
                            "inference.dfs_min_prob": 0.25,
                            "inference.nvarc_notebook_num_guesses": 2,
                            "inference.nvarc_notebook_selection_algorithm": "score_kgmon",
                            "inference.nvarc_notebook_rerank_enabled": True,
                        }
                    }
                ]
            }
        )
    )

    profiles = module._build_joint_profiles(
        learning_rates=[5e-6, 8e-6],
        train_augs=[8, 4],
        gradient_accumulation_steps=[1],
    )
    duplicates = module.find_duplicate_profiles(profiles, report_dir)

    assert duplicates == {("5e-06", 64, "128", 1, "0.25", 2, "score_kgmon", True, 8): ["nvarc_qwen_single_task_inference_grid_search_report_prior.json"]}


def test_nvarc_qwen_single_task_joint_grid_search_select_profiles_skips_seen_combo(tmp_path):
    module = importlib.import_module("scripts.nvarc_qwen_single_task_joint_grid_search")

    report_dir = tmp_path / "test_reports"
    report_dir.mkdir()
    report_path = report_dir / "nvarc_qwen_single_task_inference_grid_search_report_prior.json"
    report_path.write_text(
        json.dumps(
            {
                "combinations": [
                    {
                        "parameters_used": {
                            "inference.dfs_min_prob": 0.25,
                            "inference.nvarc_notebook_num_guesses": 2,
                            "inference.nvarc_notebook_selection_algorithm": "score_kgmon",
                            "inference.nvarc_notebook_rerank_enabled": True,
                        }
                    }
                ]
            }
        )
    )

    profiles, completed, resume_artifacts, duplicates = module._select_profiles(
        SimpleNamespace(
            max_combinations=None,
            resume_report=[],
            reports_dir=report_dir,
            allow_repeats=False,
            learning_rates="5e-6,8e-6",
            train_augs="8,4",
            gradient_accumulation_steps="1",
        )
    )

    all_profiles = module._build_joint_profiles(
        learning_rates=[5e-6, 8e-6],
        train_augs=[8, 4],
        gradient_accumulation_steps=[1],
    )

    assert completed == {}
    assert resume_artifacts == []
    assert duplicates == {("5e-06", 64, "128", 1, "0.25", 2, "score_kgmon", True, 8): [report_path.name]}
    assert len(profiles) == len(all_profiles) - 1
    assert all(profile["name"] != "r64_lr5e-6_kgmon_p025_g2" for profile in profiles)


def test_nvarc_qwen_single_task_joint_grid_search_uses_notebook_faithful_max_seq_length_default():
    module = importlib.import_module("scripts.nvarc_qwen_single_task_joint_grid_search")

    parser = module._build_parser()
    args = parser.parse_args([])

    assert args.max_seq_length == 3072


def test_nvarc_notebook_runner_env_exports_embed_lora_flag(tmp_path):
    import src.modules.nvarc_notebook_runner as runner

    env = runner._build_runner_env(
        model_path="/tmp/model",
        settings={
            "general": {
                "enable_embed_lora": True,
                "left_truncation": True,
            },
            "training": {
                "nvarc_notebook_train_augs": 8,
                "gradient_checkpointing": False,
                "use_bf16": True,
                "lora": {
                    "r": 256,
                    "alpha": 32.0,
                },
            },
            "inference": {
                "nvarc_notebook_eval_augs": 2,
                "dfs_min_prob": 0.15,
            },
        },
        subset_path=tmp_path / "subset.json",
        output_dir=tmp_path / "outputs",
    )

    assert env["NVARC_ENABLE_EMBED_LORA"] == "1"
    assert env["LEFT_TRUNCATION"] == "1"
    assert env["NVARC_LEFT_TRUNCATION"] == "1"
    assert env["NVARC_LORA_R"] == "256"
    assert env["NVARC_LORA_ALPHA"] == "32"
    assert env["NVARC_NOTEBOOK_DFS_MIN_PROB"] == "0.15"
    assert env["NVARC_USE_GRADIENT_CHECKPOINTING"] == "0"
    assert env["NVARC_USE_MIXED_PRECISION"] == "1"
    assert env["PYTORCH_CUDA_ALLOC_CONF"].startswith("expandable_segments:True")


def test_external_nvarc_arc_solver_resolves_input_device_from_active_embedding_adapter(monkeypatch):
    class DummyCollator:
        def __init__(self, tokenizer=None, mlm=False):
            self.tokenizer = tokenizer
            self.mlm = mlm

        def torch_call(self, examples):
            size = max(1, len(examples))
            return {
                "input_ids": torch.zeros((size, 1), dtype=torch.long),
                "labels": torch.zeros((size, 1), dtype=torch.long),
            }

    monkeypatch.setitem(
        sys.modules,
        "unsloth",
        SimpleNamespace(
            FastLanguageModel=object,
            UnslothTrainingArguments=object,
            UnslothTrainer=type("UnslothTrainer", (), {}),
        ),
    )
    monkeypatch.setitem(sys.modules, "arc_loader", SimpleNamespace(ArcDataset=object, QwenFormatter=object))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=object))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            DataCollatorForLanguageModeling=DummyCollator,
            TrainerCallback=type("TrainerCallback", (), {}),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "peft",
        SimpleNamespace(
            PeftModel=type("PeftModel", (), {}),
            get_peft_model_state_dict=lambda *args, **kwargs: {},
            set_peft_model_state_dict=lambda *args, **kwargs: None,
        ),
    )

    solver_path = Path("external/nvarc_notebook/arc_solver.py").resolve()
    spec = importlib.util.spec_from_file_location("arc_solver_device_test", solver_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)

    embedding = torch.nn.Embedding(16, 4)
    wrapped_embeddings = torch.nn.Module()
    wrapped_embeddings.modules_to_save = torch.nn.ModuleDict({"default": embedding})
    wrapped_embeddings.active_adapters = ["default"]
    model = SimpleNamespace(
        device=torch.device("meta"),
        base_model=SimpleNamespace(
            model=SimpleNamespace(
                model=SimpleNamespace(embed_tokens=wrapped_embeddings),
            ),
        ),
    )

    assert module._resolve_input_device(model) == embedding.weight.device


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


def test_prepare_prompt_task_left_truncation_keeps_rightmost_tokens():
    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [ord(ch) for ch in text]

        def decode(self, token_ids, **kwargs):
            return "".join(chr(int(token_id)) for token_id in token_ids)

    base_example = {"input": [[1, 2]], "output": [[3, 4]]}
    task = {
        "train": [base_example],
        "test": [{"input": [[5, 6]]}],
    }
    full_prompt = makeprompt(task, style="nvarc_chat")
    max_input_tokens = 37

    trimmed_task, raw_prompt, formatted_prompt, prompt_tokens, trimmed_examples = _prepare_prompt_task(
        task,
        prompt_style="nvarc_chat",
        format_prompt=lambda text: text,
        max_input_tokens=max_input_tokens,
        tokenizer=FakeTokenizer(),
        left_truncation=True,
    )

    assert trimmed_examples == 0
    assert trimmed_task["train"] == task["train"]
    assert raw_prompt == full_prompt
    assert formatted_prompt == full_prompt[-max_input_tokens:]
    assert prompt_tokens == max_input_tokens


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


def test_seq2seq_notebook_formatter_uses_legacy_prompt_and_target_format():
    class FakeTokenizer:
        pad_token_id = 0

    formatter = _Seq2SeqNotebookFormatter(FakeTokenizer(), max_target_length=32)
    task = {
        "train": [
            {"input": [[1, 2]], "output": [[3, 4]]},
            {"input": [[5, 6]], "output": [[7, 8]]},
        ],
        "test": [{"input": [[9, 0]]}],
    }

    prompt = formatter.fmt_train(task["train"]) + formatter.fmt_query(task["test"])
    expected_target = f" {output_prefix([[4, 3]])}43."

    assert prompt == makeprompt(task, style="legacy")
    assert formatter.fmt_reply([[[4, 3]]]) == expected_target


def test_build_seq2seq_batches_groups_by_full_base_key():
    eval_ds = SimpleNamespace(
        keys=[
            *(f"task_alpha_0.{idx}" for idx in range(16)),
            *(f"task_beta_0.{idx}" for idx in range(16)),
        ]
    )

    batches = _build_seq2seq_batches(eval_ds)

    assert len(batches) == 8
    assert all(len({subkey.split(".")[0] for subkey in batch}) == 1 for batch in batches)
    assert {batch[0].split(".")[0] for batch in batches} == {"task_alpha_0", "task_beta_0"}


def test_build_causal_notebook_batches_groups_by_full_base_key():
    eval_ds = SimpleNamespace(
        keys=[
            *(f"task_alpha_0.{idx}" for idx in range(16)),
            *(f"task_beta_0.{idx}" for idx in range(16)),
        ]
    )

    batches = _build_causal_notebook_batches(eval_ds)

    assert len(batches) == 8
    assert all(len({subkey.split(".")[0] for subkey in batch}) == 1 for batch in batches)
    assert {batch[0].split(".")[0] for batch in batches} == {"task_alpha_0", "task_beta_0"}


def test_run_nvarc_notebook_subset_dispatches_to_seq2seq_runner(monkeypatch):
    import src.modules.nvarc_notebook_runner as runner

    captured = {}

    def fake_seq2seq_runner(**kwargs):
        captured.update(kwargs)
        return {"task_1": []}, {"nvarc_notebook_runner": {"runner_mode": "seq2seq"}}

    monkeypatch.setattr(runner, "_run_seq2seq_notebook_subset", fake_seq2seq_runner)

    raw_pred, metrics = runner.run_nvarc_notebook_subset(
        model_path="/tmp/model",
        all_task_data={"task_1": {"train": [], "test": [{"input": [[1]]}]}} ,
        selected_keys=["task_1"],
        settings={"general": {"model_type": "seq2seq"}},
        run_id="testrun",
        run_num=0,
        end_time=10**12,
    )

    assert raw_pred == {"task_1": []}
    assert metrics["nvarc_notebook_runner"]["runner_mode"] == "seq2seq"
    assert captured["model_path"] == "/tmp/model"
    assert captured["selected_keys"] == ["task_1"]


def test_run_nvarc_notebook_subset_dispatches_to_causal_combined_runner(monkeypatch):
    import src.modules.nvarc_notebook_runner as runner

    captured = {}

    def fake_causal_runner(**kwargs):
        captured.update(kwargs)
        return {"task_1": []}, {"nvarc_notebook_runner": {"runner_mode": "causal_combined"}}

    monkeypatch.setattr(runner, "_run_causal_combined_notebook_subset", fake_causal_runner)

    raw_pred, metrics = runner.run_nvarc_notebook_subset(
        model_path="/tmp/model",
        all_task_data={
            "task_1": {"train": [], "test": [{"input": [[1]]}]},
            "task_2": {"train": [], "test": [{"input": [[2]]}]},
        },
        selected_keys=["task_1", "task_2"],
        settings={"general": {"model_type": "causal_lm"}},
        run_id="testrun",
        run_num=0,
        end_time=10**12,
    )

    assert raw_pred == {"task_1": []}
    assert metrics["nvarc_notebook_runner"]["runner_mode"] == "causal_combined"
    assert captured["model_path"] == "/tmp/model"
    assert captured["selected_keys"] == ["task_1", "task_2"]


def test_run_nvarc_notebook_subset_can_use_starter_subprocess(monkeypatch):
    import src.modules.nvarc_notebook_runner as runner

    captured = {}

    def fake_starter_runner(**kwargs):
        captured.update(kwargs)
        return {"task_1": []}, {"nvarc_notebook_runner": {"runner_mode": "starter_subprocess_worker"}}

    monkeypatch.setattr(runner, "_run_causal_starter_subprocess_notebook_subset", fake_starter_runner)
    monkeypatch.setattr(runner, "_run_causal_combined_notebook_subset", lambda **_: pytest.fail("combined runner used"))
    monkeypatch.setenv("NVARC_NOTEBOOK_USE_STARTER_SUBPROCESS", "1")

    raw_pred, metrics = runner.run_nvarc_notebook_subset(
        model_path="/tmp/model",
        all_task_data={
            "task_1": {"train": [], "test": [{"input": [[1]]}]},
            "task_2": {"train": [], "test": [{"input": [[2]]}]},
        },
        selected_keys=["task_1", "task_2"],
        settings={"general": {"model_type": "causal_lm"}},
        run_id="testrun",
        run_num=0,
        end_time=10**12,
    )

    assert raw_pred == {"task_1": []}
    assert metrics["nvarc_notebook_runner"]["runner_mode"] == "starter_subprocess_worker"
    assert captured["model_path"] == "/tmp/model"
    assert captured["selected_keys"] == ["task_1", "task_2"]


def test_causal_global_backend_falls_back_to_unsloth_on_pascal():
    import src.modules.nvarc_notebook_runner as runner

    resolved = runner._normalize_global_inference_backend("vllm", (6, 0))
    assert resolved == "unsloth"


def test_seq2seq_notebook_runner_combines_selected_tasks_into_single_scope(monkeypatch, tmp_path):
    import src.modules.nvarc_notebook_runner as runner

    monkeypatch.setenv("NVARC_ALLOW_SEQ2SEQ_CPU", "1")

    class FakeTokenizer:
        pad_token_id = None
        eos_token_id = 1
        eos_token = "</s>"
        pad_token = None

        @classmethod
        def from_pretrained(cls, model_path, trust_remote_code=True):
            assert model_path == "/tmp/model"
            assert trust_remote_code is True
            return cls()

    class FakeModel:
        def __init__(self):
            self.config = SimpleNamespace(use_cache=True)

        @classmethod
        def from_pretrained(cls, model_path, trust_remote_code=True):
            assert model_path == "/tmp/model"
            assert trust_remote_code is True
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def state_dict(self):
            return {}

        def load_state_dict(self, state_dict, strict=True):
            return None

    class FakeDataset:
        def __init__(self, keys):
            self.task_keys = list(keys)
            self.keys = [f"{key}_0.{idx}" for key in self.task_keys for idx in range(2)]
            self.queries = {f"{key}_0": {"task": key} for key in self.task_keys}

        @classmethod
        def from_file(cls, path):
            payload = __import__("json").loads(Path(path).read_text())
            return cls(payload.keys())

        def augment(self, **kwargs):
            return self

        def cut_to_len(self, **kwargs):
            return self

        def split_multi_replies(self):
            return self

        def get(self, subkey, formatter):
            return {"input": f"prompt:{subkey}"}

        def invert_mod(self, array, subkey, inv_perm=True):
            return array

    call_log = {"ttt_builds": 0, "train_calls": 0, "batch_builds": 0, "decode_selected_keys": None}

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=FakeTokenizer,
            PreTrainedTokenizerFast=FakeTokenizer,
            AutoModelForSeq2SeqLM=FakeModel,
            AutoConfig=FakeModel,
        ),
    )
    monkeypatch.setattr(
        runner,
        "_import_external_loader_decoder",
        lambda: (SimpleNamespace(ArcDataset=FakeDataset), SimpleNamespace()),
    )
    monkeypatch.setattr(runner, "_repo_root", lambda: tmp_path)

    def fake_build_ttt_dataset(dataset):
        call_log["ttt_builds"] += 1
        assert dataset.task_keys == ["task_1", "task_2"]
        return dataset

    def fake_prepare_rows(dataset, formatter, tokenizer, **kwargs):
        assert dataset.task_keys == ["task_1", "task_2"]
        return [
            {"prompt": "prompt-a", "correct_answer": "answer-a"},
            {"prompt": "prompt-b", "correct_answer": "answer-b"},
        ]

    def fake_train_seq2seq_for_puzzle(**kwargs):
        call_log["train_calls"] += 1
        assert len(kwargs["rows"]) == 2
        return {"train_rows": 2, "train_steps": 3, "loss_mean": 0.25}

    def fake_build_batches(eval_ds):
        call_log["batch_builds"] += 1
        assert eval_ds.task_keys == ["task_1", "task_2"]
        return [["task_1_0.0"], ["task_2_0.0"]]

    def fake_generate_seq2seq_candidates(**kwargs):
        return [[(0.5, "12\n34")] for _ in kwargs["prompts"]]

    def fake_score_candidate(**kwargs):
        return [0.75]

    def fake_decode_output_dir(**kwargs):
        call_log["decode_selected_keys"] = list(kwargs["selected_keys"])
        return (
            {
                "task_1": [{"texts": ["12\n34"]}],
                "task_2": [{"texts": ["12\n34"]}],
            },
            {"decoded_store_files": ["task_1_0.0", "task_2_0.0"]},
        )

    monkeypatch.setattr(runner, "_build_seq2seq_ttt_dataset", fake_build_ttt_dataset)
    monkeypatch.setattr(runner, "_prepare_seq2seq_rows", fake_prepare_rows)
    monkeypatch.setattr(runner, "_train_seq2seq_for_puzzle", fake_train_seq2seq_for_puzzle)
    monkeypatch.setattr(runner, "_build_seq2seq_batches", fake_build_batches)
    monkeypatch.setattr(runner, "_generate_seq2seq_candidates", fake_generate_seq2seq_candidates)
    monkeypatch.setattr(runner, "_score_seq2seq_notebook_candidate", fake_score_candidate)
    monkeypatch.setattr(runner, "_decode_output_dir", fake_decode_output_dir)

    raw_pred, metrics = run_nvarc_notebook_subset(
        model_path="/tmp/model",
        all_task_data={
            "task_1": {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]},
            "task_2": {"train": [{"input": [[3]], "output": [[3]]}], "test": [{"input": [[4]]}]},
        },
        selected_keys=["task_1", "task_2"],
        settings={
            "general": {"model_type": "seq2seq"},
            "training": {"task_group_size": 10},
            "inference": {"nvarc_notebook_puzzle_timeout": -1},
        },
        run_id="testrun",
        run_num=0,
        end_time=10**12,
    )

    assert set(raw_pred) == {"task_1", "task_2"}
    assert call_log["ttt_builds"] == 1
    assert call_log["train_calls"] == 1
    assert call_log["batch_builds"] == 1
    assert call_log["decode_selected_keys"] == ["task_1", "task_2"]
    assert metrics["nvarc_notebook_runner"]["runner_mode"] == "seq2seq"
    assert metrics["nvarc_notebook_runner"]["selected_task_count"] == 2
    assert metrics["nvarc_notebook_runner"]["per_task"]["task_1"]["train_rows"] == 2
    assert metrics["nvarc_notebook_runner"]["per_task"]["task_2"]["train_rows"] == 2
    assert metrics["nvarc_notebook_runner"]["per_task"]["task_1"]["written_prediction_files"] == 1
    assert metrics["nvarc_notebook_runner"]["per_task"]["task_2"]["written_prediction_files"] == 1


def test_seq2seq_notebook_runner_honors_target_total_caps(monkeypatch, tmp_path):
    import src.modules.nvarc_notebook_runner as runner

    monkeypatch.setenv("NVARC_ALLOW_SEQ2SEQ_CPU", "1")

    class FakeTokenizer:
        pad_token_id = None
        eos_token_id = 1
        eos_token = "</s>"
        pad_token = None

        @classmethod
        def from_pretrained(cls, model_path, trust_remote_code=True):
            return cls()

    class FakeModel:
        def __init__(self):
            self.config = SimpleNamespace(use_cache=True)

        @classmethod
        def from_pretrained(cls, model_path, trust_remote_code=True):
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def state_dict(self):
            return {}

        def load_state_dict(self, state_dict, strict=True):
            return None

    class FakeDataset:
        def __init__(self, task_keys, *, keys=None):
            self.task_keys = list(task_keys)
            self.keys = list(keys) if keys is not None else list(task_keys)
            self.queries = {
                key: {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]}
                for key in self.task_keys
            }

        @classmethod
        def from_file(cls, path):
            payload = __import__("json").loads(Path(path).read_text())
            return cls(payload.keys())

        def augment(self, **kwargs):
            return self

        def cut_to_len(self, **kwargs):
            return self

        def split_multi_replies(self):
            return FakeDataset(
                self.task_keys,
                keys=[
                    "task_1_0.0",
                    "task_1_0.1",
                    "task_2_0.0",
                    "task_2_0.1",
                ],
            )

        def get(self, subkey, formatter):
            return {"input": f"prompt:{subkey}"}

        def invert_mod(self, array, subkey, inv_perm=True):
            return array

    call_log = {"train_keys": None, "inference_keys": None}

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=FakeTokenizer,
            PreTrainedTokenizerFast=FakeTokenizer,
            AutoModelForSeq2SeqLM=FakeModel,
            AutoConfig=FakeModel,
        ),
    )
    monkeypatch.setattr(
        runner,
        "_import_external_loader_decoder",
        lambda: (SimpleNamespace(ArcDataset=FakeDataset), SimpleNamespace()),
    )
    monkeypatch.setattr(runner, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(
        runner,
        "_build_seq2seq_ttt_dataset",
        lambda dataset: FakeDataset(
            dataset.task_keys,
            keys=["task_1.ttt0", "task_1.ttt1", "task_2.ttt0", "task_2.ttt1"],
        ),
    )

    def fake_prepare_rows(dataset, formatter, tokenizer, **kwargs):
        call_log["train_keys"] = list(dataset.keys)
        return [
            {"prompt": f"prompt:{key}", "correct_answer": f"answer:{key}"}
            for key in dataset.keys
        ]

    def fake_train_seq2seq_for_puzzle(**kwargs):
        assert len(kwargs["rows"]) == 1
        return {"train_rows": 1, "train_steps": 1, "loss_mean": 0.1}

    def fake_build_batches(eval_ds):
        call_log["inference_keys"] = list(eval_ds.keys)
        return [[eval_ds.keys[0]]]

    monkeypatch.setattr(runner, "_prepare_seq2seq_rows", fake_prepare_rows)
    monkeypatch.setattr(runner, "_train_seq2seq_for_puzzle", fake_train_seq2seq_for_puzzle)
    monkeypatch.setattr(runner, "_build_seq2seq_batches", fake_build_batches)
    monkeypatch.setattr(runner, "_generate_seq2seq_candidates", lambda **kwargs: [[(0.5, "12\n34")]])
    monkeypatch.setattr(runner, "_score_seq2seq_notebook_candidate", lambda **kwargs: [0.75])
    monkeypatch.setattr(
        runner,
        "_decode_output_dir",
        lambda **kwargs: ({"task_1": [{"texts": ["12\n34"]}]}, {"decoded_store_files": ["task_1_0.0"]}),
    )

    run_nvarc_notebook_subset(
        model_path="/tmp/model",
        all_task_data={
            "task_1": {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]},
            "task_2": {"train": [{"input": [[3]], "output": [[3]]}], "test": [{"input": [[4]]}]},
        },
        selected_keys=["task_1", "task_2"],
        settings={
            "general": {"model_type": "seq2seq"},
            "training": {"target_total_ttt_items": 1},
            "inference": {
                "target_total_inference_items": 1,
                "nvarc_notebook_puzzle_timeout": -1,
            },
        },
        run_id="testrun",
        run_num=0,
        end_time=10**12,
    )

    assert call_log["train_keys"] == ["task_1.ttt0"]
    assert call_log["inference_keys"] == ["task_1_0.0"]


def test_causal_notebook_runner_combines_selected_tasks_into_single_scope(monkeypatch, tmp_path):
    import src.modules.nvarc_notebook_runner as runner

    np = __import__("numpy")
    torch_module = __import__("torch")

    class FakeTokenizer:
        def encode(self, text, *args, **kwargs):
            return [1]

    class FakeModel:
        def to(self, device):
            return self

        def named_parameters(self):
            return []

    class FakeFormatter:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def max_new_tokens(self):
            return 5

        def convert_tokens_to_array(self, tokens):
            return np.asarray([[1, 2], [3, 4]], dtype=int)

    class FakeDataset:
        def __init__(self, task_keys=None, *, split=False, train_keys=None, keys=None, queries=None, replies=None):
            if task_keys is None:
                task_keys = keys or []
            self.task_keys = list(task_keys)
            self._split = split
            if train_keys is not None:
                self.keys = list(train_keys)
            elif split:
                self.keys = [f"{key}_0.{idx}" for key in self.task_keys for idx in range(2)]
            else:
                self.keys = list(self.task_keys)
            self.queries = queries or {
                (f"{key}_0" if split else key): {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]}
                for key in self.task_keys
            }
            self.replies = replies or {}

        @classmethod
        def from_file(cls, path):
            payload = __import__("json").loads(Path(path).read_text())
            return cls(payload.keys())

        def augment(self, **kwargs):
            return self

        def cut_to_len(self, **kwargs):
            return self

        def split_multi_replies(self):
            return FakeDataset(self.task_keys, split=True)

        def as_list(self, formatter):
            if self.replies:
                return [
                    {"input": f"prompt:{key}", "reply": "12\n34"}
                    for key in self.keys
                ]
            return [{"text": f"train:{key}"} for key in self.keys]

        def get(self, subkey, formatter):
            return {"input": f"prompt:{subkey}"}

        def invert_mod(self, array, subkey, inv_perm=True):
            return np.asarray(array, dtype=int)

    class FakeTrainer:
        def __init__(self, **kwargs):
            call_log["train_dataset_rows"] = len(kwargs["train_dataset"])
            self.accelerator = SimpleNamespace(unwrap_model=lambda model, keep_fp32_wrapper=False: model)

        def train(self):
            call_log["train_calls"] += 1
            return SimpleNamespace(global_step=7, training_loss=0.125)

    class FakeDatasetModule:
        @staticmethod
        def from_list(rows):
            return rows

    def fake_get_peft_model(model, **kwargs):
        call_log["peft_calls"] += 1
        return model

    def fake_build_ttt_dataset(dataset):
        call_log["ttt_builds"] += 1
        assert dataset.task_keys == ["task_1", "task_2"]
        return FakeDataset(dataset.task_keys, train_keys=["task_1.ttt0", "task_2.ttt0"])

    def fake_build_batches(eval_ds):
        call_log["batch_builds"] += 1
        assert eval_ds.task_keys == ["task_1", "task_2"]
        return [["task_1_0.0"], ["task_2_0.0"]]

    def fake_inference_turbo_dfs(model, tokens, max_new_tokens, max_score, end_time):
        return [(0, [(0.1, [1, 2, 15])])]

    def fake_decode_output_dir(**kwargs):
        call_log["decode_selected_keys"] = list(kwargs["selected_keys"])
        return (
            {
                "task_1": [{"texts": ["12\n34"]}],
                "task_2": [{"texts": ["12\n34"]}],
            },
            {"decoded_store_files": ["task_1_0.0", "task_2_0.0"]},
        )

    call_log = {
        "ttt_builds": 0,
        "train_calls": 0,
        "batch_builds": 0,
        "score_calls": 0,
        "score_rows": 0,
        "peft_calls": 0,
        "decode_selected_keys": None,
        "train_dataset_rows": 0,
    }

    monkeypatch.setattr(runner, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(runner, "_decode_output_dir", fake_decode_output_dir)
    monkeypatch.setattr(runner, "_build_causal_notebook_batches", fake_build_batches)
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runner.torch.cuda, "get_device_name", lambda index=0: "Fake GPU")
    monkeypatch.setattr(runner.torch.cuda, "get_device_capability", lambda index=0: (7, 5))
    monkeypatch.setattr(runner.torch.cuda, "get_arch_list", lambda: ["sm_75"])
    monkeypatch.setattr(runner.torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(runner.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(runner.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(runner.torch.cuda, "max_memory_allocated", lambda: 0)

    fake_arc_loader = SimpleNamespace(
        ArcDataset=FakeDataset,
        QwenFormatter=FakeFormatter,
    )
    fake_arc_solver = SimpleNamespace(
        _resolve_input_device=lambda model: torch.device("cpu"),
        FastLanguageModel=SimpleNamespace(
            from_pretrained=lambda **kwargs: (FakeModel(), FakeTokenizer()),
            get_peft_model=fake_get_peft_model,
            for_training=lambda model: model,
            for_inference=lambda model: model,
        ),
        get_peft_model_state_dict=lambda model, adapter_name="default": {"adapter": torch_module.tensor([1.0])},
        set_peft_model_state_dict=lambda model, weights, adapter_name="default": None,
        QwenDataCollatorForCompletionOnlyLM=lambda tokenizer, mlm=False: object(),
        build_ttt_dataset=fake_build_ttt_dataset,
        UnslothFixedTrainer=FakeTrainer,
        UnslothTrainingArguments=lambda **kwargs: kwargs,
        Dataset=FakeDatasetModule,
        inference_turbo_dfs=fake_inference_turbo_dfs,
        calc_scores=lambda queries, answers, tokenizer, model: (
            call_log.__setitem__("score_calls", call_log["score_calls"] + 1)
            or call_log.__setitem__("score_rows", call_log["score_rows"] + len(queries))
            or [0.5] * len(queries)
        ),
    )
    fake_arc_decoder = SimpleNamespace()
    monkeypatch.setattr(runner, "_import_external_modules", lambda: (fake_arc_loader, fake_arc_solver, fake_arc_decoder))

    raw_pred, metrics = runner.run_nvarc_notebook_subset(
        model_path="/tmp/model",
        all_task_data={
            "task_1": {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]},
            "task_2": {"train": [{"input": [[3]], "output": [[3]]}], "test": [{"input": [[4]]}]},
        },
        selected_keys=["task_1", "task_2"],
        settings={
            "general": {"model_type": "causal_lm"},
            "training": {"nvarc_notebook_ttt_dataset_mode": "leave_one_out"},
            "inference": {"nvarc_notebook_unsloth_generation_mode": "dfs"},
        },
        run_id="testrun",
        run_num=0,
        end_time=10**12,
    )

    assert set(raw_pred) == {"task_1", "task_2"}
    assert call_log["ttt_builds"] == 1
    assert call_log["train_calls"] == 1
    assert call_log["batch_builds"] == 1
    assert call_log["score_calls"] == 1
    assert call_log["score_rows"] == 2
    assert call_log["peft_calls"] == 1
    assert call_log["decode_selected_keys"] == ["task_1", "task_2"]
    assert call_log["train_dataset_rows"] == 2
    assert metrics["nvarc_notebook_runner"]["runner_mode"] == "causal_combined"
    assert metrics["nvarc_notebook_runner"]["selected_task_count"] == 2
    assert metrics["nvarc_notebook_runner"]["per_task"]["task_1"]["train_rows"] == 2
    assert metrics["nvarc_notebook_runner"]["per_task"]["task_2"]["train_rows"] == 2
    assert metrics["nvarc_notebook_runner"]["per_task"]["task_1"]["written_prediction_files"] == 1
    assert metrics["nvarc_notebook_runner"]["per_task"]["task_2"]["written_prediction_files"] == 1


def test_causal_notebook_runner_honors_target_total_caps(monkeypatch, tmp_path):
    import src.modules.nvarc_notebook_runner as runner

    np = __import__("numpy")
    torch_module = __import__("torch")

    class FakeTokenizer:
        def encode(self, text, *args, **kwargs):
            return [1]

    class FakeModel:
        def to(self, device):
            return self

        def named_parameters(self):
            return []

    class FakeFormatter:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def max_new_tokens(self):
            return 5

        def convert_tokens_to_array(self, tokens):
            return np.asarray([[1, 2], [3, 4]], dtype=int)

    class FakeDataset:
        def __init__(self, task_keys=None, *, split=False, train_keys=None, keys=None, queries=None, replies=None):
            if task_keys is None:
                task_keys = keys or []
            self.task_keys = list(task_keys)
            if train_keys is not None:
                self.keys = list(train_keys)
            elif split:
                self.keys = [f"{key}_0.{idx}" for key in self.task_keys for idx in range(2)]
            else:
                self.keys = list(self.task_keys)
            self.queries = queries or {
                (f"{key}_0" if split else key): {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]}
                for key in self.task_keys
            }
            self.replies = replies or {}

        @classmethod
        def from_file(cls, path):
            payload = __import__("json").loads(Path(path).read_text())
            return cls(payload.keys())

        def augment(self, **kwargs):
            return self

        def cut_to_len(self, **kwargs):
            return self

        def split_multi_replies(self):
            return FakeDataset(self.task_keys, split=True)

        def as_list(self, formatter):
            if self.replies:
                return [{"input": f"prompt:{key}", "reply": "12\n34"} for key in self.keys]
            return [{"text": f"train:{key}"} for key in self.keys]

        def get(self, subkey, formatter):
            return {"input": f"prompt:{subkey}"}

        def invert_mod(self, array, subkey, inv_perm=True):
            return np.asarray(array, dtype=int)

    call_log = {"train_dataset_rows": 0, "inference_keys": None}

    class FakeTrainer:
        def __init__(self, **kwargs):
            call_log["train_dataset_rows"] = len(kwargs["train_dataset"])
            self.accelerator = SimpleNamespace(unwrap_model=lambda model, keep_fp32_wrapper=False: model)

        def train(self):
            return SimpleNamespace(global_step=1, training_loss=0.25)

    class FakeDatasetModule:
        @staticmethod
        def from_list(rows):
            return rows

    monkeypatch.setattr(runner, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(runner, "_decode_output_dir", lambda **kwargs: ({"task_1": [{"texts": ["12\n34"]}]}, {}))
    monkeypatch.setattr(
        runner,
        "_build_causal_notebook_batches",
        lambda eval_ds: call_log.__setitem__("inference_keys", list(eval_ds.keys)) or [[eval_ds.keys[0]]],
    )
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runner.torch.cuda, "get_device_name", lambda index=0: "Fake GPU")
    monkeypatch.setattr(runner.torch.cuda, "get_device_capability", lambda index=0: (7, 5))
    monkeypatch.setattr(runner.torch.cuda, "get_arch_list", lambda: ["sm_75"])
    monkeypatch.setattr(runner.torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(runner.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(runner.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(runner.torch.cuda, "max_memory_allocated", lambda: 0)

    fake_arc_loader = SimpleNamespace(
        ArcDataset=FakeDataset,
        QwenFormatter=FakeFormatter,
    )
    fake_arc_solver = SimpleNamespace(
        _resolve_input_device=lambda model: torch.device("cpu"),
        FastLanguageModel=SimpleNamespace(
            from_pretrained=lambda **kwargs: (FakeModel(), FakeTokenizer()),
            get_peft_model=lambda model, **kwargs: model,
            for_training=lambda model: model,
            for_inference=lambda model: model,
        ),
        get_peft_model_state_dict=lambda model, adapter_name="default": {"adapter": torch_module.tensor([1.0])},
        set_peft_model_state_dict=lambda model, weights, adapter_name="default": None,
        QwenDataCollatorForCompletionOnlyLM=lambda tokenizer, mlm=False: object(),
        build_ttt_dataset=lambda dataset: FakeDataset(
            dataset.task_keys,
            train_keys=["task_1.ttt0", "task_1.ttt1", "task_2.ttt0", "task_2.ttt1"],
        ),
        UnslothFixedTrainer=FakeTrainer,
        UnslothTrainingArguments=lambda **kwargs: kwargs,
        Dataset=FakeDatasetModule,
        inference_turbo_dfs=lambda model, tokens, max_new_tokens, max_score, end_time: [(0, [(0.1, [1, 2, 15])])],
        calc_scores=lambda queries, answers, tokenizer, model: [0.5 for _ in queries],
    )
    monkeypatch.setattr(runner, "_import_external_modules", lambda: (fake_arc_loader, fake_arc_solver, SimpleNamespace()))

    run_nvarc_notebook_subset(
        model_path="/tmp/model",
        all_task_data={
            "task_1": {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]},
            "task_2": {"train": [{"input": [[3]], "output": [[3]]}], "test": [{"input": [[4]]}]},
        },
        selected_keys=["task_1", "task_2"],
        settings={
            "general": {"model_type": "causal_lm"},
            "training": {"target_total_ttt_items": 1},
            "inference": {
                "target_total_inference_items": 1,
                "nvarc_notebook_rerank_enabled": False,
                "nvarc_notebook_unsloth_generation_mode": "dfs",
            },
        },
        run_id="testrun",
        run_num=0,
        end_time=10**12,
    )

    assert call_log["train_dataset_rows"] == 1
    assert call_log["inference_keys"] == ["task_1_0.0"]


def test_causal_notebook_runner_can_use_vllm_backend_for_global_inference(monkeypatch, tmp_path):
    import importlib.util
    import src.modules.nvarc_notebook_runner as runner

    monkeypatch.setenv("NVARC_NOTEBOOK_CLEANUP_TRANSIENT_ADAPTER", "1")
    np = __import__("numpy")
    torch_module = __import__("torch")

    class FakeTokenizer:
        eos_token_id = 15

        def encode(self, text, *args, **kwargs):
            return [1]

    class FakeModel:
        def to(self, device):
            return self

        def named_parameters(self):
            return []

        def save_pretrained(self, path):
            path_obj = Path(path)
            path_obj.mkdir(parents=True, exist_ok=True)
            (path_obj / "adapter_config.json").write_text("{}")

    class FakeFormatter:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def max_new_tokens(self):
            return 5

        def convert_tokens_to_array(self, tokens):
            return np.asarray([[1, 2], [3, 4]], dtype=int)

    class FakeDataset:
        def __init__(self, task_keys=None, *, split=False, train_keys=None, keys=None, queries=None, replies=None):
            if task_keys is None:
                task_keys = keys or []
            self.task_keys = list(task_keys)
            if train_keys is not None:
                self.keys = list(train_keys)
            elif split:
                self.keys = [f"{key}_0.{idx}" for key in self.task_keys for idx in range(1)]
            else:
                self.keys = list(self.task_keys)
            self.queries = queries or {
                (f"{key}_0" if split else key): {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]}
                for key in self.task_keys
            }
            self.replies = replies or {}

        @classmethod
        def from_file(cls, path):
            payload = __import__("json").loads(Path(path).read_text())
            return cls(payload.keys())

        def augment(self, **kwargs):
            return self

        def cut_to_len(self, **kwargs):
            return self

        def split_multi_replies(self):
            return FakeDataset(self.task_keys, split=True)

        def as_list(self, formatter):
            if self.replies:
                return [{"input": f"prompt:{key}", "reply": "12\n34"} for key in self.keys]
            return [{"text": f"train:{key}"} for key in self.keys]

        def get(self, subkey, formatter):
            return {"input": f"prompt:{subkey}"}

        def invert_mod(self, array, subkey, inv_perm=True):
            return np.asarray(array, dtype=int)

    class FakeTrainer:
        def __init__(self, **kwargs):
            self.accelerator = SimpleNamespace(unwrap_model=lambda model, keep_fp32_wrapper=False: model)

        def train(self):
            return SimpleNamespace(global_step=3, training_loss=0.5)

    class FakeDatasetModule:
        @staticmethod
        def from_list(rows):
            return rows

    call_log = {"vllm_calls": 0, "score_calls": 0}

    def fake_load_model(**kwargs):
        return FakeModel(), FakeTokenizer()

    def fake_build_ttt_dataset(dataset):
        return FakeDataset(dataset.task_keys, train_keys=["task_1.ttt0", "task_2.ttt0"])

    def fake_build_batches(eval_ds):
        return [["task_1_0.0"], ["task_2_0.0"]]

    def fake_vllm_generate(**kwargs):
        call_log["vllm_calls"] += 1
        assert kwargs["prompt_batches"] == [["prompt:task_1_0.0"], ["prompt:task_2_0.0"]]
        return [[(0.25, [1, 2, 15])] for _ in kwargs["prompts"]]

    def fake_score_candidate(**kwargs):
        call_log["score_calls"] += 1
        return [0.5]

    def fake_decode_output_dir(**kwargs):
        return (
            {
                "task_1": [{"texts": ["12\n34"]}],
                "task_2": [{"texts": ["12\n34"]}],
            },
            {"decoded_store_files": ["task_1_0.0", "task_2_0.0"]},
        )

    monkeypatch.setattr(runner, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "vllm" else None)
    monkeypatch.setattr(runner, "_decode_output_dir", fake_decode_output_dir)
    monkeypatch.setattr(runner, "_build_causal_notebook_batches", fake_build_batches)
    monkeypatch.setattr(runner, "_score_causal_notebook_candidate", fake_score_candidate)
    monkeypatch.setattr(runner, "_generate_causal_candidates_with_vllm", fake_vllm_generate)
    monkeypatch.setattr(runner, "_load_causal_notebook_model", fake_load_model)
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runner.torch.cuda, "get_device_name", lambda index=0: "Fake GPU")
    monkeypatch.setattr(runner.torch.cuda, "get_device_capability", lambda index=0: (7, 5))
    monkeypatch.setattr(runner.torch.cuda, "get_arch_list", lambda: ["sm_75"])
    monkeypatch.setattr(runner.torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(runner.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(runner.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(runner.torch.cuda, "max_memory_allocated", lambda: 0)

    fake_arc_loader = SimpleNamespace(
        ArcDataset=FakeDataset,
        QwenFormatter=FakeFormatter,
    )
    fake_arc_solver = SimpleNamespace(
        _resolve_input_device=lambda model: torch.device("cpu"),
        FastLanguageModel=SimpleNamespace(
            get_peft_model=lambda model, **kwargs: model,
            for_training=lambda model: model,
            for_inference=lambda model: model,
        ),
        get_peft_model_state_dict=lambda model, adapter_name="default": {"adapter": torch_module.tensor([1.0])},
        set_peft_model_state_dict=lambda model, weights, adapter_name="default": None,
        QwenDataCollatorForCompletionOnlyLM=lambda tokenizer, mlm=False: object(),
        build_ttt_dataset=fake_build_ttt_dataset,
        UnslothFixedTrainer=FakeTrainer,
        UnslothTrainingArguments=lambda **kwargs: kwargs,
        Dataset=FakeDatasetModule,
        calc_scores=lambda queries, answers, tokenizer, model: [0.5 for _ in queries],
    )
    monkeypatch.setattr(runner, "_import_external_modules", lambda: (fake_arc_loader, fake_arc_solver, SimpleNamespace()))

    raw_pred, metrics = runner.run_nvarc_notebook_subset(
        model_path="/tmp/model",
        all_task_data={
            "task_1": {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]},
            "task_2": {"train": [{"input": [[3]], "output": [[3]]}], "test": [{"input": [[4]]}]},
        },
        selected_keys=["task_1", "task_2"],
        settings={
            "general": {"model_type": "causal_lm"},
            "inference": {"nvarc_notebook_global_inference_backend": "vllm"},
        },
        run_id="testrun",
        run_num=0,
        end_time=10**12,
    )

    assert set(raw_pred) == {"task_1", "task_2"}
    assert call_log["vllm_calls"] == 1
    assert call_log["score_calls"] == 0
    assert metrics["nvarc_notebook_runner"]["runner_mode"] == "causal_combined"
    assert metrics["nvarc_notebook_runner"]["inference_backend"] == "vllm"
    cleanup = metrics["nvarc_notebook_runner"]["transient_vllm_adapter_cleanup"]
    assert cleanup["removed"] is True
    assert cleanup["reason"] == "cleanup_complete"
    assert not (tmp_path / "artifacts" / "nvarc_notebook_runner" / "testrun_run1" / "vllm_adapter").exists()


def test_causal_notebook_runner_inference_only_skips_ttt(monkeypatch, tmp_path):
    import importlib.util
    import src.modules.nvarc_notebook_runner as runner

    class FakeTokenizer:
        eos_token_id = 15

        def encode(self, text, *args, **kwargs):
            return [1]

    class FakeModel:
        def save_pretrained(self, path):
            raise AssertionError("save_pretrained should not be called for inference-only vllm runs")

    class FakeFormatter:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def max_new_tokens(self):
            return 5

        def convert_tokens_to_array(self, tokens):
            return np.asarray([[1, 2], [3, 4]], dtype=int)

    class FakeDataset:
        def __init__(self, task_keys=None, *, split=False):
            self.task_keys = list(task_keys or [])
            if split:
                self.keys = [f"{key}_0.0" for key in self.task_keys]
            else:
                self.keys = list(self.task_keys)
            self.queries = {
                (f"{key}_0" if split else key): {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]}
                for key in self.task_keys
            }
            self.replies = {}

        @classmethod
        def from_file(cls, path):
            payload = __import__("json").loads(Path(path).read_text())
            return cls(payload.keys())

        def augment(self, **kwargs):
            return self

        def cut_to_len(self, **kwargs):
            return self

        def split_multi_replies(self):
            return FakeDataset(self.task_keys, split=True)

        def get(self, subkey, formatter):
            return {"input": f"prompt:{subkey}"}

        def invert_mod(self, array, subkey, inv_perm=True):
            return np.asarray(array, dtype=int)

    call_log = {"vllm_calls": 0, "load_calls": 0}

    def fake_load_model(**kwargs):
        call_log["load_calls"] += 1
        assert kwargs["peft_params"] is None
        return FakeModel(), FakeTokenizer()

    def fake_load_tokenizer(model_path):
        return FakeTokenizer()

    def fake_build_ttt_dataset(dataset):
        raise AssertionError("TTT dataset should not be built when ttt_enabled=False")

    def fake_vllm_generate(**kwargs):
        call_log["vllm_calls"] += 1
        assert kwargs["adapter_path"] is None
        assert kwargs["prompt_batches"] == [["prompt:task_1_0.0"], ["prompt:task_2_0.0"]]
        return [[(0.25, [1, 2, 15])] for _ in kwargs["prompts"]]

    def fake_decode_output_dir(**kwargs):
        return (
            {
                "task_1": [{"texts": ["12\n34"]}],
                "task_2": [{"texts": ["12\n34"]}],
            },
            {"decoded_store_files": ["task_1_0.0", "task_2_0.0"]},
        )

    monkeypatch.setattr(runner, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "vllm" else None)
    monkeypatch.setattr(runner, "_decode_output_dir", fake_decode_output_dir)
    monkeypatch.setattr(runner, "_build_causal_notebook_batches", lambda eval_ds: [["task_1_0.0"], ["task_2_0.0"]])
    monkeypatch.setattr(runner, "_generate_causal_candidates_with_vllm", fake_vllm_generate)
    monkeypatch.setattr(runner, "_load_causal_notebook_model", fake_load_model)
    monkeypatch.setattr(runner, "_load_causal_notebook_tokenizer", fake_load_tokenizer)
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runner.torch.cuda, "get_device_name", lambda index=0: "Fake GPU")
    monkeypatch.setattr(runner.torch.cuda, "get_device_capability", lambda index=0: (7, 5))
    monkeypatch.setattr(runner.torch.cuda, "get_arch_list", lambda: ["sm_75"])
    monkeypatch.setattr(runner.torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(runner.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(runner.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(runner.torch.cuda, "max_memory_allocated", lambda: 0)

    fake_arc_loader = SimpleNamespace(
        ArcDataset=FakeDataset,
        QwenFormatter=FakeFormatter,
    )
    fake_arc_solver = SimpleNamespace(
        _resolve_input_device=lambda model: torch.device("cpu"),
        FastLanguageModel=SimpleNamespace(
            for_inference=lambda model: model,
        ),
        build_ttt_dataset=fake_build_ttt_dataset,
        QwenDataCollatorForCompletionOnlyLM=lambda tokenizer, mlm=False: object(),
    )
    monkeypatch.setattr(runner, "_import_external_modules", lambda: (fake_arc_loader, fake_arc_solver, SimpleNamespace()))

    raw_pred, metrics = runner.run_nvarc_notebook_subset(
        model_path="/tmp/model",
        all_task_data={
            "task_1": {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]},
            "task_2": {"train": [{"input": [[3]], "output": [[3]]}], "test": [{"input": [[4]]}]},
        },
        selected_keys=["task_1", "task_2"],
        settings={
            "general": {"model_type": "causal_lm", "ttt_enabled": False},
            "inference": {
                "nvarc_notebook_global_inference_backend": "vllm",
                "nvarc_notebook_rerank_enabled": False,
            },
        },
        run_id="testrun",
        run_num=0,
        end_time=10**12,
    )

    assert set(raw_pred) == {"task_1", "task_2"}
    assert call_log["vllm_calls"] == 1
    assert call_log["load_calls"] == 0
    assert metrics["nvarc_notebook_runner"]["per_task"]["task_1"]["train_rows"] == 0
    assert metrics["nvarc_notebook_runner"]["per_task"]["task_1"]["train_steps"] == 0


def test_causal_notebook_runner_vllm_can_skip_notebook_rerank(monkeypatch, tmp_path):
    import src.modules.nvarc_notebook_runner as runner
    torch_module = __import__("torch")
    torch_module = __import__("torch")

    class FakeTokenizer:
        eos_token_id = 15

        def decode(self, token_ids):
            return "12\n34"

        def encode(self, text, *args, **kwargs):
            return [15]

    class FakeModel:
        def __init__(self):
            self.saved = []

        def save_pretrained(self, path):
            self.saved.append(path)

    class FakeFormatter:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def max_new_tokens(self):
            return 16

        def convert_tokens_to_array(self, token_ids):
            return np.asarray([[1, 2], [3, 4]], dtype=int)

    class FakeDataset:
        def __init__(self, task_keys, split=False, queries=None, replies=None, train_keys=None):
            self.task_keys = list(task_keys)
            self._split = split
            self._train_keys = list(train_keys or [])
            if split:
                self.keys = [f"{key}_0.{idx}" for key in self.task_keys for idx in range(1)]
            else:
                self.keys = list(self.task_keys)
            self.queries = queries or {
                (f"{key}_0" if split else key): {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]}
                for key in self.task_keys
            }
            self.replies = replies or {}

        @classmethod
        def from_file(cls, path):
            payload = __import__("json").loads(Path(path).read_text())
            return cls(payload.keys())

        def augment(self, **kwargs):
            return self

        def cut_to_len(self, **kwargs):
            return self

        def split_multi_replies(self):
            return FakeDataset(self.task_keys, split=True)

        def as_list(self, formatter):
            if self.replies:
                return [{"input": f"prompt:{key}", "reply": "12\n34"} for key in self.keys]
            return [{"text": f"train:{key}"} for key in self.keys]

        def get(self, subkey, formatter):
            return {"input": f"prompt:{subkey}"}

        def invert_mod(self, array, subkey, inv_perm=True):
            return np.asarray(array, dtype=int)

    class FakeTrainer:
        def __init__(self, **kwargs):
            self.accelerator = SimpleNamespace(unwrap_model=lambda model, keep_fp32_wrapper=False: model)

        def train(self):
            return SimpleNamespace(global_step=3, training_loss=0.5)

    class FakeDatasetModule:
        @staticmethod
        def from_list(rows):
            return rows

    call_log = {"load_model_calls": 0, "calc_scores_calls": 0}

    def fake_load_model(**kwargs):
        call_log["load_model_calls"] += 1
        return FakeModel(), FakeTokenizer()

    def fake_build_ttt_dataset(dataset):
        return FakeDataset(dataset.task_keys, train_keys=["task_1.ttt0", "task_2.ttt0"])

    def fake_build_batches(eval_ds):
        return [["task_1_0.0"], ["task_2_0.0"]]

    def fake_vllm_generate(**kwargs):
        return [[(0.25, [1, 2, 15])] for _ in kwargs["prompts"]]

    def fake_decode_output_dir(**kwargs):
        return (
            {
                "task_1": [{"texts": ["12\n34"]}],
                "task_2": [{"texts": ["12\n34"]}],
            },
            {"decoded_store_files": ["task_1_0.0", "task_2_0.0"]},
        )

    monkeypatch.setattr(runner, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "vllm" else None)
    monkeypatch.setattr(runner, "_decode_output_dir", fake_decode_output_dir)
    monkeypatch.setattr(runner, "_build_causal_notebook_batches", fake_build_batches)
    monkeypatch.setattr(runner, "_generate_causal_candidates_with_vllm", fake_vllm_generate)
    monkeypatch.setattr(runner, "_load_causal_notebook_model", fake_load_model)
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runner.torch.cuda, "get_device_name", lambda index=0: "Fake GPU")
    monkeypatch.setattr(runner.torch.cuda, "get_device_capability", lambda index=0: (7, 5))
    monkeypatch.setattr(runner.torch.cuda, "get_arch_list", lambda: ["sm_75"])
    monkeypatch.setattr(runner.torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(runner.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(runner.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(runner.torch.cuda, "max_memory_allocated", lambda: 0)

    fake_arc_loader = SimpleNamespace(
        ArcDataset=FakeDataset,
        QwenFormatter=FakeFormatter,
    )
    fake_arc_solver = SimpleNamespace(
        _resolve_input_device=lambda model: torch.device("cpu"),
        FastLanguageModel=SimpleNamespace(
            get_peft_model=lambda model, **kwargs: model,
            for_training=lambda model: model,
            for_inference=lambda model: model,
        ),
        get_peft_model_state_dict=lambda model, adapter_name="default": {"adapter": torch_module.tensor([1.0])},
        set_peft_model_state_dict=lambda model, weights, adapter_name="default": None,
        QwenDataCollatorForCompletionOnlyLM=lambda tokenizer, mlm=False: object(),
        build_ttt_dataset=fake_build_ttt_dataset,
        UnslothFixedTrainer=FakeTrainer,
        UnslothTrainingArguments=lambda **kwargs: kwargs,
        Dataset=FakeDatasetModule,
        calc_scores=lambda queries, answers, tokenizer, model: call_log.__setitem__("calc_scores_calls", call_log["calc_scores_calls"] + len(queries)) or [0.5 for _ in queries],
    )
    monkeypatch.setattr(runner, "_import_external_modules", lambda: (fake_arc_loader, fake_arc_solver, SimpleNamespace()))

    raw_pred, metrics = runner.run_nvarc_notebook_subset(
        model_path="/tmp/model",
        all_task_data={
            "task_1": {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]},
            "task_2": {"train": [{"input": [[3]], "output": [[3]]}], "test": [{"input": [[4]]}]},
        },
        selected_keys=["task_1", "task_2"],
        settings={
            "general": {"model_type": "causal_lm"},
            "inference": {
                "nvarc_notebook_global_inference_backend": "vllm",
                "nvarc_notebook_rerank_enabled": False,
            },
        },
        run_id="testrun",
        run_num=0,
        end_time=10**12,
    )

    assert set(raw_pred) == {"task_1", "task_2"}
    assert call_log["load_model_calls"] == 1
    assert call_log["calc_scores_calls"] == 0
    assert metrics["nvarc_notebook_runner"]["inference_backend"] == "vllm"


def test_generate_causal_candidates_with_vllm_matches_v0102_sampling_params(monkeypatch):
    import src.modules.nvarc_notebook_runner as runner

    captured = {}

    class FakeSamplingParams:
        def __init__(self, **kwargs):
            captured["sampling_kwargs"] = dict(kwargs)

    class FakeLLM:
        def __init__(self, **kwargs):
            captured["llm_kwargs"] = dict(kwargs)
            self.llm_engine = SimpleNamespace(shutdown=lambda: captured.setdefault("shutdown_calls", 0) or captured.__setitem__("shutdown_calls", captured.get("shutdown_calls", 0) + 1))

        def generate(self, prompts, sampling_params, lora_request=None):
            captured["prompts"] = list(prompts)
            captured["lora_request"] = lora_request
            return [
                SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 2], cumulative_logprob=-0.5)])
                for _ in prompts
            ]

    class FakeLoRARequest:
        def __init__(self, name, adapter_id, path):
            captured["lora_args"] = (name, adapter_id, path)

    fake_vllm = SimpleNamespace(LLM=FakeLLM, SamplingParams=FakeSamplingParams)
    fake_vllm_lora_request = SimpleNamespace(LoRARequest=FakeLoRARequest)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", fake_vllm_lora_request)
    monkeypatch.setenv("NVARC_VLLM_USE_SUBPROCESS", "0")
    monkeypatch.setenv("NVARC_VLLM_TENSOR_PARALLEL_SIZE", "1")
    monkeypatch.setenv("NVARC_VLLM_GPU_MEMORY_UTILIZATION", "0.85")
    monkeypatch.delenv("NVARC_VLLM_TEMPERATURE", raising=False)
    monkeypatch.setenv("NVARC_VLLM_MULTI_CANDIDATE_TEMPERATURE", "0.8")

    adapter_path = Path("/tmp/adapter")
    adapter_path.mkdir(parents=True, exist_ok=True)
    (adapter_path / "adapter_config.json").write_text('{"r": 64}')
    tokenizer = SimpleNamespace(eos_token_id=15)
    outputs = runner._generate_causal_candidates_with_vllm(
        model_path="/tmp/model",
        adapter_path=adapter_path,
        tokenizer=tokenizer,
        prompts=["prompt-a", "prompt-b"],
        num_return_sequences=2,
        max_new_tokens=8,
        max_model_len=4096,
    )

    assert len(outputs) == 2
    assert captured["sampling_kwargs"]["n"] == 2
    assert captured["sampling_kwargs"]["temperature"] == 0.8
    assert captured["sampling_kwargs"]["max_tokens"] == 8
    assert captured["sampling_kwargs"]["skip_special_tokens"] is False
    assert "use_beam_search" not in captured["sampling_kwargs"]
    assert "best_of" not in captured["sampling_kwargs"]
    assert captured["llm_kwargs"]["max_lora_rank"] == 64
    assert captured["lora_args"] == ("nvarc_ttt_adapter", 1, "/tmp/adapter")


def test_generate_causal_candidates_with_vllm_applies_tokenizer_patch(monkeypatch):
    import src.modules.nvarc_notebook_runner as runner

    captured = {"patch_sources": []}

    class FakeSamplingParams:
        def __init__(self, **kwargs):
            captured["sampling_kwargs"] = dict(kwargs)

    class FakeLLM:
        def __init__(self, **kwargs):
            self.llm_engine = SimpleNamespace(shutdown=lambda: None)

        def generate(self, prompts, sampling_params, lora_request=None):
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1], cumulative_logprob=-0.1)])]

    monkeypatch.setattr(
        runner,
        "apply_tokenizer_specials_compat_patch",
        lambda source=None: captured["patch_sources"].append(source) or True,
    )
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=FakeLLM, SamplingParams=FakeSamplingParams))
    monkeypatch.setenv("NVARC_VLLM_USE_SUBPROCESS", "0")

    outputs = runner._generate_causal_candidates_with_vllm(
        model_path="/tmp/model",
        adapter_path=None,
        tokenizer=SimpleNamespace(eos_token_id=9),
        prompts=["prompt-a"],
        num_return_sequences=1,
        max_new_tokens=4,
        max_model_len=128,
    )

    assert outputs == [[(0.1, [1, 9])]]
    assert captured["patch_sources"] == ["nvarc_notebook_runner.inprocess_vllm"]


def test_generate_causal_candidates_with_vllm_subprocess_applies_tokenizer_patch(monkeypatch):
    import src.modules.nvarc_notebook_runner as runner

    captured: dict[str, object] = {}

    def fake_run(args, capture_output, text, env):
        captured["args"] = list(args)
        captured["env"] = dict(env)
        output_path = Path(args[4])
        output_path.write_text("[[[0.25, [4, 5, 9]]]]")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    outputs = runner._generate_causal_candidates_with_vllm_subprocess(
        model_path="/tmp/model",
        adapter_path=None,
        prompts=["prompt-a"],
        eos_token_id=9,
        num_return_sequences=1,
        max_new_tokens=4,
        max_model_len=128,
    )

    script = str(captured["args"][2])
    assert "apply_tokenizer_specials_compat_patch" in script
    assert "nvarc_notebook_runner.subprocess_vllm" in script
    assert outputs == [[(0.25, [4, 5, 9])]]


def test_resolve_vllm_runtime_settings_forces_single_gpu_on_pre_ampere(monkeypatch):
    import src.modules.nvarc_notebook_runner as runner

    monkeypatch.setenv("NVARC_VLLM_TENSOR_PARALLEL_SIZE", "2")
    monkeypatch.setenv("NVARC_VLLM_GPU_MEMORY_UTILIZATION", "0.90")
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runner.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(runner.torch.cuda, "get_device_capability", lambda index=0: (7, 5))

    runtime_settings = _resolve_vllm_runtime_settings()

    assert runtime_settings["tensor_parallel_size"] == 1
    assert runtime_settings["gpu_memory_utilization"] == 0.90


def test_generate_causal_candidates_with_vllm_inprocess_honors_prompt_batches(monkeypatch):
    import src.modules.nvarc_notebook_runner as runner

    captured = {"generate_calls": []}

    class FakeSamplingParams:
        def __init__(self, **kwargs):
            captured["sampling_kwargs"] = dict(kwargs)

    class FakeLLM:
        def __init__(self, **kwargs):
            captured["llm_kwargs"] = dict(kwargs)
            self.llm_engine = SimpleNamespace(shutdown=lambda: None)

        def generate(self, prompts, sampling_params, lora_request=None):
            captured["generate_calls"].append(list(prompts))
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1], cumulative_logprob=-0.1)]) for _ in prompts]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=FakeLLM, SamplingParams=FakeSamplingParams))
    monkeypatch.setenv("NVARC_VLLM_USE_SUBPROCESS", "0")

    outputs = runner._generate_causal_candidates_with_vllm(
        model_path="/tmp/model",
        adapter_path=None,
        prompts=["prompt-a", "prompt-b", "prompt-c"],
        prompt_batches=[["prompt-a", "prompt-b"], ["prompt-c"]],
        tokenizer=SimpleNamespace(eos_token_id=9),
        num_return_sequences=1,
        max_new_tokens=4,
        max_model_len=128,
    )

    assert captured["generate_calls"] == [["prompt-a", "prompt-b"], ["prompt-c"]]
    assert outputs == [[(0.1, [1, 9])], [(0.1, [1, 9])], [(0.1, [1, 9])]]


def test_generate_causal_candidates_with_vllm_prefers_subprocess(monkeypatch):
    import src.modules.nvarc_notebook_runner as runner

    class FakeTokenizer:
        eos_token_id = 17

    calls = {"subprocess": 0, "inprocess": 0}

    def fake_inprocess(**kwargs):
        calls["inprocess"] += 1
        return [[(0.5, [1, 2, 17])]]

    def fake_subprocess(**kwargs):
        calls["subprocess"] += 1
        assert kwargs["eos_token_id"] == 17
        return [[(0.25, [3, 4, 17])]]

    monkeypatch.delenv("NVARC_VLLM_USE_SUBPROCESS", raising=False)
    monkeypatch.setattr(runner, "_generate_causal_candidates_with_vllm_inprocess", fake_inprocess)
    monkeypatch.setattr(runner, "_generate_causal_candidates_with_vllm_subprocess", fake_subprocess)

    outputs = runner._generate_causal_candidates_with_vllm(
        model_path="/tmp/model",
        adapter_path=None,
        prompts=["hello"],
        tokenizer=FakeTokenizer(),
        num_return_sequences=1,
        max_new_tokens=4,
        max_model_len=64,
    )

    assert outputs == [[(0.25, [3, 4, 17])]]
    assert calls["subprocess"] == 1
    assert calls["inprocess"] == 0


def test_generate_causal_candidates_with_vllm_falls_back_to_subprocess(monkeypatch):
    import src.modules.nvarc_notebook_runner as runner

    class FakeTokenizer:
        eos_token_id = 17

    def fail_inprocess(**kwargs):
        raise RuntimeError("undefined symbol: test")

    def fake_subprocess(**kwargs):
        assert kwargs["eos_token_id"] == 17
        return [[(0.25, [1, 2, 17])]]

    monkeypatch.setattr(runner, "_generate_causal_candidates_with_vllm_inprocess", fail_inprocess)
    monkeypatch.setattr(runner, "_generate_causal_candidates_with_vllm_subprocess", fake_subprocess)
    monkeypatch.setenv("NVARC_VLLM_USE_SUBPROCESS", "0")

    outputs = runner._generate_causal_candidates_with_vllm(
        model_path="/tmp/model",
        adapter_path=None,
        prompts=["hello"],
        tokenizer=FakeTokenizer(),
        num_return_sequences=1,
        max_new_tokens=4,
        max_model_len=64,
    )

    assert outputs == [[(0.25, [1, 2, 17])]]


def test_score_causal_notebook_candidates_batched_retries_smaller_batch_after_oom(monkeypatch):
    import src.modules.nvarc_notebook_runner as runner

    class FakeAugDataset:
        def __init__(self, rows):
            self._rows = list(rows)

        def augment(self, **kwargs):
            return self

        def cut_to_len(self, **kwargs):
            return self

        def as_list(self, formatter):
            return list(self._rows)

    class FakeArcLoader:
        @staticmethod
        def ArcDataset(**kwargs):
            return FakeAugDataset(
                [
                    {"input": "q1", "reply": "a1"},
                    {"input": "q2", "reply": "a2"},
                    {"input": "q3", "reply": "a3"},
                    {"input": "q4", "reply": "a4"},
                ]
            )

    call_sizes: list[int] = []

    class FakeArcSolver:
        @staticmethod
        def calc_scores(queries, answers, tokenizer, model):
            call_sizes.append(len(queries))
            if len(queries) > 2:
                raise RuntimeError("CUDA out of memory. simulated oom")
            return [0.5 for _ in queries]

    monkeypatch.setattr(runner.gc, "collect", lambda: 0)
    monkeypatch.setattr(runner.torch.cuda, "empty_cache", lambda: None)

    scored = runner._score_causal_notebook_candidates_batched(
        arc_loader=FakeArcLoader,
        arc_solver=FakeArcSolver,
        formatter=object(),
        tokenizer=object(),
        model=object(),
        requests=[
            {
                "grid_key": ("task_1_0", ((1,),)),
                "base_key": "task_1_0",
                "base_task": {"train": [], "test": []},
                "solution_grid": [[1]],
            }
        ],
        max_input_length=128,
        aug_limit=4,
        score_batch_size=4,
    )

    assert call_sizes == [4, 2, 2]
    assert scored[("task_1_0", ((1,),))] == [0.5, 0.5, 0.5, 0.5]


def test_normalize_global_inference_backend_falls_back_when_vllm_missing(monkeypatch):
    import importlib.util
    import src.modules.nvarc_notebook_runner as runner

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "vllm" else object())

    backend = runner._normalize_global_inference_backend("vllm", (7, 5))

    assert backend == "unsloth"


def test_decode_output_dir_uses_beam_only_selector_when_rerank_disabled(tmp_path):
    import src.modules.nvarc_notebook_runner as runner

    def score_kgmon(guesses):
        return guesses

    def score_beam_only_probmul_3(guesses):
        return guesses

    class FakeDataset:
        def __init__(self, keys):
            self.keys = list(keys)

        @classmethod
        def from_file(cls, path, keys=None):
            return cls(keys or ["task_1"])

        def split_multi_replies(self):
            return self

    class FakeDecoder:
        def __init__(self, dataset, n_guesses):
            self.dataset = dataset
            self.n_guesses = n_guesses
            self.decoded_results = {"task_1_0": {"task_1_0.out0": {"solution": np.asarray([[1]])}}}
            self.selection_name = None

        def load_decoded_results(self, store, run_name=""):
            return None

        def run_selection_algo(self, selection_algorithm=None):
            self.selection_name = getattr(selection_algorithm, "__name__", None)
            return {"task_1_0": [np.asarray([[1]])]}

    fake_decoder_instance = {}

    def decoder_factory(dataset, n_guesses):
        inst = FakeDecoder(dataset, n_guesses)
        fake_decoder_instance["decoder"] = inst
        return inst

    output_dir = tmp_path / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    with bz2.BZ2File(output_dir / "task_1_0", "wb") as fh:
        pickle.dump([{"beam_score": 0.1, "score_aug": [], "solution": np.asarray([[1]])}], fh)

    raw_pred, metrics = runner._decode_output_dir(
        arc_loader=SimpleNamespace(ArcDataset=FakeDataset),
        arc_decoder=SimpleNamespace(
            ArcDecoder=decoder_factory,
            selection_algorithms=[score_beam_only_probmul_3, score_kgmon],
            score_kgmon=score_kgmon,
            score_beam_only_probmul_3=score_beam_only_probmul_3,
        ),
        output_dir=output_dir,
        subset_path=tmp_path / "subset.json",
        selected_keys=["task_1"],
        settings={
            "inference": {
                "nvarc_notebook_rerank_enabled": False,
            }
        },
        result_key_map={"task_1_0": "task_1"},
    )

    assert "task_1" in raw_pred
    assert fake_decoder_instance["decoder"].selection_name == "score_beam_only_probmul_3"


def test_seq2seq_notebook_runner_keeps_timeout_for_group_size_one(monkeypatch, tmp_path):
    import src.modules.nvarc_notebook_runner as runner

    monkeypatch.setenv("NVARC_ALLOW_SEQ2SEQ_CPU", "1")

    class FakeTokenizer:
        pad_token_id = None
        eos_token_id = 1
        eos_token = "</s>"
        pad_token = None

        @classmethod
        def from_pretrained(cls, model_path, trust_remote_code=True):
            return cls()

    class FakeModel:
        def __init__(self):
            self.config = SimpleNamespace(use_cache=True)

        @classmethod
        def from_pretrained(cls, model_path, trust_remote_code=True):
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def state_dict(self):
            return {}

        def load_state_dict(self, state_dict, strict=True):
            return None

    class FakeDataset:
        def __init__(self, keys):
            self.task_keys = list(keys)
            self.keys = [f"{key}_0.0" for key in self.task_keys]
            self.queries = {f"{key}_0": {"task": key} for key in self.task_keys}

        @classmethod
        def from_file(cls, path):
            payload = __import__("json").loads(Path(path).read_text())
            return cls(payload.keys())

        def augment(self, **kwargs):
            return self

        def cut_to_len(self, **kwargs):
            return self

        def split_multi_replies(self):
            return self

        def get(self, subkey, formatter):
            return {"input": f"prompt:{subkey}"}

        def invert_mod(self, array, subkey, inv_perm=True):
            return array

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=FakeTokenizer,
            PreTrainedTokenizerFast=FakeTokenizer,
            AutoModelForSeq2SeqLM=FakeModel,
            AutoConfig=FakeModel,
        ),
    )
    monkeypatch.setattr(
        runner,
        "_import_external_loader_decoder",
        lambda: (SimpleNamespace(ArcDataset=FakeDataset), SimpleNamespace()),
    )
    monkeypatch.setattr(runner, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(runner, "_build_seq2seq_ttt_dataset", lambda dataset: dataset)
    monkeypatch.setattr(
        runner,
        "_prepare_seq2seq_rows",
        lambda dataset, formatter, tokenizer, **kwargs: [{"prompt": "prompt-a", "correct_answer": "answer-a"}],
    )
    monkeypatch.setattr(
        runner,
        "_train_seq2seq_for_puzzle",
        lambda **kwargs: {"train_rows": 1, "train_steps": 1, "loss_mean": 0.1},
    )
    monkeypatch.setattr(runner, "_build_seq2seq_batches", lambda eval_ds: [["task_1_0.0"]])
    monkeypatch.setattr(runner, "_generate_seq2seq_candidates", lambda **kwargs: [[(0.5, "12\n34")]])
    monkeypatch.setattr(runner, "_score_seq2seq_notebook_candidate", lambda **kwargs: [0.75])
    monkeypatch.setattr(runner, "_decode_output_dir", lambda **kwargs: ({}, {"decoded_store_files": []}))

    raw_pred, metrics = run_nvarc_notebook_subset(
        model_path="/tmp/model",
        all_task_data={
            "task_1": {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]},
        },
        selected_keys=["task_1"],
        settings={
            "general": {"model_type": "seq2seq"},
            "training": {"task_group_size": 1},
            "inference": {"nvarc_notebook_puzzle_timeout": -1},
        },
        run_id="testrun",
        run_num=0,
        end_time=10**12,
    )

    assert raw_pred == {}
    assert metrics["nvarc_notebook_runner"]["timed_out"] is True
    assert metrics["nvarc_notebook_runner"]["partial_predictions_preserved"] is False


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


def test_nvarc_inference_merges_adapter_even_without_unsloth(monkeypatch):
    import src.modules.inference_worker as inference_worker

    class FakeMergedModel:
        def __init__(self):
            self.merge_calls = 0

        def merge_and_unload(self):
            self.merge_calls += 1
            return "merged-model"

    fake_model = FakeMergedModel()

    class FakePeftModel:
        @staticmethod
        def from_pretrained(model, adapter_path, is_trainable=False):
            assert adapter_path == "/tmp/adapter"
            assert is_trainable is False
            return fake_model

    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=FakePeftModel))

    loader = object.__new__(_ModelLoader)
    loader._adapter_path = "/tmp/adapter"
    loader._using_unsloth = False
    loader.general_settings = {"prompt_format": "nvarc_chat"}

    merged = inference_worker._ModelLoader._attach_lora_adapter_if_needed(loader, model=object())

    assert merged == "merged-model"
    assert fake_model.merge_calls == 1
    assert loader._using_unsloth is False


def test_nvarc_inference_keeps_adapter_unmerged_with_unsloth(monkeypatch):
    import src.modules.inference_worker as inference_worker

    class FakeMergedModel:
        def __init__(self):
            self.merge_calls = 0

        def merge_and_unload(self):
            self.merge_calls += 1
            return "merged-model"

    fake_model = FakeMergedModel()

    class FakePeftModel:
        @staticmethod
        def from_pretrained(model, adapter_path, is_trainable=False):
            assert adapter_path == "/tmp/adapter"
            assert is_trainable is False
            return fake_model

    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=FakePeftModel))

    loader = object.__new__(_ModelLoader)
    loader._adapter_path = "/tmp/adapter"
    loader._using_unsloth = True
    loader.general_settings = {"prompt_format": "nvarc_chat"}

    merged = inference_worker._ModelLoader._attach_lora_adapter_if_needed(loader, model=object())

    assert merged is fake_model
    assert fake_model.merge_calls == 0
    assert loader._using_unsloth is True


@pytest.mark.parametrize(
    ("worker_error", "expected_timed_out"),
    [
        (TimeoutError("simulated timeout"), True),
        (RuntimeError("CUDA out of memory. simulated oom"), False),
    ],
)
def test_nvarc_notebook_runner_preserves_partial_predictions_on_worker_error(
    monkeypatch,
    tmp_path,
    worker_error,
    expected_timed_out,
):
    class FakeDataset:
        def __init__(self, keys):
            self.keys = list(keys)

        @classmethod
        def from_file(cls, path, keys=None):
            if keys is None:
                import json

                payload = json.loads(Path(path).read_text())
                keys = list(payload.keys())
            return cls(keys)

        def split_multi_replies(self):
            return self

    class FakeDecoder:
        def __init__(self, dataset, n_guesses):
            self.dataset = dataset
            self.n_guesses = n_guesses
            self.decoded_results = {}

        def load_decoded_results(self, store, run_name=""):
            for path in Path(store).iterdir():
                if not path.is_file():
                    continue
                with bz2.BZ2File(path, "rb") as fh:
                    outputs = pickle.load(fh)
                self.decoded_results[path.name] = {
                    f"{path.name}{run_name}.out{i}": sample for i, sample in enumerate(outputs)
                }

        def run_selection_algo(self, selection_algorithm=None):
            return {
                key: [sample["solution"].tolist() for sample in samples.values()]
                for key, samples in self.decoded_results.items()
            }

    def fake_worker(rank, queue, end_time):
        output_dir = Path(os.environ["NVARC_OUTPUT_DIR"])
        payload = [
            {
                "beam_score": 0.1,
                "score_aug": [0.2, 0.3],
                "solution": __import__("numpy").array([[1, 2], [3, 4]]),
            }
        ]
        with bz2.BZ2File(output_dir / "task_1_0", "wb") as fh:
            pickle.dump(payload, fh)
        raise worker_error

    import os
    import src.modules.nvarc_notebook_runner as runner

    monkeypatch.setattr(
        runner,
        "_import_external_modules",
        lambda: (
            SimpleNamespace(ArcDataset=FakeDataset),
            SimpleNamespace(worker=fake_worker),
            SimpleNamespace(ArcDecoder=FakeDecoder, selection_algorithms=[], score_kgmon=lambda guesses: guesses),
        ),
    )
    monkeypatch.setattr(runner, "_repo_root", lambda: tmp_path)

    all_task_data = {"task_1": {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]}}
    raw_pred, metrics = run_nvarc_notebook_subset(
        model_path="/tmp/model",
        all_task_data=all_task_data,
        selected_keys=["task_1"],
        settings={"inference": {"nvarc_notebook_num_guesses": 2}},
        run_id="testrun",
        run_num=0,
        end_time=10**12,
    )

    assert "task_1_0" in raw_pred
    assert raw_pred["task_1_0"][0]["texts"][0] == "12\n34"
    assert metrics["nvarc_notebook_runner"]["timed_out"] is expected_timed_out
    assert metrics["nvarc_notebook_runner"]["partial_predictions_preserved"] is True


def test_diffusionblocks_block_local_settings_respects_explicit_disabled():
    import src.modules.nvarc_notebook_runner as runner

    training_settings = {
        "diffusionblocks": {
            "mode": "block_local_lora",
            "block_local": {"enabled": False, "block_index": -1},
        }
    }
    assert runner._diffusionblocks_block_local_settings(training_settings) == {"enabled": False}

    enabled_settings = {
        "diffusionblocks": {
            "mode": "block_local_lora",
            "block_local": {"enabled": True, "block_index": -1, "num_blocks": 4},
        }
    }
    resolved = runner._diffusionblocks_block_local_settings(enabled_settings)
    assert resolved["enabled"] is True
    assert resolved["block_index"] == -1

    list_enabled_settings = {
        "diffusionblocks": {
            "mode": "block_local_lora",
            "block_local": {"enabled": [True], "block_index": [-1], "num_blocks": 4},
        }
    }
    list_resolved = runner._diffusionblocks_block_local_settings(list_enabled_settings)
    assert list_resolved["enabled"] is True
    assert list_resolved["block_index"] == -1


def test_diffusionblocks_block_local_settings_list_false_still_disabled():
    import src.modules.nvarc_notebook_runner as runner

    training_settings = {
        "diffusionblocks": {
            "mode": "block_local_lora",
            "block_local": {"enabled": [False], "block_index": [-1]},
        }
    }
    assert runner._diffusionblocks_block_local_settings(training_settings) == {"enabled": False}


def test_block_local_peft_layer_indices_use_active_block_only():
    import src.modules.nvarc_notebook_runner as runner

    training_settings = {
        "diffusionblocks": {
            "mode": "block_local_lora",
            "num_blocks": 4,
            "block_local": {"enabled": True, "block_index": -1, "num_blocks": 4},
        }
    }
    block_index, block_count, start_layer, end_layer, layer_indices = runner._block_local_layer_indices(
        training_settings
    )
    assert block_index == 3
    assert block_count == 4
    assert start_layer == 21
    assert end_layer == 28
    assert layer_indices == list(range(21, 28))


def test_patch_legacy_solver_train_batch_size_overrides_make_train_args():
    import src.modules.nvarc_notebook_runner as runner

    arc_solver = SimpleNamespace(make_train_args=lambda: {"per_device_train_batch_size": 1})
    runner._patch_legacy_solver_train_batch_size(
        arc_solver,
        {"train_batch_size": 4},
    )
    assert arc_solver.make_train_args()["per_device_train_batch_size"] == 4


def test_patch_legacy_solver_skips_block_local_when_disabled(capsys):
    import src.modules.nvarc_notebook_runner as runner

    arc_solver = SimpleNamespace(
        make_peft_params=lambda: {"target_modules": ["q_proj"]},
        FastLanguageModel=SimpleNamespace(get_peft_model=lambda model, **kwargs: model),
        UnslothFixedTrainer=object,
    )
    training_settings = {
        "diffusionblocks": {
            "mode": "block_local_lora",
            "block_local": {"enabled": False},
        }
    }
    runner._patch_legacy_solver_diffusionblocks_block_local(arc_solver, training_settings)
    assert "[legacy_worker] patched make_peft_params" not in capsys.readouterr().out
