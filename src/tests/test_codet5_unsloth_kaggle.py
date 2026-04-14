from __future__ import annotations

import importlib


def test_codet5_unsloth_config_defaults_to_unsloth_backend(monkeypatch):
    monkeypatch.delenv("ARC_FAST_BACKEND", raising=False)
    monkeypatch.setenv("ARC_UNSLOTH_TEMP", "/tmp/arc_unsloth_test")

    module = importlib.import_module("src.modules.config.model_configs.codet5_large_unsloth")
    module = importlib.reload(module)

    general_cfg = module.MODEL_CONFIG["general"]
    assert general_cfg["fast_backend"] == "unsloth"
    assert general_cfg["unsloth"]["temporary_location"] == "/tmp/arc_unsloth_test"


def test_codet5_unsloth_config_uses_p100_safe_precision_on_kaggle(monkeypatch):
    import src.modules.config.env as env_mod

    monkeypatch.setattr(env_mod, "IS_KAGGLE", True, raising=False)
    monkeypatch.delenv("ARC_FAST_BACKEND", raising=False)
    monkeypatch.delenv("ARC_UNSLOTH_TEMP", raising=False)

    module = importlib.import_module("src.modules.config.model_configs.codet5_large_unsloth")
    module = importlib.reload(module)

    general_cfg = module.MODEL_CONFIG["general"]
    training_cfg = module.MODEL_CONFIG["training"]
    assert general_cfg["fast_backend"] == "unsloth"
    assert general_cfg["unsloth"]["temporary_location"] == "/kaggle/working/unsloth_offload"
    assert training_cfg["use_bf16"] is False
    assert training_cfg["use_fp16"] is True
