from __future__ import annotations

import importlib


def test_codet5_small_native_runtime_controls(monkeypatch):
    monkeypatch.setenv("CODET5_MAX_INPUT_LENGTH", "4096")
    monkeypatch.setenv("CODET5_GROUP_BY_LENGTH", "true")
    monkeypatch.setenv("CODET5_GROUP_ITEMIZED_TEST_ITEMS", "true")
    monkeypatch.setenv("CODET5_INFERENCE_ITEMS_PER_TEST_ITEM", "200")
    monkeypatch.setenv("CODET5_REUSE_FINETUNED_BETWEEN_GROUPS", "false")

    from src.modules.config.model_configs import codet5_small

    module = importlib.reload(codet5_small)
    assert module.MODEL_CONFIG["general"]["max_input_length"] == 4096
    assert module.MODEL_CONFIG["training"]["group_by_length"] is True
    assert module.MODEL_CONFIG["training"]["group_itemized_test_items"] is True
    assert module.MODEL_CONFIG["inference"]["target_inference_items_per_test_item"] == 200
    assert module.MODEL_CONFIG["ensembling"]["reuse_finetuned_base_between_groups"] is False
