from __future__ import annotations

import importlib

import pytest


_SENTINEL = object()


@pytest.fixture
def reload_models(monkeypatch):
    def _loader(value=_SENTINEL):
        if value is _SENTINEL:
            monkeypatch.delenv("MODEL_CONFIG_MODULES", raising=False)
        else:
            monkeypatch.setenv("MODEL_CONFIG_MODULES", value)
        import modules.config.models as models

        return importlib.reload(models)

    yield _loader

    monkeypatch.delenv("MODEL_CONFIG_MODULES", raising=False)
    import modules.config.models as models

    importlib.reload(models)


def test_default_modules_from_env(reload_models):
    models = reload_models()
    assert models.MODEL_PATHS == [
        "/kaggle/input/codet5-small",
    ]
    assert models.MODEL_CONFIG_MODULES == [
        "modules.config.model_configs.codet5_small",
    ]


def test_env_override_uses_explicit_list(reload_models):
    models = reload_models('["codet5_small", "codet5_large_v3"]')
    assert models.MODEL_PATHS == [
        "/kaggle/input/codet5-small",
        "/kaggle/input/codet5-large-v3",
    ]
    assert models.MODEL_CONFIG_MODULES == [
        "modules.config.model_configs.codet5_small",
        "modules.config.model_configs.codet5_large_v3",
    ]


def test_custom_modules_from_modelslib_split(reload_models):
    modules = '["t5gemma_2b", "arc_lt5_xl_mod", "arc_codet5_large_ar_refine"]'
    models = reload_models(modules)
    assert models.MODEL_PATHS == [
        "google/t5gemma-2b-2b-ul2-it",
        "/mnt/models/jack-arc/arc-lt5-xl-mod/arc-lt5-xl-mod",
        "/mnt/models/jack-arc/arc-codet5-large-ar-refine",
    ]
    assert models.MODEL_CONFIG_MODULES == [
        "modules.config.model_configs.t5gemma_2b",
        "modules.config.model_configs.arc_lt5_xl_mod",
        "modules.config.model_configs.arc_codet5_large_ar_refine",
    ]
    assert models.MODEL_CONFIG_SOURCES["google/t5gemma-2b-2b-ul2-it"] == "modules.config.model_configs.t5gemma_2b"
