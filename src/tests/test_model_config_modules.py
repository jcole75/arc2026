from __future__ import annotations

import importlib

import pytest


_SENTINEL = object()


@pytest.fixture
def reload_models(monkeypatch):
    def _loader(value=_SENTINEL):
        if value is _SENTINEL:
            monkeypatch.delenv('MODEL_CONFIG_MODULES', raising=False)
        else:
            monkeypatch.setenv('MODEL_CONFIG_MODULES', value)
        import modules.config.models as models
        return importlib.reload(models)

    yield _loader

    monkeypatch.delenv('MODEL_CONFIG_MODULES', raising=False)
    import modules.config.models as models
    importlib.reload(models)


def test_default_modules_from_env(reload_models):
    models = reload_models()
    assert models.MODEL_PATHS == [
        '/kaggle/input/codet5-small',
    ]
    assert models.MODEL_CONFIG_MODULES == [
        'modules.config.model_configs.codet5_small',
    ]


def test_env_override_uses_explicit_list(reload_models):
    models = reload_models('["codet5_small", "codet5_large_v3"]')
    assert models.MODEL_PATHS == [
        '/kaggle/input/codet5-small',
        '/kaggle/input/codet5-large-v3',
    ]
    assert models.MODEL_CONFIG_MODULES == [
        'modules.config.model_configs.codet5_small',
        'modules.config.model_configs.codet5_large_v3',
    ]
