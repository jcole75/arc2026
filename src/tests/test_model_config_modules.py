from __future__ import annotations

import sys
import pathlib
import pytest


_SENTINEL = object()


@pytest.fixture
def reload_models(monkeypatch):
    # Mock Path.exists to prevent reading the local .env file
    orig_exists = pathlib.Path.exists

    def mock_exists(self):
        if self.name == ".env":
            return False
        return orig_exists(self)

    monkeypatch.setattr(pathlib.Path, "exists", mock_exists)

    def _loader(value=_SENTINEL, env_overrides=None):
        # Clear sys.modules cache to force fresh configuration imports
        for key in list(sys.modules.keys()):
            if "modules.config" in key:
                sys.modules.pop(key, None)

        if env_overrides:
            for k, v in env_overrides.items():
                monkeypatch.setenv(k, v)
        else:
            monkeypatch.delenv("CODET5_SMALL_MODEL_PATH", raising=False)

        if value is _SENTINEL:
            monkeypatch.delenv("MODEL_CONFIG_MODULES", raising=False)
        else:
            monkeypatch.setenv("MODEL_CONFIG_MODULES", value)

        import src.modules.config.models as models
        return models

    yield _loader

    # Cleanup sys.modules cache
    for key in list(sys.modules.keys()):
        if "modules.config" in key:
            sys.modules.pop(key, None)

    monkeypatch.delenv("MODEL_CONFIG_MODULES", raising=False)
    monkeypatch.delenv("CODET5_SMALL_MODEL_PATH", raising=False)


def test_default_modules_from_env(reload_models, monkeypatch):
    monkeypatch.delenv("CODET5_SMALL_MODEL_PATH", raising=False)
    models = reload_models()
    assert models.MODEL_PATHS == [
        "mindware/arc-codet5-660m",
    ]
    assert models.MODEL_CONFIG_MODULES == [
        "src.modules.config.model_configs.codet5_660m_arcmega",
    ]


def test_env_override_uses_explicit_list(reload_models, monkeypatch):
    models = reload_models(
        '["codet5_small", "codet5_large_v3"]',
        env_overrides={"CODET5_SMALL_MODEL_PATH": "/kaggle/input/codet5-small"}
    )
    assert models.MODEL_PATHS == [
        "/kaggle/input/codet5-small",
        "/kaggle/input/codet5-large-v3",
    ]
    assert models.MODEL_CONFIG_MODULES == [
        "src.modules.config.model_configs.codet5_small",
        "src.modules.config.model_configs.codet5_large_v3",
    ]


def test_custom_modules_from_modelslib_split(reload_models):
    modules = '["codet5_large_v2", "codet5_large_v3", "codet5_large_ar_refine"]'
    models = reload_models(modules)
    assert models.MODEL_PATHS == [
        "/kaggle/input/codet5-large-v2",
        "/kaggle/input/codet5-large-v3",
        "/mnt/models/jack-arc/arc-codet5-large-ar-refine",
    ]
    assert models.MODEL_CONFIG_MODULES == [
        "src.modules.config.model_configs.codet5_large_v2",
        "src.modules.config.model_configs.codet5_large_v3",
        "src.modules.config.model_configs.codet5_large_ar_refine",
    ]
    assert models.MODEL_CONFIG_SOURCES["/kaggle/input/codet5-large-v2"] == "src.modules.config.model_configs.codet5_large_v2"
