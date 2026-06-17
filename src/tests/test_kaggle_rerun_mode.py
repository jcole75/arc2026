from __future__ import annotations

import importlib
import os

import pytest

from src.modules.config.paths import is_kaggle_competition_rerun, is_kaggle_test_mode_enabled


@pytest.mark.parametrize(
    ("env", "expected_test_mode", "expected_test_split"),
    [
        ({"KAGGLE_IS_COMPETITION_RERUN": "true"}, False, True),
        ({"KAGGLE_IS_COMPETITION_RERUN": "false"}, True, False),
        ({}, True, False),
        ({"TEST_MODE": "true"}, True, False),
        ({"TEST_MODE": "false"}, False, False),
        ({"KAGGLE_IS_COMPETITION_RERUN": "false", "TEST_MODE": "false"}, True, False),
        (
            {"KAGGLE_IS_COMPETITION_RERUN": "true", "TEST_MODE": "true"},
            False,
            True,
        ),
    ],
)
def test_kaggle_test_mode_resolution(monkeypatch, env, expected_test_mode, expected_test_split):
    for key in (
        "TEST_MODE",
        "KAGGLE_IS_COMPETITION_RERUN",
        "ARC_DATA_PATH",
        "ARC_DATA_PATH_OVERRIDE",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    assert is_kaggle_test_mode_enabled() is expected_test_mode
    assert is_kaggle_competition_rerun() is expected_test_split


def test_configure_environment_defaults_to_public_eval_when_rerun_flag_missing(monkeypatch):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    scripts_path = os.path.join(repo_root, "scripts")
    if scripts_path not in os.sys.path:
        os.sys.path.insert(0, scripts_path)

    for key in (
        "TEST_MODE",
        "KAGGLE_IS_COMPETITION_RERUN",
        "ARC_DATA_PATH",
        "ARC_DATA_PATH_OVERRIDE",
        "TOTAL_TIME_HOURS",
        "BUFFER_TIME_MINUTES",
    ):
        monkeypatch.delenv(key, raising=False)

    bootstrap = importlib.import_module("kaggle_runtime_bootstrap")
    importlib.reload(bootstrap)

    runtime_env = bootstrap.configure_environment()

    assert runtime_env["test_mode"] == "true"
    assert runtime_env["is_competition_rerun"] is False
    assert runtime_env["data_path"].endswith("arc-agi_evaluation_challenges.json")


def test_maybe_enable_test_mode_defaults_to_public_eval_when_rerun_flag_missing(monkeypatch):
    import src.modules.pipeline_orchestrator as po

    for key in ("TEST_MODE", "KAGGLE_IS_COMPETITION_RERUN", "ARC_DATA_PATH"):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setattr(po.config, "IS_KAGGLE", True, raising=False)
    monkeypatch.setattr(po.config, "TEST_MODE", True, raising=False)
    monkeypatch.setattr(
        po.config,
        "DATA_PATH",
        "/kaggle/input/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json",
        raising=False,
    )
    monkeypatch.setattr(
        po.config,
        "get_data_path",
        lambda: "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json",
        raising=False,
    )

    po._maybe_enable_test_mode_via_env_or_taskid()

    assert po.config.TEST_MODE is True
    assert po.config.DATA_PATH.endswith("arc-agi_evaluation_challenges.json")
