from __future__ import annotations

import importlib
import os

import pytest

from src.modules.config.paths import is_kaggle_competition_rerun, is_kaggle_test_mode_enabled
from src.modules.scoring import get_solutions_path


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
        "ARC_PUBLIC_DATA_PATH",
        "ARC_PUBLIC_TEST_DATA_PATH",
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
        "ARC_PUBLIC_DATA_PATH",
        "ARC_PUBLIC_TEST_DATA_PATH",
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


def test_configure_environment_uses_public_dataset_directory_override(monkeypatch, tmp_path):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    scripts_path = os.path.join(repo_root, "scripts")
    if scripts_path not in os.sys.path:
        os.sys.path.insert(0, scripts_path)

    for key in (
        "TEST_MODE",
        "KAGGLE_IS_COMPETITION_RERUN",
        "ARC_DATA_PATH",
        "ARC_PUBLIC_DATA_PATH",
        "ARC_PUBLIC_TEST_DATA_PATH",
        "ARC_DATA_PATH_OVERRIDE",
        "TOTAL_TIME_HOURS",
        "BUFFER_TIME_MINUTES",
    ):
        monkeypatch.delenv(key, raising=False)

    dataset_dir = tmp_path / "arc-1-5-hard-11"
    dataset_dir.mkdir()
    challenges_path = dataset_dir / "arc-agi_evaluation_challenges.json"
    challenges_path.write_text("{}")
    monkeypatch.setenv("ARC_PUBLIC_DATA_PATH", str(dataset_dir))

    bootstrap = importlib.import_module("kaggle_runtime_bootstrap")
    importlib.reload(bootstrap)

    runtime_env = bootstrap.configure_environment()

    assert runtime_env["test_mode"] == "true"
    assert runtime_env["is_competition_rerun"] is False
    assert runtime_env["data_path"] == str(challenges_path)


def test_configure_environment_ignores_public_override_for_competition_rerun(monkeypatch, tmp_path):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    scripts_path = os.path.join(repo_root, "scripts")
    if scripts_path not in os.sys.path:
        os.sys.path.insert(0, scripts_path)

    for key in (
        "TEST_MODE",
        "KAGGLE_IS_COMPETITION_RERUN",
        "ARC_DATA_PATH",
        "ARC_PUBLIC_DATA_PATH",
        "ARC_PUBLIC_TEST_DATA_PATH",
        "ARC_DATA_PATH_OVERRIDE",
        "TOTAL_TIME_HOURS",
        "BUFFER_TIME_MINUTES",
    ):
        monkeypatch.delenv(key, raising=False)

    dataset_dir = tmp_path / "public-hard11"
    dataset_dir.mkdir()
    (dataset_dir / "arc-agi_evaluation_challenges.json").write_text("{}")
    legacy_override = tmp_path / "legacy_challenges.json"
    legacy_override.write_text("{}")
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "true")
    monkeypatch.setenv("ARC_PUBLIC_DATA_PATH", str(dataset_dir))
    monkeypatch.setenv("ARC_DATA_PATH_OVERRIDE", str(legacy_override))

    bootstrap = importlib.import_module("kaggle_runtime_bootstrap")
    importlib.reload(bootstrap)

    runtime_env = bootstrap.configure_environment()

    assert runtime_env["test_mode"] == "false"
    assert runtime_env["is_competition_rerun"] is True
    assert runtime_env["data_path"].endswith("arc-agi_test_challenges.json")
    assert runtime_env["data_path"] != str(dataset_dir / "arc-agi_evaluation_challenges.json")
    assert runtime_env["data_path"] != str(legacy_override)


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


def test_solutions_path_is_fail_closed_during_competition_rerun(monkeypatch, tmp_path):
    challenges = tmp_path / "arc-agi_test_challenges.json"
    solutions = tmp_path / "arc-agi_test_solutions.json"
    challenges.write_text("{}")
    solutions.write_text("{}")
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "true")

    assert get_solutions_path(str(challenges)) is None
