from __future__ import annotations

from pathlib import Path

import pytest


try:
    from src.modules.nvarc_notebook_runner import (
        _nvarc_transient_adapter_cleanup_enabled,
        _validate_nvarc_no_save_training_policy,
        cleanup_nvarc_transient_adapter,
    )
except ModuleNotFoundError:  # pragma: no cover - pytest's pythonpath=src mode
    from modules.nvarc_notebook_runner import (  # type: ignore
        _nvarc_transient_adapter_cleanup_enabled,
        _validate_nvarc_no_save_training_policy,
        cleanup_nvarc_transient_adapter,
    )


def test_transient_vllm_adapter_cleanup_removes_run_owned_files(tmp_path: Path) -> None:
    artifact_root = tmp_path / "run"
    adapter_dir = artifact_root / "vllm_adapter"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter_config.json").write_text("{}")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"adapter")
    (adapter_dir / "optimizer.pt").write_bytes(b"optimizer")

    receipt = cleanup_nvarc_transient_adapter(adapter_dir, artifact_root=artifact_root)

    assert receipt["removed"] is True
    assert receipt["reason"] == "cleanup_complete"
    assert not adapter_dir.exists()


def test_transient_vllm_adapter_cleanup_preserves_global_adapter(tmp_path: Path) -> None:
    artifact_root = tmp_path / "run"
    global_adapter = tmp_path / "global_adapter"
    global_adapter.mkdir(parents=True)
    (global_adapter / "adapter_config.json").write_text("{}")

    receipt = cleanup_nvarc_transient_adapter(
        global_adapter,
        artifact_root=artifact_root,
        global_adapter_path=global_adapter,
    )

    assert receipt["preserved"] is True
    assert receipt["reason"] == "configured_global_adapter"
    assert (global_adapter / "adapter_config.json").exists()


def test_transient_vllm_adapter_cleanup_preserves_overlapping_global_path(tmp_path: Path) -> None:
    artifact_root = tmp_path / "run"
    global_adapter = artifact_root / "vllm_adapter"
    global_adapter.mkdir(parents=True)
    (global_adapter / "adapter_config.json").write_text("{}")

    receipt = cleanup_nvarc_transient_adapter(
        global_adapter,
        artifact_root=artifact_root,
        global_adapter_path=global_adapter,
    )

    assert receipt["preserved"] is True
    assert receipt["reason"] == "configured_global_adapter"
    assert (global_adapter / "adapter_config.json").exists()


def test_transient_vllm_adapter_cleanup_refuses_unexpected_path(tmp_path: Path) -> None:
    artifact_root = tmp_path / "run"
    unexpected = artifact_root / "other"
    unexpected.mkdir(parents=True)
    marker = unexpected / "keep.txt"
    marker.write_text("keep")

    receipt = cleanup_nvarc_transient_adapter(unexpected, artifact_root=artifact_root)

    assert receipt["preserved"] is True
    assert receipt["reason"] == "refused_unexpected_path"
    assert marker.exists()


def test_transient_vllm_adapter_cleanup_refuses_symlink_escape(tmp_path: Path) -> None:
    artifact_root = tmp_path / "run"
    artifact_root.mkdir(parents=True)
    external_dir = tmp_path / "external_adapter"
    external_dir.mkdir()
    marker = external_dir / "keep.txt"
    marker.write_text("keep")
    adapter_link = artifact_root / "vllm_adapter"
    adapter_link.symlink_to(external_dir, target_is_directory=True)

    receipt = cleanup_nvarc_transient_adapter(adapter_link, artifact_root=artifact_root)

    assert receipt["preserved"] is True
    assert receipt["reason"] == "refused_symlink"
    assert adapter_link.is_symlink()
    assert marker.exists()


def test_transient_vllm_adapter_cleanup_can_be_disabled(tmp_path: Path) -> None:
    artifact_root = tmp_path / "run"
    adapter_dir = artifact_root / "vllm_adapter"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter_config.json").write_text("{}")

    receipt = cleanup_nvarc_transient_adapter(
        adapter_dir,
        artifact_root=artifact_root,
        enabled=False,
    )

    assert receipt["preserved"] is True
    assert receipt["reason"] == "disabled_by_policy"
    assert adapter_dir.exists()


def test_transient_adapter_cleanup_setting_overrides_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVARC_NOTEBOOK_CLEANUP_TRANSIENT_ADAPTER", "0")

    assert _nvarc_transient_adapter_cleanup_enabled({}) is False
    assert _nvarc_transient_adapter_cleanup_enabled(
        {"nvarc_notebook_cleanup_transient_adapter": True}
    ) is True


def test_transient_adapter_cleanup_defaults_to_kaggle_runtime_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NVARC_NOTEBOOK_CLEANUP_TRANSIENT_ADAPTER", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    assert _nvarc_transient_adapter_cleanup_enabled({}) is False

    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    assert _nvarc_transient_adapter_cleanup_enabled({}) is True

    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", "1")
    assert _nvarc_transient_adapter_cleanup_enabled({}) is True


def test_nvarc_no_save_training_policy_accepts_published_settings() -> None:
    policy = _validate_nvarc_no_save_training_policy(
        {
            "save_strategy": "no",
            "eval_strategy": "no",
            "logging_strategy": "no",
            "save_steps": 0,
        }
    )

    assert policy["save_strategy"] == "no"
    assert policy["eval_strategy"] == "no"
    assert policy["logging_strategy"] == "no"


@pytest.mark.parametrize(
    "overrides",
    [
        {"save_strategy": "steps"},
        {"eval_strategy": "steps"},
        {"logging_strategy": "steps"},
        {"save_steps": 10},
        {"save_pretrained": True},
    ],
)
def test_nvarc_no_save_training_policy_rejects_checkpoint_regressions(overrides: dict[str, object]) -> None:
    settings: dict[str, object] = {
        "save_strategy": "no",
        "eval_strategy": "no",
        "logging_strategy": "no",
    }
    settings.update(overrides)

    with pytest.raises(RuntimeError, match=r"save policy|save_steps|save hooks"):
        _validate_nvarc_no_save_training_policy(settings)
