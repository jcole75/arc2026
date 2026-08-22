from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from scripts.select_conjoint_rl_transfer_sources import select_sources
import yaml


def _checkpoint(root: Path, arm: str, *, input_denoising: bool) -> Path:
    directory = root / arm
    directory.mkdir(parents=True)
    checkpoint = directory / "step_6250"
    checkpoint.write_bytes(f"checkpoint:{arm}".encode())
    (directory / "all_config.yaml").write_text(
        yaml.safe_dump({"arch": {"input_denoising": input_denoising}}),
        encoding="utf-8",
    )
    return checkpoint


def _summary(root: Path) -> dict:
    control = _checkpoint(root, "matched_control", input_denoising=False)
    treatment = _checkpoint(
        root, "input_denoising_lite_annealed_aux", input_denoising=True
    )
    rows = []
    for arm, checkpoint, value in (
        ("matched_control", control, 0.1),
        ("input_denoising_lite_annealed_aux", treatment, 0.2),
    ):
        rows.append(
            {
                "stage": "post_ttt",
                "arm": arm,
                "airv_views": 32,
                "step": 6250,
                "checkpoint": str(checkpoint),
                "arc15_hard100": {"pass@2": value},
                "arc2_full120": {"pass@2": value},
                "cell_accuracy": value,
            }
        )
    return {
        "protocol": {
            "suite": "ARC-1.5 hard100 plus full ARC-AGI-2 evaluation",
            "matched_control": "matched_control",
            "practical_treatment": "input_denoising_lite_annealed_aux",
        },
        "provenance": {
            "suite": {"query_labels_used_for_ttt": False},
            "annealed_ttt_endpoint": {"status": "pass", "optimizer_step": 6250},
        },
        "rows": rows,
    }


def test_selects_both_sources_without_label_informed_winner(tmp_path: Path) -> None:
    result = select_sources(_summary(tmp_path))

    assert [source["arm"] for source in result["sources"]] == [
        "matched_control",
        "input_denoising_lite_annealed_aux",
    ]
    assert result["source_selection_uses_query_labels"] is False
    assert result["winner_selected_before_rl"] is False
    for source in result["sources"]:
        assert source["checkpoint_sha256"] == hashlib.sha256(
            Path(source["checkpoint"]).read_bytes()
        ).hexdigest()


def test_rejects_query_label_contaminated_ttt(tmp_path: Path) -> None:
    summary = _summary(tmp_path)
    summary["provenance"]["suite"]["query_labels_used_for_ttt"] = True

    with pytest.raises(ValueError, match="exclude query labels"):
        select_sources(summary)


def test_rejects_nonmatched_ttt_step(tmp_path: Path) -> None:
    summary = _summary(tmp_path)
    summary["rows"][1]["step"] = 6000

    with pytest.raises(ValueError, match="not TTT step 6250"):
        select_sources(summary)


def test_rejects_architecture_mismatch(tmp_path: Path) -> None:
    summary = _summary(tmp_path)
    config = (
        tmp_path / "input_denoising_lite_annealed_aux" / "all_config.yaml"
    )
    config.write_text(
        yaml.safe_dump({"arch": {"input_denoising": False}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="architecture mismatch"):
        select_sources(summary)
